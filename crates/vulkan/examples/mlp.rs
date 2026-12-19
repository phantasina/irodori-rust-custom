//! Feed identical FP32-expanded BF16 tensors into each RF MLP operation.
//! Use a capture_rf.py --rf-mlp 0 directory. The three projections and
//! the gate are independent, so early deviations cannot hide later errors.
use anyhow::{ensure, Context, Result};
use iro_gpu::{Backend, Dtype, Id, Op};
use std::{fs, path::Path, time::Instant};

fn upload(g: &mut dyn Backend, values: &[u8]) -> Result<Id> {
    let id = g.alloc(values.len())?;
    g.upload(id, values)?;
    Ok(id)
}

fn compare(
    g: &mut dyn Backend,
    dir: &Path,
    name: &str,
    prefix: bool,
    sweep: Option<usize>,
) -> Result<usize> {
    let read = |key: &str| -> Result<Vec<u8>> {
        let path = if let Some(m) = sweep.filter(|_| key == "w2") {
            dir.join(format!("../prefix-rows.m{m}.f32"))
        } else if prefix {
            let op = if key == "input" { "mlp_norm" } else { key };
            dir.join(format!("prefix_{op}_0.f32"))
        } else {
            dir.join(format!("mlp_{key}.f32"))
        };
        let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
        ensure!(
            bytes.len().is_multiple_of(4)
                && bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .all(|x| f32::from_le_bytes(*x).is_finite() && x[..2] == [0, 0]),
            "expected expanded BF16 in {key}"
        );
        // probe_dit repeats the 13 captured rows to reach each dispatch
        // size and stores one copy of the corresponding reference output.
        if let Some(m) = sweep.filter(|_| matches!(key, "w2" | "swiglu")) {
            let stride = if key == "w2" { 768 * 4 } else { 1996 * 4 };
            ensure!(bytes.len() == 13 * stride, "expected 13 continuation rows");
            let mut batch = bytes.repeat(m.div_ceil(13));
            batch.truncate(m * stride);
            Ok(batch)
        } else {
            Ok(bytes)
        }
    };
    let gate = name == "swiglu";
    let (width, hidden) = if prefix { (768, 1996) } else { (1280, 3680) };
    let (n, k) = match name {
        "w2" => (width, hidden),
        "swiglu" => (hidden, hidden),
        _ => (hidden, width),
    };
    let x = read(match name {
        "swiglu" => "w1",
        "w2" => "swiglu",
        _ => "input",
    })?;
    let w = if gate {
        read("w3")?
    } else {
        read(&format!("{name}_weight"))?
    };
    let expected = read(name)?;
    let m = x.len() / (k * 4);
    ensure!(
        x.len() == m * k * 4
            && w.len() == (if gate { m } else { k }) * n * 4
            && expected.len() == m * n * 4,
        "incompatible {name} shapes"
    );
    let input = upload(g, &x)?;
    let weight = upload(g, &w)?;
    let out = g.alloc(expected.len())?;
    let scratch = g.alloc(if gate { expected.len() } else { n * k * 2 })?;
    if !gate {
        g.run(Op::Pack { len: n * k }, scratch, weight, 0, 0)?;
    }
    let run = |g: &mut dyn Backend| -> Result<()> {
        if gate {
            let pointwise = |kind| Op::Map {
                len: m * n,
                d: m * n,
                kind,
                scale: 1.,
            };
            g.run(pointwise(3), scratch, input, weight, 0)?;
            g.run(pointwise(11), out, scratch, 0, 0)
        } else {
            g.run(
                Op::Linear {
                    m,
                    n,
                    k,
                    dtype: Dtype::Bf16,
                },
                out,
                input,
                scratch,
                0,
            )
        }
    };
    g.graph_begin();
    run(g)?;
    g.graph_end()?;
    let mut raw = vec![0u8; expected.len()];
    g.download(out, &mut raw)?;
    g.upload(out, &vec![0; expected.len()])?;
    ensure!(g.graph_replay()?, "{name} replay unavailable");
    let mut replay = vec![0u8; expected.len()];
    g.download(out, &mut replay)?;
    ensure!(raw == replay, "{name} replay drift");
    let mut diff = 0.;
    let mut energy = 0.;
    let mut count = 0;
    let mut max = 0f64;
    for (a, b) in expected
        .as_chunks::<4>()
        .0
        .iter()
        .zip(raw.as_chunks::<4>().0)
    {
        let target = f64::from(f32::from_le_bytes(*a));
        let d = target - f64::from(f32::from_le_bytes(*b));
        ensure!(d.is_finite(), "nonfinite {name}");
        diff += d * d;
        energy += target * target;
        max = max.max(d.abs());
        count += usize::from(a != b);
    }
    let mut samples = [0.; 10];
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..4 {
            run(g)?;
        }
        g.sync()?;
        *sample = start.elapsed().as_secs_f64() * 1e6 / 4.;
    }
    samples.sort_by(f64::total_cmp);
    println!(
        "{name},{m},{n},{k},{},{count},{max:.7e},{:.7e},{:.3}",
        m * n,
        (diff / energy).sqrt(),
        (samples[4] + samples[5]) * 0.5
    );
    for id in [input, weight, out, scratch] {
        g.free(id)?;
    }
    Ok(count)
}

fn main() -> Result<()> {
    let arg = std::env::args_os()
        .nth(1)
        .context("usage: mlp CAPTURE_DIR [--prefix | --prefix-rows] [--exact]")?;
    let sweep = std::env::args().any(|s| s == "--prefix-rows");
    let prefix = sweep || std::env::args().any(|s| s == "--prefix");
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    let mut differences = 0;
    println!("op,m,n,k,values,different,max_abs,relative_l2,median_us");
    for name in ["w1", "w3", "swiglu", "w2"] {
        differences += compare(g.as_mut(), Path::new(&arg), name, prefix, None)?;
    }
    if sweep {
        for rows in [13, 17, 33, 65, 129] {
            differences += compare(g.as_mut(), Path::new(&arg), "w2", true, Some(rows))?;
        }
    }
    if std::env::args().any(|s| s == "--exact") {
        ensure!(differences == 0, "{differences} differing MLP outputs");
    }
    Ok(())
}
