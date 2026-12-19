use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op};
use std::{fs, path::PathBuf};

fn upload(g: &mut dyn Backend, data: &[u8]) -> Result<Id> {
    let id = g.alloc(data.len())?;
    g.upload(id, data)?;
    Ok(id)
}

fn main() -> Result<()> {
    let out = PathBuf::from(std::env::args_os().nth(1).ok_or_else(|| {
        anyhow::anyhow!("expected output directory of probe_output.py --profile-rows")
    })?);
    let mut sizes = Vec::new();
    for entry in fs::read_dir(&out)? {
        let entry = entry?;
        let file = entry.file_name();
        let Some(name) = file.to_str() else { continue };
        if let Some(m) = name
            .strip_prefix("linear-m")
            .and_then(|m| m.strip_suffix(".f32"))
        {
            let rows = m.parse::<usize>()?;
            anyhow::ensure!(
                (1..=i32::MAX as usize / 1280).contains(&rows),
                "invalid input size"
            );
            sizes.push(rows);
        }
    }
    sizes.sort_unstable();
    anyhow::ensure!(!sizes.is_empty(), "no linear-m*.f32 samples");
    let mut total = 0;
    let x = fs::read(out.join("rf_out_norm.f32"))?;
    let w = fs::read(out.join("out_proj_weight.f32"))?;
    let b = fs::read(out.join("out_proj_bias.f32"))?;
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    let data = upload(g, &w)?;
    let w = g.alloc(32 * 1280 * 2)?;
    g.run(Op::Pack { len: 32 * 1280 }, w, data, 0, 0)?;
    let b = upload(g, &b)?;
    anyhow::ensure!(
        !x.is_empty() && x.len().is_multiple_of(1280 * 4),
        "invalid test input"
    );
    for m in sizes {
        let expected = fs::read(out.join(format!("linear-m{m}.f32")))?;
        anyhow::ensure!(expected.len() == m * 32 * 4, "invalid expected output");
        let source = x
            .iter()
            .copied()
            .cycle()
            .take(m * 1280 * 4)
            .collect::<Vec<_>>();
        let input = upload(g, &source)?;
        let y = g.alloc(m * 32 * 4)?;
        let run = |g: &mut dyn Backend| {
            g.run(
                Op::Linear {
                    m,
                    n: 32,
                    k: 1280,
                    dtype: Dtype::Bf16,
                },
                y,
                input,
                w,
                b,
            )
        };
        run(g)?;
        let mut actual = vec![0; m * 32 * 4];
        g.download(y, &mut actual)?;
        g.graph_begin();
        run(g)?;
        g.graph_end()?;
        assert!(g.graph_replay()?);
        let mut graph = vec![0; m * 32 * 4];
        g.download(y, &mut graph)?;
        anyhow::ensure!(actual == graph, "m={m} graph mismatch");
        let different = actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0.iter())
            .filter(|(a, b)| a != b)
            .count();
        total += different;
        eprintln!("m={m} different={different}/{}", m * 32);
        for id in [input, y] {
            g.free(id)?;
        }
    }
    anyhow::ensure!(total == 0, "{total} BF16 mismatches in velocity projection");
    Ok(())
}
