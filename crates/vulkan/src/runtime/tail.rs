//! Compare compact tail loads with the same weights extended to full tiles.
//! The generic GEMM uses scalar FMA, and MMA changes the summation order.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};

#[test]
#[ignore = "scheduled BF16 cooperative matrix device required"]
fn grouped_modulations_match_single_steps() -> Result<()> {
    let mut g = super::open_device(0, true)?;
    g.set_bf16(true);
    if !g.group_modulations() {
        return Ok(());
    }
    for (k, n) in [(1280, 192), (192, 1280)] {
        let count = k * n;
        let tmp = g.alloc(count * 4)?;
        let w = g.alloc(count * 2)?;
        g.normal(tmp, count, 42, 0)?;
        g.run(Op::Pack { len: count }, w, tmp, 0, 0)?;
        g.free(tmp)?;
        for rows in [1, 20, 128] {
            let x = g.alloc(rows * k * 4)?;
            let y = g.alloc(rows * n * 4)?;
            let one = g.alloc(k * 4)?;
            let expected = g.alloc(n * 4)?;
            let linear = |m| Op::Linear {
                m,
                n,
                k,
                dtype: Dtype::Bf16,
            };
            g.normal(x, rows * k, 42, 1)?;
            g.modulation_gemv(linear(rows), [y, x, w, 0])?;
            let mut batch = vec![0u32; rows * n];
            g.download(y, bytemuck::cast_slice_mut(&mut batch))?;
            for row in [0, rows / 2, rows - 1] {
                g.run(
                    Op::Copy {
                        src: row * k,
                        dst: 0,
                        len: k,
                    },
                    one,
                    x,
                    0,
                    0,
                )?;
                g.run(linear(1), expected, one, w, 0)?;
                let mut result = vec![0u32; n];
                g.download(expected, bytemuck::cast_slice_mut(&mut result))?;
                assert!(
                    result == batch[row * n..(row + 1) * n],
                    "K={k} N={n} M={rows} row={row}"
                );
            }
            for id in [x, y, one, expected] {
                g.free(id)?;
            }
        }
        g.free(w)?;
    }
    Ok(())
}

#[test]
#[ignore = "scheduled BF16 cooperative matrix device required"]
fn mma_tail() -> Result<()> {
    if std::env::var("IRO_VULKAN_MMA_TAIL").as_deref() != Ok("1") {
        eprintln!("skip mma_tail: requires IRO_VULKAN_MMA_TAIL=1");
        return Ok(());
    }
    let mut gpu = super::open_device(0, true)?;
    gpu.fma_mlp = false;
    anyhow::ensure!(
        gpu.mma_tail && gpu.adapter.mma,
        "set IRO_VULKAN_MMA_TAIL=1 on a supported device"
    );
    for (m, n, k) in [
        (2usize, 16usize, 64usize),
        (25, 3680, 1280),
        (129, 16, 64),
        (131, 48, 128),
        (177, 3680, 1280),
        (1500, 3680, 1280),
    ] {
        let full = n.next_multiple_of(64);
        let x = gpu.alloc(m * k * 4)?;
        let w = gpu.alloc(full * k * 4)?;
        let b = gpu.alloc(full * 4)?;
        let packed = gpu.alloc(full * k * 2)?;
        let y = gpu.alloc(m * full * 4)?;
        gpu.normal(x, m * k, 42, 0)?;
        gpu.normal(w, full * k, 42, 1)?;
        gpu.normal(b, full, 42, 2)?;
        gpu.run(Op::Pack { len: full * k }, packed, w, 0, 0)?;
        for rounded in [false, true] {
            gpu.set_bf16(rounded);
            let mut compute = |width, tail| -> Result<Vec<f32>> {
                gpu.mma_tail = tail;
                gpu.run(
                    Op::Linear {
                        m,
                        n: width,
                        k,
                        dtype: Dtype::Bf16,
                    },
                    y,
                    x,
                    packed,
                    b,
                )?;
                let mut v = vec![0f32; m * width];
                gpu.download(y, bytemuck::cast_slice_mut(&mut v))?;
                assert!(v.iter().all(|f| f.is_finite()));
                Ok(v)
            };
            let scalar = compute(n, false)?;
            let padded = compute(full, true)?;
            let compact = compute(n, true)?;
            let mut different = 0;
            let mut max_abs = 0.0f32;
            let mut diff = 0.0;
            let mut norm = 0.0;
            for (i, (&a, &b)) in scalar.iter().zip(&compact).enumerate() {
                assert_eq!(
                    padded[i / n * full + i % n].to_bits(),
                    b.to_bits(),
                    "MMA mismatch at {i} on {m}x{n}x{k}"
                );
                max_abs = max_abs.max((a - b).abs());
                diff += f64::from(a - b).powi(2);
                norm += f64::from(a).powi(2);
                different += usize::from(a.to_bits() != b.to_bits());
            }
            println!("{m}x{n}x{k}, rounded={rounded}, padded=exact scalar={different}/{} max_abs={max_abs:.6e} relL2={:.6e}",scalar.len(),(diff/norm).sqrt());
        }
        for id in [x, w, b, packed, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled Vulkan GPU required"]
fn fma_mlp() -> Result<()> {
    // Exercise the FMA fallback even on a device that defaults to RF.
    let mut gpu = super::open_config(0, true, false)?;
    if !gpu.fma_mlp || gpu.mma_tail {
        eprintln!("skip fma_mlp: requires enabled FMA_MLP without MMA_TAIL");
        return Ok(());
    }
    let n = 3680;
    let k = 1280;
    for m in [2usize, 50, 63, 64, 65, 127, 128, 129, 177, 1500, 3000] {
        let x = gpu.alloc(m * k * 4)?;
        let w = gpu.alloc(n * k * 4)?;
        let b = gpu.alloc(n * 4)?;
        let packed = gpu.alloc(n * k * 2)?;
        let y = gpu.alloc(m * n * 4)?;
        gpu.normal(x, m * k, 42, 0)?;
        gpu.normal(w, n * k, 42, 1)?;
        gpu.normal(b, n, 42, 2)?;
        gpu.run(Op::Pack { len: n * k }, packed, w, 0, 0)?;
        for (rounded, bias) in [(false, b), (true, 0)] {
            gpu.set_bf16(rounded);
            let mut compute = |fast| -> Result<Vec<u32>> {
                gpu.fma_mlp = fast;
                gpu.run(
                    Op::Linear {
                        m,
                        n,
                        k,
                        dtype: Dtype::Bf16,
                    },
                    y,
                    x,
                    packed,
                    bias,
                )?;
                let mut v = vec![0u32; m * n];
                gpu.download(y, bytemuck::cast_slice_mut(&mut v))?;
                Ok(v)
            };
            let old = compute(false)?;
            let new = compute(true)?;
            for (i, (&a, &b)) in old.iter().zip(&new).enumerate() {
                assert!(f32::from_bits(a).is_finite());
                assert_eq!(a, b, "FMA mismatch at {i} on {m}x{n}x{k}");
            }
            println!("{m}x{n}x{k} rounded={rounded} exact={}", old.len());
        }
        for id in [x, w, b, packed, y] {
            gpu.free(id)?;
        }
    }
    Ok(())
}
#[test]
#[ignore = "scheduled Vulkan GPU required"]
fn packed_projection() -> anyhow::Result<()> {
    let mut g = super::open_device(0, true)?;
    g.set_bf16(true);
    if !g.reference_schedule()
        || g.pipelines[super::PROJECTION] == ash::vk::Pipeline::null()
        || g.pipelines[super::PACK_ROWS] == ash::vk::Pipeline::null()
    {
        eprintln!("skip packed_projection: requires IRO_VULKAN_PROJECT=1");
        return Ok(());
    }
    let dim = 1280;
    let count = dim * dim;
    let w = g.alloc(count * 4)?;
    let packed = g.alloc(count * 2)?;
    g.normal(w, count, 37, 0)?;
    g.run(Op::Pack { len: count }, packed, w, 0, 0)?;
    for m in [
        16, 25, 50, 64, 65, 75, 96, 97, 100, 125, 128, 129, 150, 160, 161, 177, 200, 250, 256, 257,
        288, 289, 511, 512, 1023, 1024, 1500, 3000, 3001, 4500,
    ] {
        let len = m * dim;
        let x = g.alloc(len * 4)?;
        let y = g.alloc(len * 4)?;
        g.normal(x, len, 13, 1)?;
        let op = Op::Linear {
            m,
            n: dim,
            k: dim,
            dtype: Dtype::Bf16,
        };
        let mut expected = vec![0u32; len];
        let mut got = expected.clone();
        g.reference_rf = false;
        g.run(op, y, x, packed, 0)?;
        g.download(y, bytemuck::cast_slice_mut(&mut expected))?;
        g.reference_rf = true;
        g.graph_begin();
        g.run(op, y, x, packed, 0)?;
        g.graph_end()?;
        for replay in [false, true] {
            if replay {
                g.upload(y, &vec![0; len * 4])?;
                assert!(g.graph_replay()?);
            }
            g.download(y, bytemuck::cast_slice_mut(&mut got))?;
            let diff = expected.iter().zip(&got).filter(|(a, b)| a != b).count();
            println!("M={m} replay={replay} diff={diff}/{len}");
            assert_eq!(diff, 0);
        }
        for fast in [false, true, true, false] {
            g.reference_rf = fast;
            g.sync()?;
            let t = std::time::Instant::now();
            for _ in 0..20 {
                g.run(op, y, x, packed, 0)?;
            }
            g.sync()?;
            println!(
                "M={m} packed={fast} {:.3} us",
                t.elapsed().as_secs_f64() * 1e6 / 20.
            );
        }
        g.free(x)?;
        g.free(y)?;
    }
    g.free(w)?;
    g.free(packed)
}
#[test]
#[ignore = "scheduled Vulkan GPU required"]
fn legacy_gelu() -> Result<()> {
    if std::env::var("IRO_VULKAN_GELU").as_deref() != Ok("legacy") {
        eprintln!("skip legacy_gelu: requires IRO_VULKAN_GELU=legacy");
        return Ok(());
    }
    let mut g = super::open_device(0, true)?;
    g.set_bf16(true);
    let mut input: Vec<u32> = (0..=u16::MAX).map(|x| (x as u32) << 16).collect();
    for v in &mut input {
        if !f32::from_bits(*v).is_finite() {
            *v = 0;
        }
    }
    let len = input.len();
    let x = g.alloc(len * 4)?;
    let one = g.alloc(4)?;
    let y = g.alloc(len * 4)?;
    g.upload(x, bytemuck::cast_slice(&input))?;
    g.upload(one, bytemuck::bytes_of(&1f32))?;
    g.graph_begin();
    g.run(
        Op::Map {
            len,
            d: 1,
            kind: 4,
            scale: 1.,
        },
        y,
        x,
        one,
        0,
    )?;
    g.graph_end()?;
    let mut out = vec![0u8; len * 4];
    let mut replay = vec![0u8; len * 4];
    g.download(y, &mut out)?;
    g.upload(y, &replay)?;
    assert!(g.graph_replay()?);
    g.download(y, &mut replay)?;
    assert!(out == replay, "GELU replay drift");
    let path =
        std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../golden/phase2/gemv/gelu.f32");
    if path.is_file() {
        let expected = std::fs::read(path)?;
        assert_eq!(expected.len(), out.len());
        let diff = out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .filter(|(x, y)| x != y)
            .count();
        println!("legacy GELU differences {diff}/{len}");
        if let Some((i, (a, b))) = out
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .enumerate()
            .find(|(_, (a, b))| a != b)
        {
            eprintln!(
                "first mismatch at BF16 {i:#06x}: got {:#010x}, expected {:#010x}",
                u32::from_le_bytes(*a),
                u32::from_le_bytes(*b)
            );
        }
        assert_eq!(diff, 0);
    }
    Ok(())
}
