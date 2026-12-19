use anyhow::{ensure, Result};
use iro_gpu::{Backend, Dtype, Op};

#[test]
#[ignore = "requires a scheduled BF16 Vulkan GPU"]
fn adaln_projection_replay() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    if !g.prefer_packed_adaln() {
        eprintln!("skip adaln_projection_replay: requires compatible BF16 RF hardware");
        return Ok(());
    }
    const D: usize = 1280;
    let table = g.alloc(72 * D * 4)?;
    let tmp = g.alloc(D * D * 4)?;
    let weights = g.alloc(D * D * 2)?;
    g.normal(table, 72 * D, 42, 0)?;
    g.normal(tmp, D * D, 42, 1)?;
    g.run(Op::Pack { len: D * D }, weights, tmp, 0, 0)?;
    g.free(tmp)?;
    for m in [25, 32, 33, 177, 288, 289, 300, 375, 384, 385, 1024, 4500] {
        let len = m * D;
        let x = g.alloc(len * 4)?;
        let normalized = g.alloc(len * 4)?;
        let projected = g.alloc(len * 4)?;
        let run = |g: &mut dyn Backend| -> Result<()> {
            assert!(g.packed_adaln(normalized, x, table, m, 69)?);
            g.run(
                Op::Linear {
                    m,
                    n: D,
                    k: D,
                    dtype: Dtype::Bf16,
                },
                projected,
                normalized,
                weights,
                0,
            )
        };
        g.normal(x, len, 43, 0)?;
        g.graph_begin();
        run(g.as_mut())?;
        g.graph_end()?;
        g.normal(x, len, 43, 1)?;
        assert!(g.graph_replay()?);
        let read = |g: &mut dyn Backend| -> Result<Vec<u32>> {
            let mut values = vec![0u32; 2 * len];
            g.download(normalized, bytemuck::cast_slice_mut(&mut values[..len]))?;
            g.download(projected, bytemuck::cast_slice_mut(&mut values[len..]))?;
            Ok(values)
        };
        let replay = read(g.as_mut())?;
        run(g.as_mut())?;
        let expected = read(g.as_mut())?;
        ensure!(
            replay == expected,
            "AdaLN or projection mismatch for {m} rows"
        );
        for id in [x, normalized, projected] {
            g.free(id)?;
        }
    }
    g.free(weights)?;
    g.free(table)?;
    Ok(())
}

#[test]
#[ignore = "requires a scheduled BF16 Vulkan GPU"]
fn packed_adaln() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    if !g.prefer_packed_adaln() {
        eprintln!("skip packed_adaln: requires IRO_VULKAN_ADALN=1 on compatible RF hardware");
        return Ok(());
    }
    const D: usize = 1280;
    let ones = g.alloc(D * 4)?;
    let table = g.alloc(72 * D * 4)?;
    g.upload(ones, bytemuck::cast_slice(&[1f32; D]))?;
    for (rows, index) in [(25, 0), (177, 3), (1500, 36), (3000, 69)] {
        let len = rows * D;
        let x = g.alloc(len * 4)?;
        let tmp = g.alloc(len * 4)?;
        let out = g.alloc(len * 4)?;
        let norm = Op::Norm {
            rows,
            d: D,
            groups: 1,
            layer: false,
        };
        let modulate = Op::Modulate {
            rows,
            index,
            gated: false,
        };
        let run = |g: &mut dyn Backend, fast| -> Result<()> {
            if fast {
                assert!(g.packed_adaln(out, x, table, rows, index)?);
            } else {
                g.run(norm, tmp, x, ones, 0)?;
                g.run(modulate, out, tmp, table, 0)?;
            }
            Ok(())
        };
        let mut expected = vec![0u32; len];
        let mut actual = expected.clone();
        for pass in 0..3 {
            g.normal(x, len, 71, pass)?;
            g.normal(table, 72 * D, 72, pass)?;
            run(g.as_mut(), false)?;
            g.download(out, bytemuck::cast_slice_mut(&mut expected))?;
            g.upload(out, &vec![0; len * 4])?;
            match pass {
                0 => run(g.as_mut(), true)?,
                1 => {
                    g.graph_begin();
                    run(g.as_mut(), true)?;
                    g.graph_end()?;
                }
                _ => assert!(g.graph_replay()?),
            }
            g.download(out, bytemuck::cast_slice_mut(&mut actual))?;
            let diff = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
            println!("rows={rows} pass={pass} diff={diff}/{len}");
            assert_eq!(diff, 0);
            assert!(actual.iter().all(|&x| f32::from_bits(x).is_finite()));
        }
        for fast in [false, true, true, false] {
            g.sync()?;
            let t = std::time::Instant::now();
            for _ in 0..40 {
                run(g.as_mut(), fast)?;
            }
            g.sync()?;
            println!(
                "rows={rows} fusion={fast} {:.3} us",
                t.elapsed().as_secs_f64() * 1e6 / 40.
            );
        }
        for id in [x, tmp, out] {
            g.free(id)?;
        }
    }
    g.free(ones)?;
    g.free(table)
}

#[test]
#[ignore = "requires a scheduled Vulkan GPU"]
fn compare_modulate() -> Result<()> {
    const D: usize = 1280;
    const ROWS: usize = 25;
    const LEN: usize = ROWS * D;
    let device = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut g = iro_vulkan::open(device)?;
    let map = |kind, d| Op::Map {
        len: LEN,
        d,
        kind,
        scale: 1.,
    };
    for dtype in ["fp32", "bf16", "fp16"] {
        let mixed = dtype != "fp32";
        g.set_bf16(mixed);
        if dtype == "fp16" {
            g.set_fp16()?;
        }
        let table = g.alloc(72 * D * 4)?;
        g.normal(table, 72 * D, 42, 0)?;
        let shift = g.alloc(D * 4)?;
        let scale = g.alloc(D * 4)?;
        let gate = g.alloc(D * 4)?;
        let a = g.alloc(LEN * 4)?;
        let c = g.alloc(LEN * 4)?;
        g.normal(a, LEN, 42, 1)?;
        g.normal(c, LEN, 42, 2)?;
        let mul = g.alloc(LEN * 4)?;
        let product = g.alloc(LEN * 4)?;
        let tmp = g.alloc(LEN * 4)?;
        let rounded = g.alloc(LEN * 4)?;
        let out = g.alloc(LEN * 4)?;
        for index in [0, 3, 69] {
            for (k, dst) in [shift, scale, gate].into_iter().enumerate() {
                g.run(
                    Op::Copy {
                        src: (index + k) * D,
                        dst: 0,
                        len: D,
                    },
                    dst,
                    table,
                    0,
                    0,
                )?;
            }
            for gated in [false, true] {
                if gated {
                    g.run(map(1, D), mul, c, gate, 0)?;
                    if mixed {
                        g.run(map(11, LEN), product, mul, 0, 0)?;
                    }
                    g.run(map(0, LEN), tmp, a, if mixed { product } else { mul }, 0)?;
                } else {
                    g.run(map(8, D), tmp, a, scale, shift)?;
                }
                if mixed {
                    g.run(map(11, LEN), rounded, tmp, 0, 0)?;
                }
                g.run(
                    Op::Modulate {
                        rows: ROWS,
                        index,
                        gated,
                    },
                    out,
                    a,
                    table,
                    if gated { c } else { 0 },
                )?;
                let mut expected = vec![0u32; LEN];
                let mut actual = vec![0u32; LEN];
                g.download(
                    if mixed { rounded } else { tmp },
                    bytemuck::cast_slice_mut(&mut expected),
                )?;
                g.download(out, bytemuck::cast_slice_mut(&mut actual))?;
                let mismatch = expected.iter().zip(&actual).filter(|(x, y)| x != y).count();
                ensure!(
                    mismatch == 0,
                    "{dtype} {index} gated={gated} mismatch {mismatch}/{LEN}"
                );
            }
        }
        for id in [
            table, shift, scale, gate, a, c, mul, product, tmp, rounded, out,
        ] {
            g.free(id)?;
        }
        println!("{dtype} modulation matches separate kernels bit for bit");
    }
    Ok(())
}
