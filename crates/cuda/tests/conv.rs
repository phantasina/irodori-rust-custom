//! Compare 7-tap shared-window GEMM with explicit im2col + GEMM.
//! Optional IRO_CUDA_PROFILE=1 reports a synchronized 10-call mean.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op};
use std::time::Instant;

fn random(g: &mut dyn Backend, n: usize, seed: &mut u32) -> Result<Id> {
    let bytes = (0..n)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / 16777216. - 0.5).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}
fn download(g: &mut dyn Backend, y: Id, n: usize) -> Result<Vec<u8>> {
    let mut bytes = vec![0u8; n * 4];
    g.download(y, &mut bytes)?;
    Ok(bytes)
}

#[test]
#[ignore = "requires CUDA SM80+"]
fn decoder_tf32() -> Result<()> {
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    assert!(!g.decoder_tf32());
    if std::env::var("NVIDIA_TF32_OVERRIDE").as_deref() == Ok("0") {
        assert!(g.set_decoder_tf32(true).is_err());
        assert!(!g.decoder_tf32());
        return Ok(());
    }
    let mut seed = 0xdec031;
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes = if profile {
        [(66048, 96), (33024, 192), (14520, 384)]
    } else {
        [(22001, 96), (11001, 192), (5501, 384)]
    };
    for (rows, c) in shapes {
        let len = rows * c;
        let x = random(g, len, &mut seed)?;
        let w = random(g, 7 * c * c, &mut seed)?;
        let b = random(g, c, &mut seed)?;
        let y = g.alloc(len * 4)?;
        for taps in [1, 7] {
            let run = |g: &mut dyn Backend| -> Result<()> {
                if taps == 7 {
                    assert!(g.conv7(y, x, w, b, rows, c, 3)?);
                } else {
                    g.run(
                        Op::Linear {
                            m: rows,
                            n: c,
                            k: c,
                            dtype: Dtype::F32,
                        },
                        y,
                        x,
                        w,
                        b,
                    )?;
                }
                Ok(())
            };
            run(g)?;
            let expected = download(g, y, len)?;
            g.graph_begin();
            run(g)?;
            g.graph_end()?;
            g.set_decoder_tf32(true)?;
            assert!(g.decoder_tf32());
            assert!(!g.graph_replay()?);
            run(g)?;
            let actual = download(g, y, len)?;
            let (mut energy, mut diff) = (0f64, 0f64);
            for (a, b) in expected
                .as_chunks::<4>()
                .0
                .iter()
                .zip(actual.as_chunks::<4>().0)
            {
                let expected = f64::from(f32::from_le_bytes(*a));
                let actual = f64::from(f32::from_le_bytes(*b));
                energy += expected * expected;
                diff += (expected - actual).powi(2);
            }
            let rel_l2 = (diff / energy).sqrt();
            eprintln!("TF32 T={rows} C={c} taps={taps} rel_l2={rel_l2:.8}");
            assert!(rel_l2 < 0.001);
            if profile {
                for enabled in [false, true, true, false] {
                    g.set_decoder_tf32(enabled)?;
                    for _ in 0..3 {
                        run(g)?;
                    }
                    g.sync()?;
                    let t = Instant::now();
                    for _ in 0..10 {
                        run(g)?;
                    }
                    g.sync()?;
                    eprintln!(
                        "T={rows} C={c} taps={taps} tf32={enabled} ms={:.5}",
                        t.elapsed().as_secs_f64() * 100.
                    );
                }
            }
            g.set_decoder_tf32(false)?;
            assert!(!g.decoder_tf32());
            run(g)?;
            assert!(expected == download(g, y, len)?);
        }
        for id in [x, w, b, y] {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn fused_residual() -> Result<()> {
    std::env::set_var("IRO_CUDA_CONV7", "1");
    std::env::set_var("IRO_CUDA_RESIDUAL_REUSE", "1");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    let mut seed = 0x525306;
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes = if profile {
        [(66048, 96), (33024, 192), (14520, 384)]
    } else {
        [(22001, 96), (11001, 192), (5501, 384)]
    };
    for (rows, c) in shapes {
        let len = rows * c;
        let x = random(g, len, &mut seed)?;
        let mut weights = [0; 6];
        for (id, count) in weights.iter_mut().zip([c, c * c * 7, c, c, c * c, c]) {
            *id = random(g, count, &mut seed)?;
        }
        let [a0, w1, b1, a2, w3, b3] = weights;
        let y = g.alloc(len * 4)?;
        let h = g.alloc(len * 4)?;
        let t = g.alloc(len * 4)?;
        let snake = Op::Map {
            kind: 7,
            len,
            d: c,
            scale: 1.,
        };
        let skip = Op::Map {
            kind: 0,
            len,
            d: len,
            scale: 1.,
        };
        let projection = Op::Linear {
            m: rows,
            n: c,
            k: c,
            dtype: Dtype::F32,
        };
        for d in [1, 3, 9] {
            let run = |g: &mut dyn Backend, fused: bool| -> Result<()> {
                if fused {
                    assert!(g.residual7(y, h, x, weights, rows, c, d)?);
                } else {
                    g.run(snake, h, x, a0, 0)?;
                    assert!(g.conv7(t, h, w1, b1, rows, c, d)?);
                    g.run(snake, h, t, a2, 0)?;
                    g.run(projection, t, h, w3, b3)?;
                    g.run(skip, y, t, x, 0)?;
                }
                Ok(())
            };
            run(g, false)?;
            let expected = download(g, y, len)?;
            run(g, true)?;
            assert!(expected == download(g, y, len)?, "T={rows} C={c} d={d}");
            if g.reuse_residual7_output(rows, c) {
                assert!(g.residual7(y, y, x, weights, rows, c, d)?);
                assert!(
                    expected == download(g, y, len)?,
                    "reuse T={rows} C={c} d={d}"
                );
                assert!(g.residual7(x, x, x, weights, rows, c, d).is_err());
                if c == 96 {
                    std::env::set_var("IRO_CUDA_CONV7_PAD", "1");
                    assert!(g.residual7(y, y, x, weights, rows, c, d)?);
                    std::env::remove_var("IRO_CUDA_CONV7_PAD");
                    assert!(
                        expected == download(g, y, len)?,
                        "padded T={rows} C={c} d={d}"
                    );
                }
            }
            if profile {
                for _ in 0..5 {
                    run(g, false)?;
                    run(g, true)?;
                }
                for fused in [false, true, true, false] {
                    g.sync()?;
                    let start = Instant::now();
                    for _ in 0..10 {
                        run(g, fused)?;
                    }
                    g.sync()?;
                    eprintln!(
                        "residual T={rows} C={c} d={d} fused={fused} ms={:.5}",
                        start.elapsed().as_secs_f64() * 100.
                    );
                }
            }
        }
        for id in weights.into_iter().chain([x, y, h, t]) {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn mono_conv() -> Result<()> {
    std::env::set_var("IRO_MONO7", "1");
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    let mut seed = 0x96330291;
    for rows in [1, 3, 8, 17, 1920, 66048] {
        let x = random(g, rows * 96, &mut seed)?;
        let w = random(g, 672, &mut seed)?;
        let b = random(g, 1, &mut seed)?;
        let y = g.alloc(rows * 4)?;
        let cols = g.alloc(rows * 672 * 4)?;
        let run = |g: &mut dyn Backend, direct: bool| -> Result<()> {
            if direct {
                assert!(g.conv7_mono(y, x, w, b, rows)?);
            } else {
                g.run(
                    Op::Im2col {
                        rows,
                        input: rows,
                        channels: 96,
                        k: 7,
                        stride: 1,
                        pad: 3,
                        dilation: 1,
                    },
                    cols,
                    x,
                    0,
                    0,
                )?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n: 1,
                        k: 672,
                        dtype: Dtype::F32,
                    },
                    y,
                    cols,
                    w,
                    b,
                )?;
            }
            Ok(())
        };
        let profile = rows == 66048 && std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
        let mut results = Vec::new();
        for direct in [false, true] {
            run(g, direct)?;
            if profile {
                for _ in 0..4 {
                    run(g, direct)?;
                }
                g.sync()?;
                let start = Instant::now();
                for _ in 0..50 {
                    run(g, direct)?;
                }
                g.sync()?;
                eprintln!(
                    "mono rows={rows} direct={direct} ms={:.5}",
                    start.elapsed().as_secs_f64() * 20.
                );
            }
            results.push(download(g, y, rows)?);
        }
        let mut max = 0f32;
        let mut sum = 0f64;
        let mut different = 0;
        for (a, b) in results[0]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(results[1].as_chunks::<4>().0)
        {
            let diff = (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs();
            max = max.max(diff);
            sum += f64::from(diff).powi(2);
            different += usize::from(a != b);
        }
        let rmse = (sum / rows as f64).sqrt();
        eprintln!("mono rows={rows} different={different} max={max:.8} rmse={rmse:.8}");
        assert!(max < 0.001 && rmse < 0.00005);
        if profile {
            if let Some(root) = std::env::var_os("IRO_CUDA_MONO_DUMP") {
                for (name, buf) in [
                    ("x", download(g, x, rows * 96)?),
                    ("w", download(g, w, 672)?),
                    ("b", download(g, b, 1)?),
                    ("ref", results.remove(0)),
                ] {
                    let mut file = std::fs::File::create_new(
                        std::path::Path::new(&root).join(format!("{name}.f32")),
                    )?;
                    std::io::Write::write_all(&mut file, &buf)?;
                }
            }
        }
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn residual_conv() -> Result<()> {
    std::env::set_var("IRO_CUDA_CONV7", "1");
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    let mut seed = 0x22345678;
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes: &[(usize, usize, usize)] = if profile {
        &[
            (65536, 96, 1),
            (65536, 96, 3),
            (65536, 96, 9),
            (32768, 192, 3),
            (12288, 384, 9),
            (1024, 768, 1),
        ]
    } else {
        &[
            (13, 96, 9),
            (225, 192, 3),
            (120, 384, 1),
            (27, 768, 9),
            (88007, 96, 9),
        ]
    };
    for &(rows, channels, dilation) in shapes {
        let n = rows * channels;
        let x = random(g, n, &mut seed)?;
        let w = random(g, channels * channels * 7, &mut seed)?;
        let b = random(g, channels, &mut seed)?;
        let y = g.alloc(n * 4)?;
        let cols = g.alloc(n * 7 * 4)?;
        let run = |g: &mut dyn Backend, packed: bool| -> Result<()> {
            if packed {
                assert!(g.conv7(y, x, w, b, rows, channels, dilation)?);
            } else {
                g.run(
                    Op::Im2col {
                        rows,
                        input: rows,
                        channels,
                        k: 7,
                        stride: 1,
                        pad: 3 * dilation,
                        dilation,
                    },
                    cols,
                    x,
                    0,
                    0,
                )?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n: channels,
                        k: channels * 7,
                        dtype: Dtype::F32,
                    },
                    y,
                    cols,
                    w,
                    b,
                )?;
            }
            Ok(())
        };
        run(g, false)?;
        run(g, true)?;
        if profile {
            // Interleave warm-up iterations in each direction to temper clock drift.
            for packed in [false, true, true, false] {
                for _ in 0..5 {
                    run(g, packed)?;
                }
            }
        }
        let mut outputs = Vec::new();
        for packed in [false, true] {
            g.sync()?;
            let t = Instant::now();
            let iters = if profile { 10 } else { 1 };
            for _ in 0..iters {
                run(g, packed)?;
            }
            g.sync()?;
            if profile {
                eprintln!(
                    "T={rows} C={channels} d={dilation} packed={packed} ms={:.4}",
                    t.elapsed().as_secs_f64() * 1000. / iters as f64
                );
            }
            outputs.push(download(g, y, n)?);
        }
        let mut mse = 0f64;
        let mut max = 0f32;
        for (a, b) in outputs[0]
            .as_chunks::<4>()
            .0
            .iter()
            .zip(outputs[1].as_chunks::<4>().0)
        {
            let delta = (f32::from_le_bytes(*a) - f32::from_le_bytes(*b)).abs();
            max = max.max(delta);
            mse += f64::from(delta).powi(2);
        }
        let rmse = (mse / n as f64).sqrt();
        eprintln!("T={rows} C={channels} d={dilation} max={max:.8} rmse={rmse:.8}");
        assert!(max < 0.001 && rmse < 0.00005);
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}
