//! Check implicit convolution and profile the same shapes with explicit im2col.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};
use std::time::Instant;

#[test]
#[ignore = "scheduled Vulkan device required"]
fn residual_pair() -> Result<()> {
    if std::env::var("IRO_RESIDUAL7").as_deref() != Ok("1") {
        eprintln!("skip residual_pair: requires IRO_RESIDUAL7=1");
        return Ok(());
    }
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut g = iro_vulkan::open(index)?;
    let profile = std::env::var("IRO_VULKAN_PROFILE").as_deref() == Ok("1");
    let mut cases = vec![(2, 96, 9), (63, 192, 1), (65, 384, 3), (257, 96, 3)];
    if profile {
        cases.extend([
            (66048, 96, 1),
            (66048, 96, 9),
            (33024, 192, 3),
            (8192, 384, 9),
        ]);
    }
    for (rows, n, d) in cases {
        let len = rows * n;
        let mut put = |count, offset| -> Result<_> {
            let x = g.alloc(count * 4)?;
            g.normal(x, count, 321, offset)?;
            Ok(x)
        };
        let a = put(n, 1)?;
        let b = put(n, 2)?;
        let a2 = put(n, 3)?;
        let w2 = put(n * n, 4)?;
        let b2 = put(n, 5)?;
        let w = put(n * n * 7, 6)?;
        let x = put(len, 7)?;
        let temp = g.alloc(len * 4)?;
        let y = g.alloc(len * 4)?;
        let map = |kind, d| Op::Map {
            len,
            d,
            kind,
            scale: 1.,
        };
        let run = |g: &mut dyn Backend, fused| -> Result<()> {
            if fused {
                assert!(g.residual7(y, temp, x, [a, w, b, a2, w2, b2], rows, n, d)?);
            } else {
                g.run(map(7, n), y, x, a, 0)?;
                assert!(g.conv7(temp, y, w, b, rows, n, d)?);
                g.run(map(7, n), y, temp, a2, 0)?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n,
                        k: n,
                        dtype: Dtype::F32,
                    },
                    temp,
                    y,
                    w2,
                    b2,
                )?;
                g.run(map(0, len), y, temp, x, 0)?;
            }
            Ok(())
        };
        let mut data = [vec![0u32; len], vec![0u32; len]];
        for fused in [false, true] {
            run(g.as_mut(), fused)?;
            g.download(y, bytemuck::cast_slice_mut(&mut data[fused as usize]))?;
        }
        assert!(data[0].iter().all(|&v| f32::from_bits(v).is_finite()));
        let mismatches = data[0].iter().zip(&data[1]).filter(|(a, b)| a != b).count();
        println!("T={rows} C={n} d={d} diff={mismatches}/{len}");
        assert_eq!(mismatches, 0);
        if profile && rows > 1024 {
            for fused in [false, true, true, false] {
                g.sync()?;
                let start = Instant::now();
                for _ in 0..9 {
                    run(g.as_mut(), fused)?;
                }
                g.sync()?;
                println!(
                    "T={rows} C={n} d={d} residual7={fused} {:.3} ms",
                    start.elapsed().as_secs_f64() * 1000. / 9.
                );
            }
        }
        for id in [a, b, a2, w2, b2, w, x, temp, y] {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled Vulkan device required"]
fn residuals() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let mut device = iro_vulkan::open(index)?;
    let g = device.as_mut();
    let profile = std::env::var_os("IRO_VULKAN_PROFILE").is_some();
    let mut seed = 0x12345678u32;
    for (rows, n, d) in if profile {
        [
            (65536, 96, 1),
            (65536, 96, 9),
            (32768, 192, 3),
            (8192, 384, 9),
            (1024, 768, 1),
        ]
    } else {
        [
            (13, 96, 9),
            (225, 192, 3),
            (120, 384, 1),
            (27, 768, 9),
            (1041, 96, 3),
        ]
    } {
        let mut put = |len: usize| -> Result<_> {
            let data = (0..len)
                .map(|_| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 8) as f32 / 16777216. - 0.5
                })
                .collect::<Vec<_>>();
            let id = g.alloc(4 * len)?;
            g.upload(id, bytemuck::cast_slice(&data))?;
            Ok(id)
        };
        let x = put(rows * n)?;
        let w = put(n * n * 7)?;
        let b = put(n)?;
        let y = g.alloc(rows * n * 4)?;
        let cols = g.alloc(rows * n * 28)?;
        let run = |g: &mut dyn Backend, fused: bool| -> Result<()> {
            if fused {
                assert!(g.conv7(y, x, w, b, rows, n, d)?);
            } else {
                g.run(
                    Op::Im2col {
                        rows,
                        input: rows,
                        channels: n,
                        k: 7,
                        stride: 1,
                        pad: d * 3,
                        dilation: d,
                    },
                    cols,
                    x,
                    0,
                    0,
                )?;
                g.run(
                    Op::Linear {
                        m: rows,
                        n,
                        k: n * 7,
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
        let mut output = [vec![0u32; rows * n], vec![0u32; rows * n]];
        for fused in [true, false] {
            run(g, fused)?;
        }
        for fused in [false, true] {
            g.sync()?;
            let iters = if profile { 7 } else { 1 };
            let start = Instant::now();
            for _ in 0..iters {
                run(g, fused)?;
            }
            g.sync()?;
            if profile {
                println!(
                    "T={rows} C={n} d={d} conv7={fused}: {:.3} ms",
                    start.elapsed().as_secs_f64() * 1000. / iters as f64
                );
            }
            g.download(y, bytemuck::cast_slice_mut(&mut output[fused as usize]))?;
        }
        assert!(output[1].iter().all(|&v| f32::from_bits(v).is_finite()));
        assert!(
            output[0] == output[1],
            "different output T={rows} C={n} d={d}"
        );
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "scheduled Vulkan device required"]
fn mono() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let mut g = iro_vulkan::open(index)?;
    for rows in [1usize, 3, 4, 5, 31, 257, 33024, 66048] {
        if rows * 96 * 7 * 4 > g.max_buffer_bytes() {
            continue;
        }
        let x = g.alloc(rows * 96 * 4)?;
        let w = g.alloc(96 * 7 * 4)?;
        let b = g.alloc(4)?;
        let y = g.alloc(rows * 4)?;
        let cols = g.alloc(rows * 96 * 7 * 4)?;
        g.normal(x, rows * 96, 42, 0)?;
        g.normal(w, 96 * 7, 42, 1)?;
        g.normal(b, 1, 42, 2)?;
        if !g.conv7_mono(y, x, w, b, rows)? {
            eprintln!("skip mono: requires enabled mono7 pipeline");
            return Ok(());
        }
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
        let mut result = [vec![0u32; rows], vec![0u32; rows]];
        let mut times = [Vec::new(), Vec::new()];
        for repeat in 0..8 {
            for index in [repeat % 2, 1 - repeat % 2] {
                let start = Instant::now();
                for _ in 0..4 {
                    run(g.as_mut(), index == 1)?;
                }
                g.sync()?;
                if repeat == 0 {
                    g.download(y, bytemuck::cast_slice_mut(&mut result[index]))?;
                } else {
                    times[index].push(start.elapsed().as_secs_f64() * 1e6 / 4.);
                }
            }
        }
        for (i, (&a, &b)) in result[0].iter().zip(&result[1]).enumerate() {
            assert!(f32::from_bits(a).is_finite());
            assert_eq!(a, b, "mono7 rows={rows}, index={i}");
        }
        let [old, new] = times.map(|mut v| {
            v.sort_by(f64::total_cmp);
            v[3]
        });
        println!("mono7 rows={rows} exact; median_us im2col_gemv={old:.3} direct={new:.3}");
        for id in [x, w, b, y, cols] {
            g.free(id)?;
        }
    }
    Ok(())
}
