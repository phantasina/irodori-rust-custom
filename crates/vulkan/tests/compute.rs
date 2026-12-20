//! Run with cargo test -p iro-vulkan --test compute -- --ignored --nocapture
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};

fn input(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 13 + seed) % 113) as f32 / 35. - 1.4)
        .collect()
}

fn bf(x: f32) -> f32 {
    let u = x.to_bits();
    f32::from_bits((u + 32767 + ((u >> 16) & 1)) & 0xffff0000)
}

fn check(
    g: &mut dyn Backend,
    op: Op,
    a: &[f32],
    b: &[f32],
    c: &[f32],
    expected: &[f32],
) -> Result<()> {
    let mut ids = [0; 3];
    for (id, v) in ids.iter_mut().zip([a, b, c]) {
        if !v.is_empty() {
            *id = g.alloc(v.len() * 4)?;
            g.upload(*id, bytemuck::cast_slice(v))?;
        }
    }
    let out = g.alloc(expected.len() * 4)?;
    g.run(op, out, ids[0], ids[1], ids[2])?;
    let mut result = vec![0f32; expected.len()];
    g.download(out, bytemuck::cast_slice_mut(&mut result))?;
    let mut max = 0.0f32;
    for (i, (&x, &y)) in result.iter().zip(expected).enumerate() {
        let err = (x - y).abs();
        assert!(err < 3e-5 * (1. + y.abs()), "{op:?} index {i}: {x} != {y}");
        max = max.max(err);
    }
    println!("{op:?}: {max:.3e}");
    for id in ids.into_iter().chain([out]).filter(|&id| id > 0) {
        g.free(id)?;
    }
    Ok(())
}

#[test]
#[ignore = "requires a scheduled Vulkan GPU"]
fn compute() -> Result<()> {
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    println!("{:?}", iro_vulkan::devices()?);
    let mut dev = iro_vulkan::open(index)?;
    let g = dev.as_mut();
    let noise = g.alloc(48000 * 4)?;
    let mut values = vec![0f32; 48000];
    g.normal(noise, values.len(), 42, 0)?;
    g.download(noise, bytemuck::cast_slice_mut(&mut values))?;
    let first = [
        0.1940188, 2.161374, -0.1720502, 0.8490601, -1.924399, 0.6529855, -0.6494408, -0.8175247,
    ];
    for (&v, target) in values.iter().zip(first) {
        assert!((v - target).abs() < 2e-5);
    }
    let mean = values.iter().sum::<f32>() / values.len() as f32;
    let var = values.iter().map(|&v| (v - mean) * (v - mean)).sum::<f32>() / values.len() as f32;
    println!("Philox 48k seed 42 mean={mean}, variance={var}");
    assert!(mean.abs() < 0.02 && (0.95..1.05).contains(&var));
    if let Some(file) = std::env::var_os("IRO_VULKAN_NOISE_GOLDEN") {
        let data = std::fs::read(file)?;
        assert!(data.len() <= values.len() * 4 && !data.is_empty());
        let mut max = 0f32;
        for (&v, &bytes) in values.iter().zip(data.as_chunks::<4>().0) {
            max = max.max((v - f32::from_le_bytes(bytes)).abs());
        }
        println!(
            "Philox max abs vs PyTorch CUDA over {} samples = {max}",
            data.len() / 4
        );
        assert!(max < 2e-5);
    }
    // Independent Philox4x32-10 integer calculation with counter[0] = 1.
    g.normal(noise, 8, 42, 1)?;
    g.download(noise, bytemuck::cast_slice_mut(&mut values[..8]))?;
    let second = [
        0.13913749,
        -0.10821651,
        -0.7174223,
        0.75664866,
        0.37148824,
        -1.0049413,
        0.00829469,
        0.32765788,
    ];
    for (&v, target) in values.iter().zip(second) {
        assert!((v - target).abs() < 2e-5);
    }
    let times = [0.999f32, 0.55, 0.125, 0.];
    let t = g.alloc(16)?;
    g.upload(t, bytemuck::cast_slice(&times))?;
    g.timestep(noise, t, times.len())?;
    let mut emb = [0f32; 2048];
    g.download(noise, bytemuck::cast_slice_mut(&mut emb))?;
    let mut peak = 0f32;
    for (i, v) in emb.into_iter().enumerate() {
        let a = times[i / 512] * 1000. * (-10000f32.ln() * (i % 256) as f32 / 256.).exp();
        let expected = if i % 512 < 256 { a.cos() } else { a.sin() };
        peak = peak.max((v - expected).abs());
        assert!(v.is_finite());
    }
    println!("Sinusoidal embedding max abs = {peak}");
    assert!(peak < 0.001);
    g.free(t)?;
    g.free(noise)?;
    let lhs = g.alloc(32)?;
    let rhs = g.alloc(32)?;
    g.upload(lhs, bytemuck::cast_slice(&[0f32; 8]))?;
    let add = Op::Map {
        len: 8,
        d: 8,
        kind: 9,
        scale: 1.,
    };
    assert!(!g.graph_replay()?);
    let rounded = g.alloc(32)?;
    let shift = Op::Map {
        len: 8,
        d: 8,
        kind: 9,
        scale: 0.128,
    };
    let convert = Op::Map {
        len: 8,
        d: 8,
        kind: 11,
        scale: 1.,
    };
    g.graph_begin();
    g.run(shift, rhs, lhs, 0, 0)?;
    g.run(convert, rounded, rhs, 0, 0)?;
    g.graph_end()?;
    g.upload(lhs, bytemuck::cast_slice(&[0.25f32; 8]))?;
    assert!(g.graph_replay()?);
    let mut tmp = [0f32; 8];
    g.download(rhs, bytemuck::cast_slice_mut(&mut tmp))?;
    assert_eq!(tmp, [0.25 + 0.128; 8]);
    g.download(rounded, bytemuck::cast_slice_mut(&mut tmp))?;
    assert_eq!(tmp, [bf(0.25 + 0.128); 8]);
    g.free(rounded)?;
    assert!(!g.graph_replay()?);
    g.upload(lhs, bytemuck::cast_slice(&[0f32; 8]))?;
    for _ in 0..2 {
        g.graph_begin();
        g.run(add, rhs, lhs, 0, 0)?;
        g.run(add, lhs, rhs, 0, 0)?;
        g.graph_end()?;
        for _ in 0..3 {
            assert!(g.graph_replay()?);
        }
    }
    let mut totals = [0f32; 8];
    g.download(lhs, bytemuck::cast_slice_mut(&mut totals))?;
    assert_eq!(totals, [16.; 8]);
    g.graph_begin();
    g.upload(rhs, bytemuck::cast_slice(&totals))?;
    g.graph_end()?;
    assert!(!g.graph_replay()?);
    println!("budget {:?}", g.driver_memory());
    g.free(lhs)?;
    g.free(rhs)?;
    for (m, n, k) in [(37, 68, 81), (39, 128, 80), (1, 128, 64), (81, 1, 96)] {
        let x = input(m * k, 1);
        let w = input(n * k, 9);
        let bias = input(n, 4);
        let packed: Vec<_> = w
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| f32::from_bits((bf(pair[0]).to_bits() >> 16) | bf(pair[1]).to_bits()))
            .collect();
        for bf16 in [false, true] {
            let conv = |v: f32| if bf16 { bf(v) } else { v };
            let expected = (0..m * n)
                .map(|i| {
                    let (s, t) = (i / n, i % n);
                    (0..k)
                        .map(|j| conv(x[s * k + j]) * conv(w[t * k + j]))
                        .sum::<f32>()
                        + bias[t]
                })
                .collect::<Vec<_>>();
            check(
                g,
                Op::Linear {
                    m,
                    n,
                    k,
                    dtype: if bf16 { Dtype::Bf16 } else { Dtype::F32 },
                },
                &x,
                if bf16 { &packed } else { &w },
                &bias,
                &expected,
            )?;
            if bf16 {
                g.set_bf16(true);
                let low: Vec<_> = expected.iter().copied().map(bf).collect();
                check(
                    g,
                    Op::Linear {
                        m,
                        n,
                        k,
                        dtype: Dtype::Bf16,
                    },
                    &x,
                    &packed,
                    &bias,
                    &low,
                )?;
                g.set_bf16(false);
            }
        }
        let a = g.alloc(w.len() * 4)?;
        let b = g.alloc(w.len() * 2)?;
        g.upload(a, bytemuck::cast_slice(&w))?;
        g.run(Op::Pack { len: w.len() }, b, a, 0, 0)?;
        let mut got = vec![0u32; packed.len()];
        g.download(b, bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got.as_slice(), bytemuck::cast_slice::<_, u32>(&packed));
        // Exercise automatic batch submission and descriptor recycling.
        let arr = vec![0.0f32; 32];
        g.upload(a, bytemuck::cast_slice(&arr))?;
        let (mut src, mut dst) = (a, b);
        for _ in 0..1027 {
            g.run(
                Op::Map {
                    len: 32,
                    d: 32,
                    kind: 9,
                    scale: 1.,
                },
                dst,
                src,
                0,
                0,
            )?;
            std::mem::swap(&mut src, &mut dst);
        }
        let mut result = [0f32; 32];
        g.download(src, bytemuck::cast_slice_mut(&mut result))?;
        assert_eq!([1027.; 32], result);
        g.free(a)?;
        g.free(b)?;
    }
    for kind in 0..=13 {
        let x = [-1.5f32, 0., 1.5];
        let b = [0.6f32, 1.2, 2.3];
        let c = [0.4f32, -2.7, 0.85];
        let scale = 0.3;
        let expected = [0usize, 1, 2].map(|i| {
            let a = x[i];
            let w = b[i];
            let z = c[i];
            match kind {
                0 => a + w * scale,
                1 => a * w,
                2 => a / (1. + (-a).exp()),
                3 => a / (1. + (-a).exp()) * w,
                4 => [-0.1002108, 0., 1.3997892][i] * w,
                5 => a / (1. + (-w).exp()),
                6 => a.tanh(),
                7 => a + (a * w).sin().powi(2) / (w + 1e-9),
                8 => a * w + z,
                9 => a + scale,
                10 => a * scale,
                11 => bf(a),
                12 => a.exp().ln_1p(),
                _ => a.clamp(-3., 3.).exp(),
            }
        });
        check(
            g,
            Op::Map {
                kind,
                d: 3,
                len: 3,
                scale,
            },
            &x,
            &b,
            &c,
            &expected,
        )?;
    }

    let rows = 31;
    let heads = 3;
    let keys = 43;
    let x = input(rows * heads * 64, 2);
    let k = input(keys * heads * 64, 42);
    let v = input(keys * heads * 64, 9);
    for window in [0, 3] {
        let mut expected = vec![0.; x.len()];
        for row in 0..rows {
            for h in 0..heads {
                let base = (row * heads + h) * 64;
                let mut den = 0.;
                for key in 0..keys {
                    if window != 0 && row.abs_diff(key) > window {
                        continue;
                    }
                    let offset = (key * heads + h) * 64;
                    let score = (0..64).map(|d| x[base + d] * k[offset + d]).sum::<f32>();
                    let p = (score / 8.).exp();
                    den += p;
                    for d in 0..64 {
                        expected[base + d] += p * v[offset + d];
                    }
                }
                for elem in &mut expected[base..base + 64] {
                    *elem /= den;
                }
            }
        }
        check(
            g,
            Op::Attn {
                rows,
                keys,
                heads,
                window,
            },
            &x,
            &k,
            &v,
            &expected,
        )?;
    }
    for split in [false, true] {
        let mut expected = x.clone();
        for i in 0..rows * heads {
            if i % heads >= 2 {
                continue;
            }
            for lane in 0..32 {
                let theta =
                    (0.125 + (i / heads) as f32 * 0.9) * 10000f32.powf(-(lane as f32) / 32.);
                let (s, c) = theta.sin_cos();
                let a = i * 64 + lane * if split { 1 } else { 2 };
                let b = a + if split { 32 } else { 1 };
                expected[a] = x[a] * c - x[b] * s;
                expected[b] = x[a] * s + x[b] * c;
            }
        }
        check(
            g,
            Op::Rope {
                rows,
                heads,
                rot: 2,
                theta: 10000.,
                split,
                start: 0.125,
                step: 0.9,
            },
            &x,
            &[],
            &[],
            &expected,
        )?;
        if split {
            g.set_bf16(true);
            for i in 0..rows * heads {
                if i % heads >= 2 {
                    continue;
                }
                for lane in 0..32 {
                    let angle = (0.125 + (i / heads) as f32 * 0.9)
                        * bf(10000f32.powf(-(lane as f32) / 32.));
                    let (s, c) = (bf(angle.sin()), bf(angle.cos()));
                    let a = i * 64 + lane;
                    let b = a + 32;
                    expected[a] = x[a] * c - x[b] * s;
                    expected[b] = x[a] * s + x[b] * c;
                }
            }
            check(
                g,
                Op::Rope {
                    rows,
                    heads,
                    rot: 2,
                    theta: 10000.,
                    split,
                    start: 0.125,
                    step: 0.9,
                },
                &x,
                &[],
                &[],
                &expected,
            )?;
            g.set_bf16(false);
        }
    }
    let d = 257;
    let x = input(rows * d, 3);
    let w = input(3 * d, 7);
    for mode in 0..3 {
        let mut expected = vec![];
        for (r, x) in x.chunks_exact(d).enumerate() {
            let m = if mode == 1 {
                x.iter().sum::<f32>() / d as f32
            } else {
                0.
            };
            let sum = x.iter().map(|&v| (v - m).powi(2)).sum::<f32>();
            for i in 0..d {
                expected.push(if mode == 2 {
                    x[i] * w[r] / sum.sqrt()
                } else {
                    (x[i] - m) * w[(r % 3) * d + i] / (sum / d as f32 + 1e-5).sqrt()
                });
            }
        }
        let op = if mode == 2 {
            Op::WeightNorm { rows, d }
        } else {
            Op::Norm {
                rows,
                d,
                groups: 3,
                layer: mode == 1,
            }
        };
        check(g, op, &x, &w, &[], &expected)?;
    }
    check(
        g,
        Op::Gather { rows: 2, d: 2 },
        &[2., 3., 4., 5.],
        bytemuck::cast_slice(&[1u32, 0]),
        &[],
        &[4., 5., 2., 3.],
    )?;
    check(
        g,
        Op::Slice {
            rows: 2,
            stride: 3,
            start: 1,
            d: 2,
        },
        &[1., 2., 3., 4., 5., 6.],
        &[],
        &[],
        &[2., 3., 5., 6.],
    )?;
    check(
        g,
        Op::Copy {
            src: 2,
            dst: 0,
            len: 2,
        },
        &[1., 2., 3., 4.],
        &[],
        &[],
        &[3., 4.],
    )?;
    check(
        g,
        Op::Mean { rows: 2, d: 2 },
        &[1., 2., 3., 4.],
        &[],
        &[],
        &[2., 3.],
    )?;
    check(
        g,
        Op::Transpose { rows: 2, d: 3 },
        &[1., 2., 3., 4., 5., 6.],
        &[],
        &[],
        &[1., 4., 2., 5., 3., 6.],
    )?;
    check(
        g,
        Op::Im2col {
            rows: 3,
            input: 5,
            channels: 1,
            k: 3,
            stride: 2,
            pad: 2,
            dilation: 2,
        },
        &[1., 2., 3., 4., 5.],
        &[],
        &[],
        &[0., 1., 3., 1., 3., 5., 3., 5., 0.],
    )?;
    check(
        g,
        Op::Col2im {
            rows: 4,
            input: 2,
            channels: 1,
            k: 4,
            stride: 2,
            pad: 1,
        },
        &[1., 2., 3., 4., 5., 6., 7., 8.],
        &[],
        &[],
        &[2., 8., 10., 7.],
    )?;
    g.set_bf16(true);
    g.set_fp16()?;
    assert_eq!(g.mixed_dtype(), "fp16");
    let tiny = 2f32.powi(-24);
    check(
        g,
        Op::Map {
            len: 6,
            d: 6,
            kind: 11,
            scale: 1.,
        },
        &[tiny * 0.5, tiny, tiny * 1.5, tiny * 2.5, 65504., -65504.],
        &[],
        &[],
        &[0., tiny, tiny * 2., tiny * 2., 65504., -65504.],
    )?;
    check(
        g,
        Op::Map {
            len: 4,
            d: 4,
            kind: 11,
            scale: 1.,
        },
        &[1.0008, -1.001, 7.997, 0.25],
        &[],
        &[],
        &[1. + 1. / 1024., -1. - 1. / 1024., 8. - 1. / 256., 0.25],
    )?;
    let x = [1f32, -2., 0.25, 0.];
    let id = g.alloc(16)?;
    let w = g.alloc(8)?;
    g.upload(id, bytemuck::cast_slice(&x))?;
    g.run(Op::Pack { len: 4 }, w, id, 0, 0)?;
    let mut packed = [0u16; 4];
    g.download(w, bytemuck::cast_slice_mut(&mut packed))?;
    assert_eq!(packed, [0x3c00, 0xc000, 0x3400, 0x0000]);
    let y = g.alloc(16)?;
    for m in [1, 2] {
        g.run(
            Op::Linear {
                m,
                n: 2,
                k: 2,
                dtype: Dtype::Bf16,
            },
            y,
            id,
            w,
            0,
        )?;
        let mut p = vec![0f32; 2 * m];
        g.download(y, bytemuck::cast_slice_mut(&mut p))?;
        assert_eq!(&p, &[5., 0.25, 0.25, 0.0625][..2 * m]);
    }
    for handle in [id, w, y] {
        g.free(handle)?;
    }
    Ok(())
}
