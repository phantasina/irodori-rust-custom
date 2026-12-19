use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op::*};

fn upload(g: &mut dyn Backend, v: &[f32]) -> Result<Id> {
    let b = v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<_>>();
    let id = g.alloc(b.len())?;
    g.upload(id, &b)?;
    Ok(id)
}

#[test]
#[ignore = "requires CUDA SM80+"]
fn bf16_gelu() -> Result<()> {
    const LEN: usize = 1 << 16;
    let mut golden = std::env::var_os("IRO_CUDA_TEST_GELU")
        .map(std::fs::read)
        .transpose()?;
    let inputs = (0..LEN)
        .map(|i| {
            let value = f32::from_bits((i as u32) << 16);
            if value.is_finite() {
                value
            } else {
                0.
            }
        })
        .collect::<Vec<_>>();
    // The table stores BF16 GELU before multiplication by the other branch.
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    g.set_bf16(true);
    let x = upload(g, &inputs)?;
    let b = upload(g, &[1.])?;
    let y = g.alloc(LEN * 4)?;
    let op = Map {
        kind: 4,
        d: 1,
        len: LEN,
        scale: 1.,
    };
    for graph in [false, true] {
        if graph {
            g.graph_begin();
        }
        g.run(op, y, x, b, 0)?;
        if graph {
            g.graph_end()?;
            g.upload(y, &vec![0; LEN * 4])?;
            assert!(g.graph_replay()?);
        }
        let mut actual = vec![0; LEN * 4];
        g.download(y, &mut actual)?;
        for (value, expected) in [(0f32, 0f32), (-8., -0.), (8., 8.)] {
            let offset = (value.to_bits() >> 16) as usize * 4;
            assert_eq!(&actual[offset..offset + 4], &expected.to_le_bytes());
        }
        let expected = golden.get_or_insert_with(|| actual.clone());
        assert_eq!(expected.len(), LEN * 4);
        let mut different = 0;
        for (i, (a, b)) in actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .enumerate()
        {
            if a != b {
                if different < 5 {
                    eprintln!(
                        "x={} actual={} expected={}",
                        inputs[i],
                        f32::from_le_bytes(*a),
                        f32::from_le_bytes(*b)
                    );
                }
                different += 1;
            }
        }
        assert_eq!(different, 0);
    }
    Ok(())
}

fn check(g: &mut dyn Backend, id: Id, v: &[f32]) -> Result<()> {
    let mut buf = vec![0u8; 4 * v.len()];
    g.download(id, &mut buf)?;
    for (i, (b, &expected)) in buf.as_chunks::<4>().0.iter().zip(v).enumerate() {
        let x = f32::from_le_bytes(*b);
        assert!((x - expected).abs() < 1e-5, "[{i}] {x} != {expected}");
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA"]
fn modulation_is_bitwise_equivalent_to_maps() -> Result<()> {
    const D: usize = 1280;
    const ROWS: usize = 7;
    const LEN: usize = D * ROWS;
    const BYTES: usize = LEN * 4;
    let map = |kind, d| Map {
        len: LEN,
        d,
        kind,
        scale: 1.0,
    };
    let op = |index, gated| Modulate {
        rows: ROWS,
        index,
        gated,
    };
    let data: Vec<_> = (0..D * 72).map(|i| (i as f32 * 0.0345).sin()).collect();
    for mode in ["fp32", "bf16", "fp16"] {
        let mut gpu = iro_cuda::open(0)?;
        let g = &mut *gpu;
        match mode {
            "bf16" => g.set_bf16(true),
            "fp16" => g.set_fp16()?,
            _ => {}
        }
        let x = upload(g, &data[..LEN])?;
        let c = upload(g, &data[D..D + LEN])?;
        let table = upload(g, &data)?;
        let y = g.alloc(BYTES)?;
        let tmp = g.alloc(BYTES)?;
        let rounded = g.alloc(BYTES)?;
        let expected = g.alloc(BYTES)?;
        let small = g.alloc(BYTES - 1)?;
        for i in [1, 70, 72, usize::MAX] {
            assert!(g.run(op(i, false), y, x, table, 0).is_err());
        }
        assert!(g.run(op(0, true), y, x, table, 0).is_err());
        assert!(g.run(op(0, false), y, x, table, c).is_err());
        assert!(g.run(op(0, true), y, x, table, small).is_err());
        assert!(g.run(op(0, true), small, x, table, c).is_err());
        assert!(g.run(op(0, false), y, small, table, 0).is_err());
        assert!(g.run(op(0, false), y, x, small, 0).is_err());
        for i in [0, 33, 69] {
            let row = |j| &data[j * D..(j + 1) * D];
            let shift = upload(g, row(i))?;
            let scale = upload(g, row(i + 1))?;
            let gate = upload(g, row(i + 2))?;
            for gated in [false, true] {
                if gated {
                    g.run(map(1, D), tmp, c, gate, 0)?;
                    if mode != "fp32" {
                        g.run(map(11, LEN), rounded, tmp, 0, 0)?;
                    }
                    let term = if mode == "fp32" { tmp } else { rounded };
                    g.run(map(0, LEN), expected, x, term, 0)?;
                } else {
                    g.run(map(8, D), expected, x, scale, shift)?;
                }
                if mode != "fp32" {
                    g.run(map(11, LEN), rounded, expected, 0, 0)?;
                }
                g.run(op(i, gated), y, x, table, if gated { c } else { 0 })?;
                let mut a = vec![0; BYTES];
                let mut b = vec![0; BYTES];
                g.download(y, &mut a)?;
                g.download(if mode == "fp32" { expected } else { rounded }, &mut b)?;
                assert!(a == b, "{mode} index={i} gated={gated}");
            }
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires a CUDA GPU with BF16, NVRTC, and cuBLAS"]
fn ops() -> Result<()> {
    eprintln!("CUDA {:?}", iro_cuda::devices()?);
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    let x = upload(g, &[1., 2., 3., 4., 5., 6.])?;
    let w = upload(g, &[0., 1., 0., 1., 0., -1.])?;
    let b = upload(g, &[0.5, 2.])?;
    let pack = g.alloc(12)?;
    let y = g.alloc(8192)?;
    g.normal(y, 1600, 42, 0)?;
    // First 16 samples from torch 2.10.0+cu128 on the reference GPU.
    let expected = [
        0x3E46ACDD, 0x400A53F2, 0xBE302DEF, 0x3F595C01, 0xBFF652B5, 0x3F272A0F, 0xBF2641C1,
        0xBF51494D, 0x3F0728AE, 0xBFA33EAA, 0xBFD4C08E, 0xBE9B4BF0, 0xBDBD9546, 0x3E4C04D3,
        0xBF8F6A58, 0x3FEDC7C2,
    ]
    .map(f32::from_bits);
    check(g, y, &expected)?;
    if let Some(path) = std::env::var_os("IRO_CUDA_TEST_NOISE") {
        let gold = std::fs::read(path)?;
        assert_eq!(gold.len(), 6400);
        let mut actual = vec![0u8; 6400];
        g.download(y, &mut actual)?;
        let mismatch = actual
            .as_chunks::<4>()
            .0
            .iter()
            .zip(gold.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        eprintln!("noise bit differences {mismatch} / 1600");
        assert_eq!(mismatch, 0);
    }
    g.normal(y, 16, 42, 1)?;
    // Counter block one, checked against scalar Philox + double Box-Muller.
    check(
        g,
        y,
        &[
            0.1391375,
            -0.10821651,
            -0.7174223,
            0.75664866,
            0.37148824,
            -1.0049413,
            0.00829469,
            0.32765788,
        ],
    )?;
    let t = upload(g, &[0., 0.5, 0.999])?;
    g.timestep(y, t, 3)?;
    let mut table = vec![0u8; 3 * 512 * 4];
    g.download(y, &mut table)?;
    for (i, b) in table.as_chunks::<4>().0.iter().enumerate() {
        let freq = 1000. * (-10000f32.ln() * (i % 256) as f32 / 256.).exp();
        let angle = [0., 0.5, 0.999][i / 512] * freq;
        let expected = if i % 512 < 256 {
            angle.cos()
        } else {
            angle.sin()
        };
        assert!((f32::from_le_bytes(*b) - expected).abs() < 1e-4);
    }
    g.run(Pack { len: 6 }, pack, w, 0, 0)?;
    for bf16 in [false, true] {
        g.run(
            Linear {
                m: 2,
                n: 2,
                k: 3,
                dtype: if bf16 { Dtype::Bf16 } else { Dtype::F32 },
            },
            y,
            x,
            if bf16 { pack } else { w },
            b,
        )?;
        check(g, y, &[2.5, 0., 5.5, 0.])?;
    }
    g.run(Mean { rows: 2, d: 3 }, y, x, 0, 0)?;
    check(g, y, &[2.5, 3.5, 4.5])?;
    g.run(Transpose { rows: 2, d: 3 }, y, x, 0, 0)?;
    check(g, y, &[1., 4., 2., 5., 3., 6.])?;
    let ids = upload(g, &[f32::from_bits(1), 0.])?;
    g.run(Gather { rows: 2, d: 3 }, y, x, ids, 0)?;
    check(g, y, &[4., 5., 6., 1., 2., 3.])?;
    g.run(
        Slice {
            rows: 2,
            stride: 3,
            start: 1,
            d: 2,
        },
        y,
        x,
        0,
        0,
    )?;
    g.run(
        Copy {
            src: 1,
            dst: 2,
            len: 2,
        },
        y,
        x,
        0,
        0,
    )?;
    check(g, y, &[2., 3., 2., 3.])?;
    g.run(
        Map {
            len: 6,
            d: 2,
            kind: 8,
            scale: 0.,
        },
        y,
        x,
        b,
        b,
    )?;
    check(g, y, &[1., 6., 2., 10., 3., 14.])?;
    g.run(
        Norm {
            rows: 3,
            d: 2,
            groups: 1,
            layer: true,
        },
        y,
        x,
        b,
        0,
    )?;
    check(
        g,
        y,
        &[-0.49999, 1.99996, -0.49999, 1.99996, -0.49999, 1.99996],
    )?;
    g.run(WeightNorm { rows: 2, d: 3 }, y, w, b, 0)?;
    check(g, y, &[0., 0.5, 0., 2f32.sqrt(), 0., -2f32.sqrt()])?;
    let z = g.alloc(4096)?;
    g.run(
        Im2col {
            rows: 3,
            input: 3,
            channels: 2,
            k: 3,
            stride: 1,
            pad: 1,
            dilation: 1,
        },
        z,
        x,
        0,
        0,
    )?;
    check(
        g,
        z,
        &[
            0., 1., 3., 0., 2., 4., 1., 3., 5., 2., 4., 6., 3., 5., 0., 4., 6., 0.,
        ],
    )?;
    g.run(
        Col2im {
            rows: 3,
            input: 3,
            channels: 2,
            k: 3,
            stride: 1,
            pad: 1,
        },
        y,
        z,
        0,
        0,
    )?;
    check(g, y, &[2., 4., 9., 12., 10., 12.])?;
    let q = upload(g, &[0.; 3 * 128])?;
    let k = upload(g, &[1.; 4 * 128])?;
    let v = upload(
        g,
        &(0..4 * 128).map(|i| (i / 64) as f32).collect::<Vec<_>>(),
    )?;
    g.run(
        Rope {
            rows: 4,
            heads: 2,
            rot: 1,
            theta: 10000.,
            split: false,
            start: 1.,
            step: 1.,
        },
        y,
        k,
        0,
        0,
    )?;
    check(g, y, &[1f32.cos() - 1f32.sin(), 1f32.cos() + 1f32.sin()])?;
    for window in 0..=1 {
        g.run(
            Attn {
                rows: 3,
                keys: 4,
                heads: 2,
                window,
            },
            y,
            q,
            k,
            v,
        )?;
        let expected = (0..3 * 128)
            .map(|i| {
                if window == 0 {
                    3. + (i / 64 % 2) as f32
                } else {
                    [1., 2., 2., 3., 4., 5.][i / 64]
                }
            })
            .collect::<Vec<_>>();
        check(g, y, &expected)?;
    }
    let a = upload(g, &[-25., -4., 0., 1., 4., 25.])?;
    for kind in [12, 13] {
        g.run(
            Map {
                len: 6,
                d: 6,
                kind,
                scale: 1.,
            },
            y,
            a,
            0,
            0,
        )?;
        check(
            g,
            y,
            &[-25f32, -4., 0., 1., 4., 25.].map(|v| {
                if kind == 12 {
                    v.exp().ln_1p()
                } else {
                    v.clamp(-3., 3.).exp()
                }
            }),
        )?;
    }
    let mem = iro_cuda::memory(0)?;
    eprintln!("CUDA memory {mem:?}");
    assert!(
        mem.free <= mem.total
            && mem.pool_used <= mem.pool_used_peak
            && mem.pool_reserved <= mem.pool_reserved_peak
    );
    // Record one eager shared-weight linear/update and replay it against
    // changing input state. Recording must not advance the state twice.
    let state = upload(g, &[1., 2., 3., 4.])?;
    let eye = upload(g, &[1., 0., 0., 1.])?;
    let packed = g.alloc(8)?;
    g.run(Pack { len: 4 }, packed, eye, 0, 0)?;
    g.set_bf16(true);
    g.graph_begin();
    g.run(
        Linear {
            m: 2,
            n: 2,
            k: 2,
            dtype: Dtype::Bf16,
        },
        y,
        state,
        packed,
        b,
    )?;
    g.run(
        Copy {
            src: 0,
            dst: 0,
            len: 4,
        },
        state,
        y,
        0,
        0,
    )?;
    g.graph_end()?;
    check(g, state, &[1.5, 4., 3.5, 6.])?;
    assert!(g.graph_replay()?);
    check(g, state, &[2., 6., 4., 8.])?;
    assert!(g.graph_replay()?);
    check(g, state, &[2.5, 8., 4.5, 10.])?;
    g.free(y)?;
    assert!(!g.graph_replay()?);
    assert!(g.free(y).is_err());
    Ok(())
}

#[test]
#[ignore = "requires NVRTC but no GPU"]
fn nvrtc_build() -> Result<()> {
    use cudarc::nvrtc::{compile_ptx_with_opts, CompileOptions};
    compile_ptx_with_opts(
        concat!(
            include_str!("../kernels/ops.cu"),
            "\n",
            include_str!("../kernels/flash.cu"),
            "\n",
            include_str!("../kernels/dual.cu"),
            "\n",
            include_str!("../kernels/up.cu")
        ),
        CompileOptions {
            arch: Some("compute_80"),
            fmad: Some(false),
            ..Default::default()
        },
    )?;
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM75+"]
fn fp16() -> Result<()> {
    let mut gpu = iro_cuda::open(0)?;
    gpu.set_bf16(true);
    gpu.set_fp16()?;
    assert_eq!(gpu.mixed_dtype(), "fp16");
    let g = &mut *gpu;
    let x = upload(g, &[1.001, 1.0004883, -1.001, 65504.])?;
    let eye = upload(g, &[1., 0., 0., 1.])?;
    let w = g.alloc(8)?;
    let y = g.alloc(16)?;
    g.run(Pack { len: 4 }, w, eye, 0, 0)?;
    g.run(
        Linear {
            m: 2,
            n: 2,
            k: 2,
            dtype: Dtype::Bf16,
        },
        y,
        x,
        w,
        0,
    )?;
    let unit = 1. / 1024.;
    let expected = [1. + unit, 1., -1. - unit, 65504.];
    check(g, y, &expected)?;
    g.run(
        Map {
            len: 4,
            d: 4,
            kind: 11,
            scale: 1.,
        },
        y,
        x,
        0,
        0,
    )?;
    check(g, y, &expected)?;
    Ok(())
}
