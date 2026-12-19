//! Compare explicit BF16 Tensor Core attention with the FP32 reference on the
//! same CUDA device, using exactly representable Q/K/V inputs.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op::*};

fn put(g: &mut dyn Backend, values: &[f32]) -> Result<Id> {
    let bytes = values
        .iter()
        .flat_map(|x| x.to_le_bytes())
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}
fn get(g: &mut dyn Backend, id: Id, n: usize) -> Result<Vec<f32>> {
    let mut bytes = vec![0u8; n * 4];
    g.download(id, &mut bytes)?;
    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}

#[test]
#[ignore = "requires SM80+ GPU"]
fn fused_and_flash() -> Result<()> {
    verify("1", false)?;
    verify("pv16", false)?;
    verify("efficient", false)?;
    verify("k8", false)?;
    verify("1", true)
}

fn verify(mode: &str, half: bool) -> Result<()> {
    std::env::set_var("IRO_CUDA_FLASH", mode);
    let mut gpu = iro_cuda::open(0)?;
    let g = &mut *gpu;
    if half {
        g.set_fp16()?;
    }
    let mut seed = 0x127f229bu32;
    let mut gen = |n: usize| {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (((seed >> 24) as i32) - 128) as f32 / 64.
            })
            .collect::<Vec<_>>()
    };
    for (rows, keys, heads, window) in [
        (1, 19, 12, 0),
        (221, 221, 12, 64),
        (97, 133, 20, 0),
        (64, 128, 1, 0),
        (3, 261, 2, 0),
    ] {
        let n = rows * heads * 64;
        let q = put(g, &gen(n))?;
        let k = put(g, &gen(keys * heads * 64))?;
        let v = put(g, &gen(keys * heads * 64))?;
        let y = g.alloc(n * 4)?;
        let attn = Attn {
            rows,
            keys,
            heads,
            window,
        };
        g.set_bf16(false);
        g.run(attn, y, q, k, v)?;
        let fp = get(g, y, n)?;
        g.set_bf16(true);
        g.run(attn, y, q, k, v)?;
        let bf = get(g, y, n)?;
        let mut max = 0f32;
        let mut mse = 0f64;
        for (a, b) in fp.into_iter().zip(bf) {
            let err = (a - b).abs();
            assert!(err.is_finite());
            max = max.max(err);
            mse += f64::from(err).powi(2);
        }
        let rmse = (mse / n as f64).sqrt();
        eprintln!("{attn:?} mode={mode} half={half} max={max:.7} rmse={rmse:.7}");
        assert!(max < 0.01 && rmse < 0.001);
        if half || mode == "pv16" {
            assert!(max < 0.001 && rmse < 0.0001);
        }
        for id in [q, k, v, y] {
            g.free(id)?
        }
    }
    let (m, n, k) = (11, 27, 128);
    let x = put(g, &gen(m * k))?;
    let w = put(g, &gen(n * k))?;
    let z = g.alloc(n * k * 2)?;
    g.run(Pack { len: n * k }, z, w, 0, 0)?;
    let y = g.alloc(m * n * 4)?;
    let r = g.alloc(m * n * 4)?;
    let b = put(g, &gen(n))?;
    for bias in [b, 0] {
        let linear = Linear {
            m,
            n,
            k,
            dtype: Dtype::Bf16,
        };
        g.set_bf16(false);
        g.run(linear, y, x, z, bias)?;
        g.run(
            Map {
                len: m * n,
                d: m * n,
                kind: 11,
                scale: 0.,
            },
            r,
            y,
            0,
            0,
        )?;
        g.set_bf16(true);
        g.run(linear, y, x, z, bias)?;
        assert_eq!(get(g, y, m * n)?, get(g, r, m * n)?);
    }
    Ok(())
}
