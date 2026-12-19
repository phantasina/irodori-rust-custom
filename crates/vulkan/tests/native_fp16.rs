//! Run with: cargo test --locked -p iro-vulkan --test native_fp16 -- --nocapture
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};

fn f32_to_f16_bits(x: f32) -> u16 {
    let raw = x.to_bits();
    let sign = ((raw >> 16) & 0x8000) as u16;
    let e = (raw >> 23) & 0xff;
    let frac = raw & 0x7fffff;
    if e >= 143 {
        return sign
            | if e == 255 && frac != 0 {
                0x7e00
            } else {
                0x7c00
            };
    }
    if e < 102 {
        return sign;
    }
    if e < 113 {
        let shift = 126 - e;
        let mant = frac | 0x800000;
        let bias = (1u32 << (shift - 1)) - 1 + ((mant >> shift) & 1);
        return sign | ((mant + bias) >> shift) as u16;
    }
    let mant = ((e - 112) << 23) | frac;
    sign | ((mant + 0xfff + ((mant >> 13) & 1)) >> 13) as u16
}

fn pack_f16_words(vals: &[f32]) -> Vec<u32> {
    let mut out = vec![0u32; vals.len().div_ceil(2)];
    for (i, &v) in vals.iter().enumerate() {
        let h = f32_to_f16_bits(v) as u32;
        if i % 2 == 0 {
            out[i / 2] = h;
        } else {
            out[i / 2] |= h << 16;
        }
    }
    out
}

fn make_vec(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 37 + seed) % 199) as f32 / 99.0 - 1.0) * scale)
        .collect()
}

fn run_linear_f16(
    g: &mut dyn Backend,
    m: usize,
    n: usize,
    k: usize,
    with_bias: bool,
) -> Result<(f32, f32)> {
    let a = make_vec(m * k, 11, 0.5);
    let b = make_vec(n * k, 29, 0.5);
    let b_packed = pack_f16_words(&b);
    let c = if with_bias {
        make_vec(n, 47, 0.25)
    } else {
        Vec::new()
    };

    let mut expected = vec![0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f32;
            for q in 0..k {
                sum += a[row * k + q] * b[col * k + q];
            }
            if with_bias {
                sum += c[col];
            }
            expected[row * n + col] = sum;
        }
    }

    let id_a = g.alloc(a.len() * 4)?;
    g.upload(id_a, bytemuck::cast_slice(&a))?;
    let id_b = g.alloc(b_packed.len() * 4)?;
    g.upload(id_b, bytemuck::cast_slice(&b_packed))?;
    let id_c = if with_bias {
        let id = g.alloc(c.len() * 4)?;
        g.upload(id, bytemuck::cast_slice(&c))?;
        id
    } else {
        0
    };
    let id_out = g.alloc(m * n * 4)?;

    g.run(
        Op::Linear {
            m,
            n,
            k,
            dtype: Dtype::F16,
        },
        id_out,
        id_a,
        id_b,
        id_c,
    )?;

    let mut actual = vec![0f32; m * n];
    g.download(id_out, bytemuck::cast_slice_mut(&mut actual))?;

    for id in [id_a, id_b, id_c, id_out].into_iter().filter(|&x| x != 0) {
        g.free(id)?;
    }

    let mut max_abs = 0.0f32;
    let mut max_rel = 0.0f32;
    for (i, (&got, &want)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            got.is_finite(),
            "non-finite output at ({m}, {n}, {k}) bias={with_bias} idx={i}: {got}"
        );
        let abs_err = (got - want).abs();
        let rel_err = abs_err / want.abs().max(1e-4);
        max_abs = max_abs.max(abs_err);
        max_rel = max_rel.max(rel_err);
        let bound = 5e-3 * (1.0 + want.abs()) + 5e-4 * (k as f32).sqrt();
        assert!(
            abs_err <= bound,
            "excessive error at ({m}, {n}, {k}) bias={with_bias} idx={i}: got={got}, want={want}, abs={abs_err}, bound={bound}"
        );
    }
    println!(
        "native_fp16 Linear({m}, {n}, {k}) bias={with_bias}: max_abs={max_abs:.6e}, max_rel={max_rel:.6e}"
    );
    Ok((max_abs, max_rel))
}

#[test]
fn native_fp16_gemm_and_gemv() -> Result<()> {
    if iro_vulkan::devices()?.is_empty() {
        eprintln!("skip native_fp16_gemm_and_gemv: no Vulkan device");
        return Ok(());
    }
    let index = std::env::var("IRO_VULKAN_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse::<usize>()?;
    let mut dev = iro_vulkan::open(index)?;
    dev.set_fp16()?;
    let g = dev.as_mut();

    let shapes = [
        (1, 17, 13, false),
        (1, 17, 13, true),
        (1, 1280, 1280, false),
        (1, 1280, 1280, true),
        (7, 17, 13, false),
        (7, 17, 13, true),
        (50, 768, 1280, false),
        (50, 768, 1280, true),
        (50, 3680, 1280, false),
        (50, 3680, 1280, true),
        (50, 1280, 3680, false),
    ];
    for (m, n, k, bias) in shapes {
        run_linear_f16(g, m, n, k, bias)?;
    }

    // Verify attention_xe path under set_fp16() (rows=256, heads=20, window=0)
    let rows = 256;
    let keys = 256;
    let heads = 20;
    let q = make_vec(rows * heads * 64, 7, 0.25);
    let k = make_vec(keys * heads * 64, 13, 0.25);
    let v = make_vec(keys * heads * 64, 19, 0.25);
    let id_q = g.alloc(q.len() * 4)?;
    let id_k = g.alloc(k.len() * 4)?;
    let id_v = g.alloc(v.len() * 4)?;
    let id_out = g.alloc(q.len() * 4)?;
    g.upload(id_q, bytemuck::cast_slice(&q))?;
    g.upload(id_k, bytemuck::cast_slice(&k))?;
    g.upload(id_v, bytemuck::cast_slice(&v))?;
    g.run(
        Op::Attn {
            rows,
            keys,
            heads,
            window: 0,
        },
        id_out,
        id_q,
        id_k,
        id_v,
    )?;
    let mut out = vec![0f32; q.len()];
    g.download(id_out, bytemuck::cast_slice_mut(&mut out))?;
    for id in [id_q, id_k, id_v, id_out] {
        g.free(id)?;
    }
    assert!(out.iter().all(|x| x.is_finite()));
    println!(
        "native_fp16 Attn(256, 256, 20, 0): all {} outputs finite",
        out.len()
    );

    Ok(())
}
