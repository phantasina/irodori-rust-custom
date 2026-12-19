//! Synchronized Vulkan operator microbenchmarks.
//! Set IRO_VULKAN_NO_MMA=1 to compare the generic path on the same hardware.
use anyhow::Result;
use iro_gpu::{Dtype, Op};
use std::time::Instant;
fn main() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    println!("{}", iro_vulkan::devices()?[0]);
    let data = (0..(1280 * 4608))
        .map(|i| ((i % 37) as f32 - 18.) / 64.)
        .collect::<Vec<_>>();
    let mut ids = [0; 4];
    for id in &mut ids {
        *id = g.alloc(data.len() * 4)?;
        g.upload(*id, bytemuck::cast_slice(&data))?;
    }
    let [out, a, w, c] = ids;
    let mlp = std::env::args().any(|a| a == "--mlp");
    let out = if mlp { g.alloc(3000 * 3680 * 4)? } else { out };
    let packed = g.alloc(data.len() * 2)?;
    g.run(Op::Pack { len: data.len() }, packed, w, 0, 0)?;
    let short = std::env::args().any(|a| a == "--short");
    let small = [
        (25, 1280, 1280),
        (50, 1280, 1280),
        (25, 3840, 1280),
        (25, 1280, 3840),
        (125, 1280, 1280),
    ]
    .map(|(m, n, k)| Op::Linear {
        m,
        n,
        k,
        dtype: Dtype::Bf16,
    });
    let large = [
        Op::Linear {
            m: 600,
            n: 1280,
            k: 1280,
            dtype: Dtype::Bf16,
        },
        Op::Linear {
            m: 3000,
            n: 1280,
            k: 1280,
            dtype: Dtype::Bf16,
        },
        Op::Linear {
            m: 4096,
            n: 192,
            k: 1344,
            dtype: Dtype::F32,
        },
        Op::Attn {
            rows: 600,
            keys: 680,
            heads: 20,
            window: 0,
        },
        Op::Attn {
            rows: 3000,
            keys: 3080,
            heads: 20,
            window: 0,
        },
    ];
    let tail = [50, 177, 750, 1500, 3000].map(|m| Op::Linear {
        m,
        n: 3680,
        k: 1280,
        dtype: Dtype::Bf16,
    });
    let repeat = if short { 32 } else { 1 };
    for op in if mlp {
        tail
    } else if short {
        small
    } else {
        large
    } {
        let (b, c, len) = match op {
            Op::Linear { dtype, m, n, .. } => {
                (if dtype.is_packed() { packed } else { w }, 0, m * n)
            }
            Op::Attn { rows, heads, .. } => (w, c, rows * heads * 64),
            _ => unreachable!(),
        };
        g.run(op, out, a, b, c)?;
        g.sync()?;
        let mut us = Vec::new();
        for _ in 0..7 {
            let t = Instant::now();
            for _ in 0..repeat {
                g.run(op, out, a, b, c)?;
            }
            g.sync()?;
            us.push(t.elapsed().as_secs_f64() * 1e6 / repeat as f64);
        }
        us.sort_by(f64::total_cmp);
        let mut output = vec![0f32; len];
        g.download(out, bytemuck::cast_slice_mut(&mut output))?;
        assert!(output.iter().all(|v| v.is_finite()));
        println!(
            "{op:?} median {:.3} us, sum {:.6}",
            us[3],
            output.iter().map(|&v| v as f64).sum::<f64>()
        );
    }
    Ok(())
}
