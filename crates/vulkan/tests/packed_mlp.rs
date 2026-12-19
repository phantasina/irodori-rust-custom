use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};
use std::time::Instant;

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn packed_mlp() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    if !g.prefer_packed_mlp() {
        eprintln!("skip packed_mlp: requires IRO_VULKAN_MLP=1 and compatible RF hardware");
        return Ok(());
    }
    let count = 1280 * 3680;
    let tmp = g.alloc(count * 4)?;
    let mut weights = [0; 3];
    for (i, w) in weights.iter_mut().enumerate() {
        *w = g.alloc(count * 2)?;
        g.normal(tmp, count, 42, i as u32)?;
        g.run(Op::Pack { len: count }, *w, tmp, 0, 0)?;
    }
    g.free(tmp)?;
    let short = std::env::var("IRO_VULKAN_MLP_SHORT").map_or(true, |v| v == "1");
    assert_eq!(g.prefer_short_mlp(), short);
    let cases: &[usize] = if short {
        &[
            289, 300, 354, 375, 384, 385, 400, 500, 625, 750, 1000, 1023, 1024, 1500, 3000,
        ]
    } else {
        &[1024, 1500, 3000]
    };
    let limit = g.packed_mlp_max_rows();
    let min = g.packed_mlp_min_rows();
    let small = [
        16, 25, 50, 64, 65, 75, 96, 97, 100, 125, 128, 129, 150, 160, 161, 177, 200, 250, 256, 257,
        288,
    ];
    for m in small
        .into_iter()
        .filter(|&m| m >= min)
        .chain(cases.iter().copied())
        .chain([3001, 4096, 4499, 4500].into_iter().filter(|&m| m <= limit))
    {
        let len = m * 3680;
        let x = g.alloc(m * 1280 * 4)?;
        let a = g.alloc(len * 4)?;
        let b = g.alloc(len * 4)?;
        let z = g.alloc(len * 4)?;
        let out = g.alloc(m * 1280 * 4)?;
        assert!(!g.packed_mlp(out, x, weights, min - 1)?);
        if !short {
            assert!(!g.packed_mlp(out, x, weights, 1023)?);
        }
        g.normal(x, m * 1280, 43, 0)?;
        let linear = |n, k| Op::Linear {
            m,
            n,
            k,
            dtype: Dtype::Bf16,
        };
        let map = |kind| Op::Map {
            len,
            d: len,
            kind,
            scale: 1.,
        };
        let run = |g: &mut dyn Backend, fast| -> Result<()> {
            if fast {
                assert!(g.packed_mlp(out, x, weights, m)?);
            } else {
                g.run(linear(3680, 1280), a, x, weights[0], 0)?;
                g.run(linear(3680, 1280), b, x, weights[1], 0)?;
                g.run(map(3), z, a, b, 0)?;
                g.run(map(11), a, z, 0, 0)?;
                g.run(linear(1280, 3680), out, a, weights[2], 0)?;
            }
            Ok(())
        };
        let mut expected = vec![0u32; m * 1280];
        let mut got = expected.clone();
        run(g.as_mut(), false)?;
        g.download(out, bytemuck::cast_slice_mut(&mut expected))?;
        assert!(expected.iter().all(|&v| f32::from_bits(v).is_finite()));
        g.graph_begin();
        run(g.as_mut(), true)?;
        g.graph_end()?;
        for replay in [false, true] {
            if replay {
                g.upload(out, &vec![0; m * 1280 * 4])?;
                assert!(g.graph_replay()?);
            }
            g.download(out, bytemuck::cast_slice_mut(&mut got))?;
            let diff = expected.iter().zip(&got).filter(|(a, b)| a != b).count();
            println!("rows={m} replay={replay} diff={diff}/{}", got.len());
            assert_eq!(diff, 0);
        }
        for fast in [false, true, true, false] {
            if short {
                g.graph_begin();
                run(g.as_mut(), fast)?;
                g.graph_end()?;
                for _ in 0..3 {
                    assert!(g.graph_replay()?);
                }
            }
            g.sync()?;
            let start = Instant::now();
            for _ in 0..9 {
                if short {
                    assert!(g.graph_replay()?);
                } else {
                    run(g.as_mut(), fast)?;
                }
            }
            g.sync()?;
            println!(
                "rows={m} packed={fast} {:.3} ms graph={short}",
                start.elapsed().as_secs_f64() * 1000. / 9.
            );
        }
        for id in [x, a, b, z, out] {
            g.free(id)?;
        }
    }
    for w in weights {
        g.free(w)?;
    }
    Ok(())
}
