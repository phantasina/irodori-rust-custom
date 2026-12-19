//! Compare the packed CFG attention with explicit linears, RMSNorm,
//! per-branch RoPE, concatenation, SDPA and sigmoid gating.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Op};
use std::time::Instant;

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn packed_attention() -> Result<()> {
    let mut g = iro_vulkan::open(0)?;
    g.set_bf16(true);
    if !g.prefer_packed_attention() {
        eprintln!(
            "skip packed_attention: requires IRO_VULKAN_PACKED_ATTN=1 on compatible RF hardware"
        );
        return Ok(());
    }
    const D: usize = 1280;
    let mut weights = [0; 6];
    let raw = g.alloc(D * D * 4)?;
    let scaled = g.alloc(D * D * 4)?;
    for (i, id) in weights.iter_mut().enumerate() {
        if i < 4 {
            *id = g.alloc(D * D * 2)?;
            g.normal(raw, D * D, 37, i as u32)?;
            g.run(
                Op::Map {
                    len: D * D,
                    d: D * D,
                    kind: 10,
                    scale: 0.025,
                },
                scaled,
                raw,
                0,
                0,
            )?;
            g.run(Op::Pack { len: D * D }, *id, scaled, 0, 0)?;
        } else {
            *id = g.alloc(D * 4)?;
            g.normal(*id, D, 38, i as u32)?;
        }
    }
    g.free(raw)?;
    g.free(scaled)?;
    for (rows, count, start) in [(1025, 1, 127), (1500, 2, 0)] {
        let m = rows * count;
        let mut ids = vec![];
        let mut alloc = |rows| -> Result<_> {
            let id = g.alloc(rows * D * 4)?;
            ids.push(id);
            Ok(id)
        };
        let (x, q, k, v, gate, out) = (
            alloc(m)?,
            alloc(m)?,
            alloc(m)?,
            alloc(m)?,
            alloc(m)?,
            alloc(m)?,
        );
        let (tmp, part, full) = (alloc(m)?, alloc(m)?, alloc(m)?);
        let (rq, rk, rv) = (alloc(rows)?, alloc(rows + 110)?, alloc(rows + 110)?);
        let mut branches = vec![vec![
            (alloc(68)?, alloc(68)?, 68),
            (alloc(42)?, alloc(42)?, 42),
        ]];
        if count > 1 {
            branches.push(vec![]);
        }
        for &(a, b, n) in branches.iter().flatten() {
            g.normal(a, n * D, 34, n as u32)?;
            g.normal(b, n * D, 35, n as u32)?;
        }
        let round = |len| Op::Map {
            len,
            d: len,
            kind: 11,
            scale: 1.,
        };
        let run = |g: &mut dyn Backend, fast| -> Result<()> {
            if fast {
                assert!(g.packed_attention(out, x, weights, &branches, m, start)?);
                return Ok(());
            }
            let linear = Op::Linear {
                m,
                n: D,
                k: D,
                dtype: Dtype::Bf16,
            };
            for (i, y) in [q, k, v, gate].into_iter().enumerate() {
                g.run(linear, y, x, weights[i], 0)?;
                if i < 2 {
                    g.run(
                        Op::Norm {
                            rows: m * 20,
                            d: 64,
                            groups: 20,
                            layer: false,
                        },
                        tmp,
                        y,
                        weights[4 + i],
                        0,
                    )?;
                    g.run(round(m * D), y, tmp, 0, 0)?;
                }
            }
            for (j, ctx) in branches.iter().enumerate() {
                let slice = Op::Copy {
                    src: j * rows * D,
                    dst: 0,
                    len: rows * D,
                };
                for (src, dst) in [(q, rq), (k, rk)] {
                    g.run(slice, tmp, src, 0, 0)?;
                    g.run(
                        Op::Rope {
                            rows,
                            heads: 20,
                            rot: 10,
                            theta: 10000.,
                            split: false,
                            start: start as f32,
                            step: 1.,
                        },
                        part,
                        tmp,
                        0,
                        0,
                    )?;
                    g.run(round(rows * D), dst, part, 0, 0)?;
                }
                g.run(slice, rv, v, 0, 0)?;
                let mut keys = rows;
                for &(a, b, n) in ctx {
                    let copy = Op::Copy {
                        src: 0,
                        dst: keys * D,
                        len: n * D,
                    };
                    g.run(copy, rk, a, 0, 0)?;
                    g.run(copy, rv, b, 0, 0)?;
                    keys += n;
                }
                g.run(
                    Op::Attn {
                        rows,
                        keys,
                        heads: 20,
                        window: 0,
                    },
                    tmp,
                    rq,
                    rk,
                    rv,
                )?;
                g.run(round(rows * D), part, tmp, 0, 0)?;
                g.run(
                    Op::Copy {
                        src: 0,
                        dst: j * rows * D,
                        len: rows * D,
                    },
                    full,
                    part,
                    0,
                    0,
                )?;
            }
            g.run(
                Op::Map {
                    len: m * D,
                    d: m * D,
                    kind: 5,
                    scale: 1.,
                },
                tmp,
                full,
                gate,
                0,
            )?;
            g.run(round(m * D), out, tmp, 0, 0)
        };
        let mut expected = vec![0u32; m * D];
        let mut actual = expected.clone();
        for pass in 0..3 {
            g.normal(x, m * D, 239, pass)?;
            run(g.as_mut(), false)?;
            g.download(out, bytemuck::cast_slice_mut(&mut expected))?;
            g.upload(out, &vec![0; m * D * 4])?;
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
            let diff = expected.iter().zip(&actual).filter(|(a, b)| a != b).count();
            println!("m={m} pass={pass} diff={diff}/{}", m * D);
            assert_eq!(diff, 0);
            assert!(actual.iter().all(|&x| f32::from_bits(x).is_finite()));
        }
        for fast in [false, true, true, false] {
            g.graph_begin();
            run(g.as_mut(), fast)?;
            g.graph_end()?;
            g.sync()?;
            let t = Instant::now();
            for _ in 0..10 {
                assert!(g.graph_replay()?);
            }
            g.sync()?;
            println!(
                "m={m} fast={fast} graph {:.3} us",
                t.elapsed().as_secs_f64() * 1e5
            );
        }
        for id in ids {
            g.free(id)?;
        }
    }
    for id in weights {
        g.free(id)?;
    }
    Ok(())
}
