//! Projection pack reuse regression. Run with IRO_CUDA_PROFILE=1 to include
//! 60-second DiT and guided MLP dimensions in the same fixed-input test.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op};

fn input(g: &mut dyn Backend, n: usize) -> Result<Id> {
    let bytes = (0..n)
        .flat_map(|i| {
            let bits = (i as u32).wrapping_mul(0x9e3779b9).rotate_left(13);
            ((bits >> 24) as f32 / 128. - 1.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

#[test]
#[ignore = "requires CUDA SM120"]
fn packed_mlp() -> Result<()> {
    const D: usize = 1280;
    const H: usize = 3680;
    std::env::set_var("IRO_CUDA_GEMM", "bf16text");
    std::env::set_var("IRO_CUDA_ADALN", "1");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let mut ids = [0; 3];
    let raw = input(g, D * H + 2)?;
    let src = g.alloc(D * H * 4)?;
    for (i, id) in ids.iter_mut().enumerate() {
        *id = g.alloc(D * H * 2)?;
        g.run(
            Op::Copy {
                src: i,
                dst: 0,
                len: D * H,
            },
            src,
            raw,
            0,
            0,
        )?;
        g.run(Op::Pack { len: D * H }, *id, src, 0, 0)?;
    }
    g.free(src)?;
    g.free(raw)?;
    let [w1, w3, w2] = ids;
    for &m in if profile {
        &[1500, 3000, 4500, 375, 75, 150, 225, 288, 50, 100][..]
    } else {
        &[
            1024, 1025, 289, 1500, 4500, 75, 125, 225, 288, 1, 3001, 50, 150, 50,
        ][..]
    } {
        let x = input(g, m * D)?;
        let y = g.alloc(m * D * 4)?;
        let ref_y = g.alloc(m * D * 4)?;
        let gate = g.alloc(m * H * 4)?;
        let up = g.alloc(m * H * 4)?;
        let h = g.alloc(m * H * 4)?;
        let expand = Op::Linear {
            m,
            n: H,
            k: D,
            dtype: Dtype::Bf16,
        };
        let down = Op::Linear {
            m,
            n: D,
            k: H,
            dtype: Dtype::Bf16,
        };
        let point = |kind| Op::Map {
            len: m * H,
            d: m * H,
            scale: 1.,
            kind,
        };
        let regular = |g: &mut dyn Backend| -> Result<()> {
            g.run(expand, gate, x, w1, 0)?;
            g.run(expand, up, x, w3, 0)?;
            g.run(point(3), h, gate, up, 0)?;
            g.run(point(11), gate, h, 0, 0)?;
            g.run(down, ref_y, gate, w2, 0)
        };
        regular(g)?;
        if !g.packed_mlp(y, x, ids, m)? {
            eprintln!("packed MLP unavailable on this architecture");
            return Ok(());
        }
        let mut expected = vec![0; m * D * 4];
        let mut actual = expected.clone();
        g.download(ref_y, &mut expected)?;
        g.download(y, &mut actual)?;
        assert!(expected == actual, "m={m} eager mismatch");
        for fused in [false, true] {
            g.graph_begin();
            if fused {
                assert!(g.packed_mlp(y, x, ids, m)?);
            } else {
                regular(g)?;
            }
            g.graph_end()?;
            let dst = if fused { y } else { ref_y };
            g.upload(dst, &vec![0; actual.len()])?;
            assert!(g.graph_replay()?);
            g.download(dst, &mut actual)?;
            assert!(expected == actual, "m={m} fused={fused} replay mismatch");
            if profile {
                for _ in 0..5 {
                    assert!(g.graph_replay()?);
                }
                g.sync()?;
                let t = std::time::Instant::now();
                for _ in 0..50 {
                    assert!(g.graph_replay()?);
                }
                g.sync()?;
                eprintln!(
                    "m={m} packed={fused} ms={:.6}",
                    t.elapsed().as_secs_f64() * 20.
                );
            }
            g.graph_abort();
        }
        if matches!(m, 288 | 1500 | 4500) {
            let table = input(g, 72 * D)?;
            g.graph_begin();
            assert!(g.packed_adaln(ref_y, x, table, m, 69)?);
            assert!(g.packed_mlp(y, ref_y, ids, m)?);
            g.graph_end()?;
            let mut intermediate = expected.clone();
            g.download(ref_y, &mut intermediate)?;
            g.download(y, &mut expected)?;
            actual.fill(0);
            g.upload(ref_y, &actual)?;
            g.upload(y, &actual)?;
            assert!(g.graph_replay()?);
            g.download(ref_y, &mut actual)?;
            assert!(actual == intermediate, "AdaLN before MLP m={m}");
            g.download(y, &mut actual)?;
            assert!(actual == expected, "AdaLN + MLP m={m}");
            g.graph_abort();

            // Both temporaries are fully overwritten. Compare the fused
            // residual and its next normalization to the eager recording.
            g.graph_begin();
            assert!(g.packed_adaln(ref_y, x, table, m, 3)?);
            assert!(g.packed_mlp(y, ref_y, ids, m)?);
            g.run(
                Op::Modulate {
                    rows: m,
                    index: 3,
                    gated: true,
                },
                ref_y,
                x,
                table,
                y,
            )?;
            assert!(g.packed_adaln(y, ref_y, table, m, 6)?);
            g.graph_end()?;
            g.download(ref_y, &mut intermediate)?;
            g.download(y, &mut expected)?;
            actual.fill(0);
            g.upload(ref_y, &actual)?;
            g.upload(y, &actual)?;
            assert!(g.graph_replay()?);
            g.download(ref_y, &mut actual)?;
            assert!(actual == intermediate, "packed residual m={m}");
            g.download(y, &mut actual)?;
            assert!(actual == expected, "post-residual AdaLN m={m}");
            g.graph_abort();
            g.free(table)?;
        }
        for id in [x, y, ref_y, gate, up, h] {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires CUDA SM80+"]
fn shared_input() -> Result<()> {
    let profile = std::env::var("IRO_CUDA_PROFILE").as_deref() == Ok("1");
    let shapes: &[(usize, usize, usize, usize)] = if profile {
        &[(1500, 1280, 1280, 4), (3000, 3680, 1280, 2)]
    } else {
        &[(123, 1280, 1280, 4), (77, 3680, 1280, 2)]
    };
    let mut golden = Vec::new();
    std::env::set_var("IRO_CUDA_FLASH", "0");
    for reuse in [0, 1] {
        std::env::set_var("IRO_CUDA_REUSE_X", reuse.to_string());
        let mut gpu = iro_cuda::open(0)?;
        let g = &mut *gpu;
        g.set_bf16(true);
        for (i, &(m, n, k, count)) in shapes.iter().enumerate() {
            let x = input(g, m * k)?;
            let a = input(g, n.max(m) * k)?;
            let w = g.alloc(n * k * 2)?;
            g.run(Op::Pack { len: n * k }, w, a, 0, 0)?;
            let y = g.alloc(m * n * 4)?;
            let run = |g: &mut dyn Backend| -> Result<()> {
                g.run(
                    Op::Copy {
                        src: 0,
                        dst: 0,
                        len: m * k,
                    },
                    x,
                    a,
                    0,
                    0,
                )?;
                for _ in 0..count {
                    g.run(
                        Op::Linear {
                            m,
                            n,
                            k,
                            dtype: Dtype::Bf16,
                        },
                        y,
                        x,
                        w,
                        0,
                    )?;
                }
                Ok(())
            };
            run(g)?;
            g.graph_begin();
            run(g)?;
            g.graph_end()?;
            assert!(g.graph_replay()?);
            g.sync()?;
            if profile {
                let start = std::time::Instant::now();
                for _ in 0..20 {
                    assert!(g.graph_replay()?);
                }
                g.sync()?;
                eprintln!(
                    "reuse={reuse} m={m} n={n} k={k} count={count} ms={:.5}",
                    start.elapsed().as_secs_f64() * 50.
                );
            }
            let mut bytes = vec![0u8; m * n * 4];
            g.download(y, &mut bytes)?;
            if reuse == 0 {
                golden.push(bytes);
            } else {
                let diff = bytes
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .zip(golden[i].as_chunks::<4>().0)
                    .filter(|(a, b)| a != b)
                    .count();
                eprintln!("reuse={reuse} different={diff} / {}", m * n);
                assert_eq!(diff, 0);
            }
            // Replacing input bytes or dispatching a writer to a cached source
            // must invalidate its previous packed representation.
            let linear = Op::Linear {
                m,
                n,
                k,
                dtype: Dtype::Bf16,
            };
            g.run(linear, y, x, w, 0)?;
            // The reference attention path reuses the same scratch even
            // without growing it. A stale packed X would lose its first pair.
            g.run(
                Op::Attn {
                    rows: 1,
                    keys: 1,
                    heads: 1,
                    window: 0,
                },
                y,
                x,
                a,
                a,
            )?;
            g.run(linear, y, x, w, 0)?;
            let mut after = [0u8; 64];
            g.download(y, &mut after)?;
            assert_eq!(after, &golden[i][..64]);
            g.run(
                Op::Map {
                    len: m * k,
                    d: m * k,
                    kind: 10,
                    scale: 0.,
                },
                x,
                a,
                0,
                0,
            )?;
            g.run(linear, y, x, w, 0)?;
            g.download(y, &mut after)?;
            assert_eq!(after, [0u8; 64]);
            g.run(
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: m * k,
                },
                x,
                a,
                0,
                0,
            )?;
            g.run(linear, y, x, w, 0)?;
            g.upload(x, &vec![0u8; m * k * 4])?;
            g.run(linear, y, x, w, 0)?;
            let mut tail = [1u8; 64];
            g.download(y, &mut tail)?;
            assert_eq!(tail, [0u8; 64]);
            for id in [x, a, w, y] {
                g.free(id)?
            }
        }
    }
    Ok(())
}
