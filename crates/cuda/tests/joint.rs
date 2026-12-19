//! Compare packed branch SDPA with the full K8 operation sequence.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op::*};

const D: usize = 1280;
fn tensor(g: &mut dyn Backend, rows: usize, seed: &mut u32) -> Result<Id> {
    let v = (0..rows * D)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((*seed >> 8) as f32 / 8388608. - 1.).to_le_bytes()
        })
        .collect::<Vec<_>>();
    let id = g.alloc(v.len())?;
    g.upload(id, &v)?;
    Ok(id)
}

#[test]
#[ignore = "requires SM120"]
fn packed_qkv() -> Result<()> {
    std::env::set_var("IRO_CUDA_QKV", "1");
    std::env::set_var("IRO_CUDA_ADALN", "1");
    std::env::set_var("IRO_CUDA_FLASH", "k8");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    if !g.prefer_packed_attention() {
        eprintln!("packed attention unavailable on this architecture");
        return Ok(());
    }
    let mut seed = 0x7563;
    let mut weights = [0; 6];
    for w in &mut weights[..4] {
        let raw = tensor(g, D, &mut seed)?;
        *w = g.alloc(2 * D * D)?;
        g.run(Pack { len: D * D }, *w, raw, 0, 0)?;
        g.free(raw)?;
    }
    weights[4] = tensor(g, 1, &mut seed)?;
    weights[5] = tensor(g, 1, &mut seed)?;
    // Include both a complete 64-key tail and partially filled final
    // tiles. IRO_CUDA_PREFETCH=1 compares cp.async against joint_k8.
    for (m, branches, start) in [
        (1, 1, 0),
        (1024, 2, 0),
        (1026, 3, 31),
        // 113 context tokens make the attention tail empty, then one key.
        (1039, 1, 0),
        (1040, 1, 0),
        // Three short branches with distinct masks at a tile boundary.
        (192, 3, 0),
        (1500, 1, 0),
        (3000, 2, 0),
        (291, 3, 0),
        (225, 3, 0),
        (50, 2, 13),
        (768, 3, 7),
        (771, 3, 7),
        (50, 1, 0),
        (288, 3, 0),
        (3001, 1, 0),
        (4500, 3, 0),
    ] {
        let rows = m / branches;
        let len = m * D;
        let x = tensor(g, m, &mut seed)?;
        let mut ctx = vec![Vec::new(); branches];
        for n in [110, 3] {
            ctx[0].push((tensor(g, n, &mut seed)?, tensor(g, n, &mut seed)?, n));
        }
        if branches == 3 {
            ctx[1].push((tensor(g, 9, &mut seed)?, tensor(g, 9, &mut seed)?, 9));
        }
        if m == 768 {
            for n in [1, 2, 7, 17, 37] {
                ctx[2].push((tensor(g, n, &mut seed)?, tensor(g, n, &mut seed)?, n));
            }
        }
        let mut alloc = || g.alloc(len * 4);
        let [y, v, gate, q, k, buf, tmp] = [
            alloc()?,
            alloc()?,
            alloc()?,
            alloc()?,
            alloc()?,
            alloc()?,
            alloc()?,
        ];
        let linear = Linear {
            m,
            n: D,
            k: D,
            dtype: Dtype::Bf16,
        };
        let norm = Norm {
            rows: m * 20,
            d: 64,
            groups: 20,
            layer: false,
        };
        let round = Map {
            kind: 11,
            len,
            d: len,
            scale: 1.,
        };
        let reference = |g: &mut dyn Backend| -> Result<()> {
            for (dst, w, n) in [(q, weights[0], weights[4]), (k, weights[1], weights[5])] {
                g.run(linear, buf, x, w, 0)?;
                g.run(norm, tmp, buf, n, 0)?;
                g.run(round, dst, tmp, 0, 0)?;
            }
            g.run(linear, v, x, weights[2], 0)?;
            g.run(linear, gate, x, weights[3], 0)?;
            for (i, parts) in ctx.iter().enumerate() {
                assert!(g.joint_attention(buf, q, k, v, parts, rows, i * rows, start)?);
            }
            g.run(
                Map {
                    kind: 5,
                    len,
                    d: len,
                    scale: 1.,
                },
                tmp,
                buf,
                gate,
                0,
            )?;
            g.run(round, y, tmp, 0, 0)
        };
        let mut expected = vec![0; len * 4];
        let mut got = expected.clone();
        reference(g)?;
        g.download(y, &mut expected)?;
        g.upload(y, &got)?;
        g.graph_begin();
        assert!(g.packed_attention(y, x, weights, &ctx, m, start)?);
        g.graph_end()?;
        g.download(y, &mut got)?;
        let different = got
            .as_chunks::<4>()
            .0
            .iter()
            .zip(expected.as_chunks::<4>().0)
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(different, 0, "packed QKV eager M={m}");
        got.fill(0);
        g.upload(y, &got)?;
        assert!(g.graph_replay()?);
        g.download(y, &mut got)?;
        assert!(got == expected, "packed QKV graph M={m}");
        g.graph_abort();
        if matches!(m, 50 | 288 | 768 | 4500) {
            let table = tensor(g, 72, &mut seed)?;
            g.graph_begin();
            assert!(g.packed_adaln(buf, x, table, m, 66)?);
            assert!(g.packed_attention(y, buf, weights, &ctx, m, start)?);
            g.graph_end()?;
            // Eager execution packs separately. Replay must also preserve
            // the visible FP32 AdaLN output, not just the QKV result.
            let mut intermediate = expected.clone();
            g.download(buf, &mut intermediate)?;
            g.download(y, &mut expected)?;
            got.fill(0);
            g.upload(buf, &got)?;
            g.upload(y, &got)?;
            assert!(g.graph_replay()?);
            g.download(buf, &mut got)?;
            assert!(got == intermediate, "AdaLN before QKV M={m}");
            g.download(y, &mut got)?;
            assert!(got == expected, "AdaLN + QKV M={m}");
            g.graph_abort();
            // Exercise a full layer transition. The projection reads y,
            // then the gated residual reuses the same output buffer.
            g.graph_begin();
            assert!(g.packed_adaln(buf, x, table, m, 0)?);
            assert!(g.packed_attention(y, buf, weights, &ctx, m, start)?);
            g.run(linear, tmp, y, weights[0], 0)?;
            g.run(
                Modulate {
                    rows: m,
                    index: 0,
                    gated: true,
                },
                y,
                x,
                table,
                tmp,
            )?;
            // Repack the reused y. Reusing its pre-residual BF16 bits would
            // produce the wrong second projection even if y itself matches.
            g.run(linear, q, y, weights[1], 0)?;
            assert!(g.packed_adaln(buf, y, table, m, 3)?);
            g.graph_end()?;
            let mut projected = expected.clone();
            g.download(q, &mut projected)?;
            g.download(tmp, &mut intermediate)?;
            g.download(y, &mut expected)?;
            got.fill(0);
            g.upload(q, &got)?;
            g.upload(tmp, &got)?;
            g.upload(y, &got)?;
            assert!(g.graph_replay()?);
            g.download(q, &mut got)?;
            assert!(
                got == projected,
                "projection after attention residual M={m}"
            );
            g.download(tmp, &mut got)?;
            assert!(got == intermediate, "packed attention projection M={m}");
            g.download(y, &mut got)?;
            assert!(got == expected, "attention residual M={m}");
            g.graph_abort();
            g.free(table)?;
        }
        assert!(g.packed_attention(x, x, weights, &ctx, m, start).is_err());
        assert!(g.packed_attention(y, x, weights, &[], m, start).is_err());
        assert!(!g.packed_attention(y, x, weights, &[vec![(v, k, 40_000)]], m, start)?);
        assert!(!g.packed_attention(y, x, weights, &[vec![(v, k, 1); 6]], m, start)?);
        for id in [x, y, v, gate, q, k, buf, tmp] {
            g.free(id)?;
        }
        for (a, b, _) in ctx.into_iter().flatten() {
            g.free(a)?;
            g.free(b)?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires SM120"]
fn joint_k8() -> Result<()> {
    std::env::set_var("IRO_CUDA_FLASH", "k8");
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    let mut seed = 0x7552;
    for (rows, offset, start, contexts) in [
        (1, 0, 0, vec![]),
        (64, 64, 3, vec![1]),
        (177, 354, 43, vec![14, 1, 16, 2, 3]),
        (1500, 1500, 0, vec![110]),
    ] {
        let total = rows + offset + 1;
        let q = tensor(g, total, &mut seed)?;
        let k = tensor(g, total, &mut seed)?;
        let v = tensor(g, total, &mut seed)?;
        let y = tensor(g, total, &mut seed)?;
        let mut untouched = vec![0; total * D * 4];
        g.download(y, &mut untouched)?;
        let mut expect = untouched.clone();
        let mut parts = vec![];
        let mut keys = rows;
        for n in contexts {
            parts.push((tensor(g, n, &mut seed)?, tensor(g, n, &mut seed)?, n));
            keys += n;
        }
        let len = rows * D;
        let packed = g.alloc(len * 4)?;
        let rot = g.alloc(len * 4)?;
        let qq = g.alloc(len * 4)?;
        let kk = g.alloc(keys * D * 4)?;
        let vv = g.alloc(keys * D * 4)?;
        let round = Map {
            kind: 11,
            len,
            d: len,
            scale: 1.,
        };
        let branch = Copy {
            src: offset * D,
            dst: 0,
            len,
        };
        let rope = Rope {
            rows,
            heads: 20,
            rot: 10,
            theta: 10000.,
            split: false,
            start: start as f32,
            step: 1.,
        };
        for (src, dst) in [(q, qq), (k, kk)] {
            g.run(branch, packed, src, 0, 0)?;
            g.run(rope, rot, packed, 0, 0)?;
            g.run(round, dst, rot, 0, 0)?;
        }
        g.run(branch, vv, v, 0, 0)?;
        let mut dst = len;
        for &(key, value, n) in &parts {
            let copy = Copy {
                src: 0,
                dst,
                len: n * D,
            };
            g.run(copy, kk, key, 0, 0)?;
            g.run(copy, vv, value, 0, 0)?;
            dst += n * D;
        }
        g.run(
            Attn {
                rows,
                keys,
                heads: 20,
                window: 0,
            },
            rot,
            qq,
            kk,
            vv,
        )?;
        g.run(round, packed, rot, 0, 0)?;
        g.download(packed, &mut expect[offset * D * 4..(offset + rows) * D * 4])?;
        if !g.joint_attention(y, q, k, v, &parts, rows, offset, start)? {
            eprintln!("joint attention unavailable on this architecture");
            return Ok(());
        }
        let mut actual = vec![0; expect.len()];
        g.download(y, &mut actual)?;
        assert!(
            actual == expect,
            "eager rows={rows} offset={offset} keys={keys}"
        );
        g.graph_begin();
        assert!(g.joint_attention(y, q, k, v, &parts, rows, offset, start)?);
        g.graph_end()?;
        g.upload(y, &untouched)?;
        assert!(g.graph_replay()?);
        g.download(y, &mut actual)?;
        assert!(
            actual == expect,
            "graph rows={rows} offset={offset} keys={keys}"
        );
        g.graph_abort();
        assert!(g
            .joint_attention(q, q, k, v, &parts, rows, offset, start)
            .is_err());
        assert!(g
            .joint_attention(y, q, k, v, &parts, rows, usize::MAX, start)
            .is_err());
        for id in [q, k, v, y, packed, rot, qq, kk, vv] {
            g.free(id)?;
        }
        for (k, v, _) in parts {
            g.free(k)?;
            g.free(v)?;
        }
    }
    Ok(())
}
