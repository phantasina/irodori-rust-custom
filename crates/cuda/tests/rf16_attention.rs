//! Bitwise SM120 comparison of both visible and graph-only packed K8 outputs.
use anyhow::Result;
use iro_gpu::{Backend, Dtype, Id, Op};

const D: usize = 1280;

fn input(g: &mut dyn Backend, rows: usize, seed: &mut u32, scale: f32) -> Result<Id> {
    let bytes: Vec<_> = (0..rows * D)
        .flat_map(|_| {
            *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (((*seed >> 8) as f32 / 8388608. - 1.) * scale).to_le_bytes()
        })
        .collect();
    let id = g.alloc(bytes.len())?;
    g.upload(id, &bytes)?;
    Ok(id)
}

fn run(mode: &str) -> Result<Vec<Vec<u8>>> {
    std::env::set_var("IRO_CUDA_HEAD_KV", mode);
    std::env::set_var("IRO_CUDA_SHORT_PACKED", mode);
    let mut backend = iro_cuda::open(0)?;
    let g = &mut *backend;
    g.set_bf16(true);
    if !g.prefer_packed_attention() {
        eprintln!("packed attention unavailable on this device");
        return Ok(Vec::new());
    }
    let mut seed = 321u32;
    let mut weights = [0; 6];
    for w in &mut weights[..4] {
        let src = input(g, D, &mut seed, 0.05)?;
        *w = g.alloc(2 * D * D)?;
        g.run(Op::Pack { len: D * D }, *w, src, 0, 0)?;
        g.free(src)?;
    }
    weights[4] = input(g, 1, &mut seed, 1.5)?;
    weights[5] = input(g, 1, &mut seed, 1.5)?;
    let table = input(g, 72, &mut seed, 0.5)?;
    let mut outputs = Vec::new();
    // Exact 64-key tiles, a one-key tail, partial queries and CFG branches
    // with different context sizes sharing the same packed Q workspace.
    for (rows, extra, branches) in [
        (50, 11, 1),
        (50, 11, 3),
        (1024, 64, 1),
        (1025, 64, 1),
        (1087, 1, 1),
        (1500, 124, 3),
    ] {
        let m = rows * branches;
        let bytes = m * D * 4;
        let k = input(g, extra, &mut seed, 1.)?;
        let v = input(g, extra, &mut seed, 1.)?;
        let mut ctx = vec![vec![]; branches];
        ctx[0].push((k, v, extra));
        let x = input(g, m, &mut seed, 1.)?;
        let a = g.alloc(bytes)?;
        let y = g.alloc(bytes)?;
        let tmp = g.alloc(bytes)?;
        for project in [false, true] {
            g.graph_begin();
            assert!(g.packed_adaln(a, x, table, m, 0)?);
            assert!(g.packed_attention(y, a, weights, &ctx, m, 17)?);
            if project {
                // The residual overwrites y and the next AdaLN overwrites
                // tmp, making both float intermediates dead on replay.
                g.run(
                    Op::Linear {
                        m,
                        n: D,
                        k: D,
                        dtype: Dtype::Bf16,
                    },
                    tmp,
                    y,
                    weights[0],
                    0,
                )?;
                g.run(
                    Op::Modulate {
                        rows: m,
                        index: 0,
                        gated: true,
                    },
                    y,
                    x,
                    table,
                    tmp,
                )?;
                assert!(g.packed_adaln(tmp, y, table, m, 3)?);
            }
            g.graph_end()?;
            let mut eager = vec![0; bytes];
            g.download(y, &mut eager)?;
            let mut replay = vec![0; bytes];
            g.upload(y, &replay)?;
            assert!(g.graph_replay()?);
            g.download(y, &mut replay)?;
            assert!(eager == replay, "mode={mode} rows={rows} project={project}");
            g.graph_abort();
            outputs.push(replay);
        }
        for id in [x, k, v, a, y, tmp] {
            g.free(id)?;
        }
    }
    Ok(outputs)
}

#[test]
#[ignore = "requires CUDA SM120"]
fn matrix_k8_bitwise() -> Result<()> {
    // A separate integration test process keeps these settings local.
    for flag in [
        "IRO_CUDA_SHORT_LT",
        "IRO_CUDA_PREFETCH",
        "IRO_CUDA_FLASH",
        "IRO_CUDA_FUSE_RESIDUAL",
        "IRO_CUDA_REUSE_X",
        "IRO_CUDA_ADALN",
        "IRO_CUDA_GRAPHS",
        "IRO_CUDA_QKV",
        "IRO_CUDA_JOINT",
        "IRO_CUDA_RF",
        "IRO_CUDA_GEMM",
    ] {
        std::env::remove_var(flag);
    }
    let reference = run("0")?;
    if reference.is_empty() {
        return Ok(());
    }
    let candidate = run("1")?;
    assert_eq!(candidate.len(), reference.len());
    for (i, (a, b)) in reference.iter().zip(&candidate).enumerate() {
        assert!(a == b, "case {i} differs from the original CUDA path");
    }
    Ok(())
}
