//! A small graph-only peephole pass. Every candidate has already been
//! shape-checked by the eager execution that recorded this command list.
use super::{Command, Dtype, Op, Residual};

/// The projection is still visible after replay. Writing it in the residual
/// kernel is safe only if the gate table and skip input don't read it.
pub(super) fn projection_residual(commands: &[Command]) -> Option<Residual> {
    match_projection(commands, false)
}

pub(super) fn match_projection(commands: &[Command], discard: bool) -> Option<Residual> {
    let &[(
        Op::Linear {
            m,
            n: 1280,
            k: 1280,
            dtype: Dtype::Bf16,
        },
        tmp,
        _,
        _,
        0,
    ), (
        Op::Modulate {
            rows,
            index,
            gated: true,
        },
        out,
        x,
        table,
        branch,
    ), ..] = commands
    else {
        return None;
    };
    // Keep the original expansion for large projections. The short sweep
    // covers up to three 128-row branches, with no consistent win at 60 s.
    ((discard || m <= 3 * 128) && m == rows && tmp == branch && ![x, table, out].contains(&tmp))
        .then_some(Residual {
            discard,
            out,
            x,
            table,
            index,
        })
}

/// Guaranteed number of consecutive f32 values overwritten at offset zero.
/// Unknown or partial writes are conservative barriers.
pub(super) fn written(op: Op) -> usize {
    match op {
        Op::Modulate { rows, .. } => rows * 1280,
        Op::Linear { m, n, .. } => m * n,
        Op::Map { len, .. } | Op::Copy { dst: 0, len, .. } => len,
        Op::Norm { rows, d, .. }
        | Op::Gather { rows, d }
        | Op::Slice { rows, d, .. }
        | Op::Transpose { rows, d } => rows * d,
        Op::Rope { rows, heads, .. } | Op::Attn { rows, heads, .. } => rows * heads * 64,
        _ => 0,
    }
}

/// Redirect a point op directly into the following rounding output only if
/// the unrounded temporary cannot escape. A plain last-reader test is not
/// enough since all live buffers can be downloaded after graph replay.
pub(super) fn fold(commands: &[Command]) -> bool {
    let [(op, tmp, a, b, c), (Op::Map { kind: 11, len, .. }, out, src, _, _), tail @ ..] = commands
    else {
        return false;
    };
    if !matches!(op, Op::Map { .. } | Op::Norm { .. } | Op::Rope { .. })
        || tmp != src
        || *len != written(*op)
        || [a, b, c].contains(&out)
    {
        return false;
    }
    for &(next, dst, x, y, z) in tail {
        if [x, y, z].contains(tmp) {
            return false;
        }
        if dst == *tmp {
            return written(next) >= *len;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn projection_residual_requires_an_independent_skip_and_gate() {
        let linear = (
            Op::Linear {
                m: 32,
                n: 1280,
                k: 1280,
                dtype: Dtype::Bf16,
            },
            3,
            1,
            2,
            0,
        );
        let gate = |rows, x, table, branch| {
            (
                Op::Modulate {
                    rows,
                    index: 69,
                    gated: true,
                },
                1,
                x,
                table,
                branch,
            )
        };
        let valid = gate(32, 4, 5, 3);
        assert!(projection_residual(&[linear, valid]).is_some());
        for rows in [384, 385, 1500, 4500] {
            let mut projection = linear;
            if let Op::Linear { m, .. } = &mut projection.0 {
                *m = rows;
            }
            assert_eq!(
                projection_residual(&[projection, gate(rows, 4, 5, 3)]).is_some(),
                rows <= 384
            );
        }
        for rejected in [
            gate(31, 4, 5, 3),
            gate(32, 3, 5, 3),
            gate(32, 4, 3, 3),
            gate(32, 4, 5, 6),
        ] {
            assert!(projection_residual(&[linear, rejected]).is_none());
        }
        let mut biased = linear;
        biased.4 = 6;
        assert!(projection_residual(&[biased, valid]).is_none());
    }
    fn map(kind: u32, out: usize, x: usize) -> Command {
        (
            Op::Map {
                len: 3,
                d: 3,
                kind,
                scale: 1.,
            },
            out,
            x,
            0,
            0,
        )
    }
    #[test]
    fn only_overwritten_scratch_is_removed() {
        let u = map(2, 3, 1);
        let r = map(11, 4, 3);
        let v = map(6, 3, 4);
        assert!(fold(&[u, r, v]));
        assert!(!fold(&[u, r]));
        assert!(!fold(&[u, r, map(2, 5, 3), v]));
        assert!(!fold(&[u, map(11, 1, 3), v]));
        assert!(!fold(&[
            u,
            r,
            (
                Op::Copy {
                    src: 0,
                    dst: 1,
                    len: 3
                },
                3,
                4,
                0,
                0
            )
        ]));
        assert!(!fold(&[
            u,
            r,
            (
                Op::Copy {
                    src: 0,
                    dst: 0,
                    len: 2
                },
                3,
                4,
                0,
                0
            )
        ]));
    }
}
