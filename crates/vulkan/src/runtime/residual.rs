use super::{vk, Grid, Id, Vulkan, RES1, RES7};
use anyhow::{ensure, Context, Result};
use iro_gpu::Backend;
use vk::DescriptorBufferInfo as View;

// Reserve the parameter pack at the start of an existing sampling page.
// A tile begins on a 64-row boundary. Balance chunks instead of creating
// one very small final dispatch with too few workgroups.
fn tiles(mut scratch: View, rows: usize, channels: usize, align: u64) -> Option<(View, usize)> {
    let stride = 4 * channels;
    let header = ((channels + 4) * stride) as u64;
    let reserved = header.next_multiple_of(align.max(16));
    scratch.offset = scratch.offset.checked_add(reserved)?;
    scratch.range = scratch.range.checked_sub(reserved)?;
    let cap = (scratch.range as usize / stride) / 64 * 64;
    if cap == 0 || rows == 0 {
        return None;
    }
    let width = rows.div_ceil(rows.div_ceil(cap)).next_multiple_of(64);
    Some((scratch, width))
}

// Coalesce read-only tensors on the same allocation page into one binding.
// The shaders access only the validated slices, never gaps or padding.
fn combine<const N: usize>(views: [View; N], limit: u32) -> Option<(View, [u32; N])> {
    let mut merged = views[0];
    let mut end = 0;
    for v in views {
        if v.buffer != merged.buffer || v.offset % 16 != 0 {
            return None;
        }
        merged.offset = merged.offset.min(v.offset);
        end = end.max(v.offset.checked_add(v.range)?);
    }
    merged.range = end - merged.offset;
    if merged.range > u64::from(limit) {
        return None;
    }
    Some((
        merged,
        views.map(|v| ((v.offset - merged.offset) / 4) as u32),
    ))
}

impl Vulkan {
    pub(super) fn residual(
        &mut self,
        [out, temp, x]: [Id; 3],
        weights: [Id; 6],
        rows: usize,
        channels: usize,
        dilation: usize,
    ) -> Result<bool> {
        let diagnostic = std::env::var("IRO_VULKAN_RESIDUAL_STATS").as_deref() == Ok("1");
        let status = |reason: &str| {
            if diagnostic {
                eprintln!(
                    "vk_residual rows={rows} channels={channels} dilation={dilation} {reason}"
                );
            }
        };
        // Descriptor spans can cover several allocations. Never expose
        // them to graph alias analysis, which keys by allocation start.
        if rows <= 1
            || self.capture.is_some()
            || self.pipelines[RES7] == vk::Pipeline::null()
            || self.pipelines[RES1] == vk::Pipeline::null()
            || !matches!(channels, 96 | 192 | 384)
            || !matches!(dilation, 1 | 3 | 9)
            || std::env::var_os("IRO_VULKAN_NO_CONV7").is_some()
        {
            status("unsupported");
            return Ok(false);
        }
        ensure!(
            temp != x && out != x && !weights.contains(&out) && !weights.contains(&temp),
            "residual buffer alias"
        );
        let len = rows.checked_mul(channels).context("residual size")?;
        ensure!(
            len > 0 && len <= u32::MAX as usize,
            "invalid residual length"
        );
        let view = |id, count: usize| -> Result<View> {
            let mut v = self.arena.view(id)?;
            let bytes = count as u64 * 4;
            ensure!(v.range >= bytes, "undersized residual buffer");
            v.range = bytes;
            Ok(v)
        };
        let [a0, w1, b1, a2, w3, b3] = weights;
        let x = view(x, len)?;
        let y = view(out, len)?;
        let (tmp, width) = if out == temp {
            if !self.reuse_residual7_output(rows, channels) {
                return Ok(false);
            }
            let packed = self.mlp_scratch.context("missing residual workspace")?;
            let align = self
                .adapter
                .props
                .limits
                .min_storage_buffer_offset_alignment;
            let Some(parts) = tiles(self.arena.view(packed)?, rows, channels, align) else {
                return Ok(false);
            };
            parts
        } else {
            (view(temp, len)?, rows)
        };
        let w1 = view(w1, channels * channels * 7)?;
        let limit = self.adapter.props.limits.max_storage_buffer_range;
        let [a0, b1, a2] = [
            view(a0, channels)?,
            view(b1, channels)?,
            view(a2, channels)?,
        ];
        let [w3, b3] = [view(w3, channels * channels)?, view(b3, channels)?];
        let force = std::env::var("IRO_VULKAN_RESIDUAL_PACK").as_deref() == Ok("1");
        let limit = if force { 0 } else { limit };
        let params = combine([a0, b1, a2], limit);
        let linear = combine([w3, b3], limit);
        let ((params, offsets), (pointwise, matrix)) = match (params, linear) {
            (Some(p), Some(w)) => (p, w),
            _ => {
                // Decoding follows sampling on the same queue. No graph
                // reuses packed activations from a previous execution.
                let id = match self.residual_scratch.or(self.mlp_scratch) {
                    Some(id) => id,
                    None => match self.alloc(384 * (384 + 4) * 4) {
                        Ok(id) => {
                            self.residual_scratch = Some(id);
                            id
                        }
                        Err(_) => {
                            status("workspace_unavailable");
                            return Ok(false);
                        }
                    },
                };
                let mut scratch = self.arena.view(id)?;
                let n = channels;
                scratch.range = (n * (n + 4) * 4) as u64;
                let p = if let Some(p) = params {
                    p
                } else {
                    self.enqueue(
                        Grid::element(&[14, 3 * n, n, 2 * n, 0])?,
                        [scratch, a0, b1, a2],
                    )?;
                    (scratch, [0, n as u32, (2 * n) as u32])
                };
                let w = if let Some(w) = linear {
                    w
                } else {
                    let len = n * n + n;
                    self.enqueue(
                        Grid::element(&[14, len, n * n, len, 3 * n])?,
                        [scratch, w3, b3, b3],
                    )?;
                    (scratch, [(3 * n) as u32, (3 * n + n * n) as u32])
                };
                status(match (params.is_none(), linear.is_none()) {
                    (true, true) => "packed_both",
                    (false, true) => "packed_linear",
                    _ => "packed_snake",
                });
                (p, w)
            }
        };
        let w1 = if self.vae {
            self.pack_vae7(w1, channels, out == temp)?
        } else {
            w1
        };
        for start in (0..rows).step_by(width) {
            let count = (rows - start).min(width);
            let mut first = Grid::conv7(count, channels, dilation, true)?;
            let mut second = Grid::conv7(count, channels, 1, true)?;
            first.shader = RES7;
            first.constants[3..6].copy_from_slice(&offsets);
            first.constants[6] = start as u32;
            first.constants[7] = rows as u32;
            second.shader = RES1;
            second.constants[3..5].copy_from_slice(&matrix);
            second.constants[6] = start as u32;
            if self.vae {
                first.vae(super::VAE_RES7);
                second.vae(super::VAE_RES1);
            }
            self.enqueue(first, [tmp, x, w1, params])?;
            self.enqueue(second, [y, tmp, pointwise, x])?;
        }
        status(if out == temp { "tiled" } else { "fused" });
        Ok(true)
    }
}

#[test]
fn residual_tiles_fit() {
    for bytes in [super::MLP_BYTES, 3008 * 1280 * 2] {
        for (rows, c) in [
            (2, 96),
            (66048, 96),
            (33024, 192),
            (14160, 384),
            (14161, 384),
        ] {
            for align in [16, 256, 4096] {
                let (tmp, width) =
                    tiles(View::default().range(bytes as u64), rows, c, align).unwrap();
                assert!(tmp.offset >= ((c + 4) * c * 4) as u64);
                assert_eq!(tmp.offset % align, 0);
                assert!(width * c * 4 <= tmp.range as usize);
                assert_eq!(width % 64, 0);
                assert_eq!(tmp.offset + tmp.range, bytes as u64);
            }
        }
    }
}

#[test]
#[ignore = "scheduled BF16 Vulkan GPU required"]
fn residual_tile_boundaries() -> Result<()> {
    if !super::option("IRO_VULKAN_RESIDUAL_TILES", false) {
        return Ok(());
    }
    let mut g = super::open_device(0, true)?;
    g.set_bf16(true);
    if !g.prefer_residual7() {
        return Ok(());
    }
    let _ = g.packed_buffer()?.context("missing packed workspace")?;
    for (rows, c, d) in [
        (66048, 96, 1),
        (66049, 96, 9),
        (33024, 192, 3),
        (33025, 192, 9),
    ] {
        let mut weights = [0; 6];
        for (i, len) in [c, 7 * c * c, c, c, c * c, c].into_iter().enumerate() {
            weights[i] = g.alloc(len * 4)?;
            g.normal(weights[i], len, 76, i as u32)?;
        }
        let len = rows * c;
        let x = g.alloc(len * 4)?;
        let y = g.alloc(len * 4)?;
        let tmp = g.alloc(len * 4)?;
        g.normal(x, len, 79, 0)?;
        let mut expected = vec![0u32; len];
        let mut actual = expected.clone();
        assert!(g.reuse_residual7_output(rows, c));
        assert!(g.residual7(y, tmp, x, weights, rows, c, d)?);
        g.download(y, bytemuck::cast_slice_mut(&mut expected))?;
        g.upload(y, &vec![0; len * 4])?;
        assert!(g.residual7(y, y, x, weights, rows, c, d)?);
        g.download(y, bytemuck::cast_slice_mut(&mut actual))?;
        let diff = actual.iter().zip(&expected).filter(|(a, b)| a != b).count();
        println!("rows={rows} c={c} d={d} diff={diff}/{len}");
        assert_eq!(diff, 0);
        assert!(actual.iter().all(|&x| f32::from_bits(x).is_finite()));
        for tiles in [false, true, true, false] {
            g.sync()?;
            let start = std::time::Instant::now();
            for _ in 0..10 {
                assert!(g.residual7(y, if tiles { y } else { tmp }, x, weights, rows, c, d)?);
            }
            g.sync()?;
            println!(
                "rows={rows} c={c} d={d} tiled={tiles} {:.3} us",
                start.elapsed().as_secs_f64() * 1e5
            );
        }
        for id in [x, y, tmp].into_iter().chain(weights) {
            g.free(id)?;
        }
    }
    Ok(())
}

#[test]
fn span_checks() {
    use ash::vk::Handle;
    let v = |buffer, offset, len| {
        View::default()
            .buffer(vk::Buffer::from_raw(buffer))
            .offset(offset)
            .range(len)
    };
    let a = v(1, 128, 64);
    let b = v(1, 16, 80);
    let (span, offsets) = combine([a, b], 176).unwrap();
    assert_eq!((span.offset, span.range, offsets), (16, 176, [28, 0]));
    assert!(combine([a, b], 175).is_none());
    assert!(combine([a, v(2, 16, 80)], 512).is_none());
    assert!(combine([a, v(1, 4, 80)], 512).is_none());
}

#[test]
#[ignore = "scheduled Vulkan GPU required"]
fn upsample_tiles() -> Result<()> {
    use iro_gpu::{Dtype, Op};
    let mut g = super::open_device(0, true)?;
    g.set_bf16(true);
    if !g.reference_schedule() || g.pipelines[super::UP96] == vk::Pipeline::null() {
        eprintln!("skip upsample_tiles: requires IRO_VULKAN_UP96=1 on compatible RF hardware");
        return Ok(());
    }
    for (m, n, k) in [
        (118, 18432, 1536),
        (1416, 7680, 768),
        (4128, 3072, 384),
        (33024, 384, 192),
    ] {
        let op = Op::Linear {
            m,
            n,
            k,
            dtype: Dtype::F32,
        };
        let x = g.alloc(m * k * 4)?;
        let w = g.alloc(n * k * 4)?;
        let y = g.alloc(m * n * 4)?;
        g.normal(x, m * k, 42, 0)?;
        g.normal(w, n * k, 42, 1)?;
        let mut expected = vec![0u32; m * n];
        let mut actual = expected.clone();
        g.reference_rf = false;
        g.run(op, y, x, w, 0)?;
        g.download(y, bytemuck::cast_slice_mut(&mut expected))?;
        g.reference_rf = true;
        g.graph_begin();
        g.run(op, y, x, w, 0)?;
        g.graph_end()?;
        for replay in [false, true] {
            if replay {
                g.upload(y, &vec![0; m * n * 4])?;
                assert!(g.graph_replay()?);
            }
            g.download(y, bytemuck::cast_slice_mut(&mut actual))?;
            let diff = actual.iter().zip(&expected).filter(|(x, y)| x != y).count();
            println!(
                "M={m} N={n} K={k} replay={replay} diff={diff}/{}",
                actual.len()
            );
            assert_eq!(diff, 0);
            assert!(actual.iter().all(|&x| f32::from_bits(x).is_finite()));
        }
        for fast in [false, true, true, false] {
            g.reference_rf = fast;
            g.sync()?;
            let t = std::time::Instant::now();
            for _ in 0..10 {
                g.run(op, y, x, w, 0)?;
            }
            g.sync()?;
            println!(
                "M={m} N={n} K={k} up96={fast} {:.3} us",
                t.elapsed().as_secs_f64() * 1e5
            );
        }
        for id in [x, w, y] {
            g.free(id)?;
        }
    }
    Ok(())
}
