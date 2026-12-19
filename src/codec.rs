use crate::{
    device::{Device, T},
    tail_tiles,
};
use anyhow::{ensure, Result};
use iro_gpu::Op;

fn fixed_interval(frames: usize, width: usize, start: usize) -> usize {
    start.saturating_sub(8).min(frames - width)
}

#[test]
fn decoder_window_halos() {
    for frames in 121..=1500usize {
        for block in [102, 103, 104] {
            for start in (0..frames).step_by(block) {
                let left = fixed_interval(frames, 120, start);
                let end = (start + block).min(frames);
                assert!(left <= start.saturating_sub(8));
                assert!(left + 120 >= (end + 8).min(frames));
                assert!(left + 120 <= frames);
            }
        }
    }
}

impl Device {
    fn param(&self, key: &str) -> Result<T> {
        self.cached(key, || self.raw(true, key, false, true))
    }
    fn conv_weights(&self, key: &str, transpose: bool) -> Result<T> {
        self.cached(key, || {
            let v = self.raw(true, &format!("{key}.weight_v"), false, false)?;
            let g = self.raw(true, &format!("{key}.weight_g"), false, false)?;
            let (rows, d) = (v.rows, v.d);
            ensure!(g.len() == rows, "weight norm mismatch {key}");
            let w = self.op(rows, d, Op::WeightNorm { rows, d }, &v, Some(&g), None)?;
            if transpose {
                self.op(d, rows, Op::Transpose { rows, d }, &w, None, None)
            } else {
                Ok(w)
            }
        })
    }
    fn conv(&self, x: &T, key: &str, stride: usize, dilation: usize) -> Result<T> {
        self.measured("conv", || self.conv_inner(x, key, stride, dilation))
    }
    fn conv_inner(&self, x: &T, key: &str, stride: usize, dilation: usize) -> Result<T> {
        let w = self.conv_weights(key, false)?;
        let b = self.param(&format!("{key}.bias"))?;
        let k = w.d / x.d;
        ensure!(
            k >= stride && w.d == k * x.d && x.rows.is_multiple_of(stride),
            "conv shape {key}"
        );
        if k == 7
            && stride == 1
            && dilation == 1
            && w.rows == 1
            && x.d == 96
            && std::env::var("IRO_MONO7").as_deref() != Ok("0")
        {
            if let Some(y) = self.conv7_mono(x, &w, &b)? {
                return Ok(y);
            }
        }
        let encoder = (key.starts_with("encoder.") || key == "quantizer.in_proj")
            && self.prefer_encoder_linear();
        if !encoder && k == 7 && stride == 1 && w.rows == x.d {
            if let Some(y) = self.conv7(x, &w, &b, dilation)? {
                return Ok(y);
            }
        }
        let project = |input: &T| {
            if encoder {
                if let Some(y) = self.encoder_linear(input, &w, &b)? {
                    return Ok(y);
                }
            }
            self.gemm(input, &w, Some(&b), iro_gpu::Dtype::F32)
        };
        if k == 1 {
            return project(x);
        }
        let rows = x.rows / stride;
        let input = x.rows;
        let channels = x.d;
        let pad = (k - stride) * dilation / 2;
        let cols = self.op(
            rows,
            w.d,
            Op::Im2col {
                rows,
                input,
                channels,
                k,
                stride,
                pad,
                dilation,
            },
            x,
            None,
            None,
        )?;
        project(&cols)
    }
    fn up(&self, x: &T, key: &str, stride: usize) -> Result<T> {
        let w = self.conv_weights(key, true)?;
        let b = self.param(&format!("{key}.bias"))?;
        let cols = self.gemm(x, &w, None, iro_gpu::Dtype::F32)?;
        let input = x.rows;
        let rows = input * stride;
        let channels = b.len();
        let k = stride * 2;
        ensure!(cols.d == channels * k, "up shape {key}");
        let y = self.op(
            rows,
            channels,
            Op::Col2im {
                rows,
                input,
                channels,
                k,
                stride,
                pad: stride / 2,
            },
            &cols,
            None,
            None,
        )?;
        self.map(&y, 0, Some(&b), None, 1.)
    }
    fn snake(&self, x: &T, key: &str) -> Result<T> {
        let a = self.param(&format!("{key}.alpha"))?;
        ensure!(a.len() == x.d, "snake channels");
        self.measured("snake", || self.map(x, 7, Some(&a), None, 1.))
    }
    fn res(&self, x: &T, key: &str, dilation: usize) -> Result<T> {
        if (matches!(x.d, 96 | 192 | 384) && x.len() >= 2_097_152
            || self.fixed_fp16_window() && key.starts_with("decoder."))
            && self.fused_residual()
        {
            let params = [
                self.param(&format!("{key}.block.0.alpha"))?,
                self.conv_weights(&format!("{key}.block.1"), false)?,
                self.param(&format!("{key}.block.1.bias"))?,
                self.param(&format!("{key}.block.2.alpha"))?,
                self.conv_weights(&format!("{key}.block.3"), false)?,
                self.param(&format!("{key}.block.3.bias"))?,
            ];
            if let Some(y) = self.measured("residual7", || self.residual7(x, &params, dilation))? {
                return Ok(y);
            }
        }
        let mut h = self.snake(x, &format!("{key}.block.0"))?;
        h = self.conv(&h, &format!("{key}.block.1"), 1, dilation)?;
        h = self.snake(&h, &format!("{key}.block.2"))?;
        h = self.conv(&h, &format!("{key}.block.3"), 1, 1)?;
        self.map(&h, 0, Some(x), None, 1.)
    }
    fn decode_stage(&self, x: T, stage: usize) -> Result<T> {
        self.decode_stage_region(x, stage, 0, 0)
    }
    fn decode_stage_region(&self, mut x: T, stage: usize, left: usize, right: usize) -> Result<T> {
        let name = ["decoder_1", "decoder_2", "decoder_3", "decoder_4"][stage - 1];
        self.measured(name, || {
            let key = format!("decoder.model.{stage}.block");
            let base = 6 * (stage - 1);
            let capture = |i: usize, t: &T| self.dump(&format!("decoder_{}", base + i), t);
            x = self.snake(&x, &format!("{key}.0"))?;
            capture(1, &x)?;
            x = self.measured("conv_transpose", || {
                self.up(&x, &format!("{key}.1"), [12, 10, 8, 2][stage - 1])
            })?;
            capture(2, &x)?;
            if left + right != 0 {
                x = self.range(&x, left, x.rows - left - right)?;
            }
            for (j, (i, dil)) in [(4, 1), (5, 3), (8, 9)].into_iter().enumerate() {
                x = self.res(&x, &format!("{key}.{i}"), dil)?;
                capture(3 + j, &x)?
            }
            capture(6, &x)?;
            Ok(x)
        })
    }
    fn decode_tail(&self, x: T) -> Result<T> {
        let mut y = self.decode_stage(x, 3)?;

        y = self.decode_stage(y, 4)?;

        y = self.snake(&y, "decoder.wm_model.encoder_block.pre.0")?;
        y = self.conv(&y, "decoder.wm_model.encoder_block.pre.1", 1, 1)?;
        self.unary(&y, 6)
    }
    fn decode_part(&self, z: &T, step: usize, skip: usize, keep: usize) -> Result<T> {
        let mut x = self.conv(z, "quantizer.out_proj", 1, 1)?;
        self.dump("out_proj", &x)?;
        x = self.conv(&x, "decoder.model.0", 1, 1)?;
        self.dump("decoder_0", &x)?;
        x = self.decode_stage(x, 1)?;
        // Stage 2 dilated residuals need 39 rows and tail tiles need 16.
        // Keep 64 on either interior edge. Cropping after transposed
        // convolution retains its full context and the true signal ends.
        let (left, right) = if self.decoder_window(step) == 0
            && std::env::var("IRO_TRIM_STAGE2").as_deref() == Ok("1")
        {
            (
                (skip * 120).saturating_sub(64),
                ((z.rows - skip - keep) * 120).saturating_sub(64),
            )
        } else {
            (0, 0)
        };
        x = self.decode_stage_region(x, 2, left, right)?;
        if x.rows <= step && skip == 0 && keep == z.rows {
            return self.decode_tail(x);
        }
        let output = self.empty(keep * 1920, 1)?;
        let mut offset = 0;
        for (first, width, crop, n) in tail_tiles(x.rows, step, skip * 120 - left, keep * 120)? {
            // Keep the requested output stride. Below 2^21 elements the
            // fused residual dispatch changes, so extend the real input
            // context (1536 elements per row) and crop the extra samples.
            let width = if self.decoder_window(step) > 0 {
                width.max(1408).min(x.rows)
            } else {
                width
            };
            let start = first.min(x.rows - width);
            let audio = self.decode_tail(self.range(&x, start, width)?)?;
            self.copy(&output, &audio, crop + (first - start) * 16, offset, n)?;
            offset += n;
        }
        Ok(output)
    }
    pub fn decode(&self, z: &T, step: usize) -> Result<T> {
        self.with_decoder_math(|| self.decode_tiles(z, step))
    }
    pub(crate) fn decoder_window(&self, step: usize) -> usize {
        if (self.fixed_fp16_window()
            || self.decoder_math() == "tf32"
                && std::env::var("IRO_TF32_WINDOW").as_deref() != Ok("0"))
            && step >= 1024
            && self.compact_tail(step)
        {
            120
        } else {
            0
        }
    }
    fn decode_tiles(&self, z: &T, step: usize) -> Result<T> {
        ensure!(z.d == 32, "decoder expects 32 channels");
        // Bound the im2col workspace of stage 2. Inverting the two earlier
        // strides adds ceil((9+39+5)/10)=6, then 5, and 3 for the stem.
        if step == 0 {
            return self.decode_part(z, usize::MAX, 0, z.rows);
        }
        // Use real neighbouring frames for the last window. Varying the
        // row count can change how cuBLAS reduces the same dot products.
        // Preserve both physical ends and at least eight frames per halo.
        let width = self.decoder_window(step);
        let block = if width > 0 {
            width
        } else {
            step.div_ceil(120) * 3
        };
        if z.rows <= block {
            return self.decode_part(z, step, 0, z.rows);
        }
        // Skip upsampling the halo. Low-memory TF32 requests only shrink
        // the tail tiles, so stage 2 still sees the same row count.
        let compact = self.compact_tail(step);
        let block = if width > 0 {
            (step * 3 / 120).clamp(102, width - 16)
        } else if compact {
            step * 3 / 120
        } else {
            block
        };
        let out = self.empty(z.rows * 1920, 1)?;
        for start in (0..z.rows).step_by(block) {
            let end = (start + block).min(z.rows);
            let (left, right) = if width > 0 {
                let left = fixed_interval(z.rows, width, start);
                (left, left + width)
            } else {
                (start.saturating_sub(8), (end + 8).min(z.rows))
            };
            let count = block.min(z.rows - start);
            let (skip, keep, crop) = if compact {
                (start - left, count, 0)
            } else {
                (0, right - left, start - left)
            };
            let a = self.decode_part(&self.range(z, left, right - left)?, step, skip, keep)?;
            self.copy(&out, &a, crop * 1920, start * 1920, count * 1920)?;
        }
        Ok(out)
    }
    fn encode_part(&self, x: &T) -> Result<T> {
        let mut x = self.conv(x, "encoder.block.0", 1, 1)?;
        self.dump("encoder_0", &x)?;
        for (i, stride) in [2, 8, 10, 12].into_iter().enumerate() {
            let key = format!("encoder.block.{}.block", i + 1);
            for (j, dil) in [1, 3, 9].into_iter().enumerate() {
                x = self.res(&x, &format!("{key}.{j}"), dil)?
            }
            x = self.snake(&x, &format!("{key}.3"))?;
            x = self.conv(&x, &format!("{key}.4"), stride, 1)?;
            self.dump(&format!("encoder_{}", i + 1), &x)?;
        }
        x = self.snake(&x, "encoder.block.5")?;
        self.dump("encoder_5", &x)?;
        x = self.conv(&x, "encoder.block.6", 1, 1)?;
        self.dump("encoder_6", &x)?;
        x = self.conv(&x, "quantizer.in_proj", 1, 1)?;
        self.slice(&x, 0, 32)
    }
    pub fn encode_audio(&self, wav: &[f32]) -> Result<T> {
        ensure!(
            wav.len() > 960 && wav.len() <= 120 * 48000,
            "reference length outside (0.02,120] seconds"
        );
        let frames = wav.len().div_ceil(1920);
        let mut padded = wav.to_vec();
        padded.extend(wav.iter().rev().skip(1).take(frames * 1920 - wav.len()));
        let x = self.put(&padded, 1)?;
        self.dump("reference", &x)?;
        if frames <= 64 {
            let z = self.encode_part(&x)?;
            self.dump("reference_latent", &z)?;
            return Ok(z);
        }
        let z = self.empty(frames, 32)?;
        // Encoder receptive radius < 8 frames including all four strided convolutions.
        for start in (0..frames).step_by(48) {
            let left = start.saturating_sub(8);
            let end = (start + 48).min(frames);
            let right = (end + 8).min(frames);
            let h = self.encode_part(&self.range(&x, left * 1920, (right - left) * 1920)?)?;
            self.copy(&z, &h, (start - left) * 32, start * 32, (end - start) * 32)?;
        }
        self.dump("reference_latent", &z)?;
        Ok(z)
    }
}
