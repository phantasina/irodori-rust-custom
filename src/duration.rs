//! Single-utterance duration predictor. The tokenizer supplies positions and IDs.
//! Keep all FP32/BF16 hidden states, pooled units and projections on device.
use crate::{
    device::{Device, T},
    model::Conditions,
};
use anyhow::{ensure, Result};
use std::ops::Range;

const ROOT: &str = "duration_predictor";
const OPEN: u8 = 1;
const CLOSE_FIRST: u8 = 2;
const INSIDE_AFTER: u8 = 4;
const SELF_CLOSED: u8 = 8;

#[derive(Debug, Default)]
struct Layout {
    silent: Vec<bool>,
    units: Vec<Range<usize>>,
    /// For each token, indices of the innermost open tag for each tag kind.
    sources: Vec<Vec<usize>>,
}

fn layout(ids: &[u32], codes: &[u8]) -> Layout {
    // The code of the first bracket token strictly to the right decides whether
    // a '[' opens a closed unit. This includes tokens with multiple brackets.
    let mut next_closes = vec![false; ids.len()];
    let mut closes = false;
    for (i, &id) in ids.iter().enumerate().rev() {
        next_closes[i] = closes;
        let code = codes[id as usize];
        if code != 0 {
            closes = code & CLOSE_FIRST != 0;
        }
    }
    let mut stacks: [Vec<usize>; 7] = Default::default();
    let mut out = Layout::default();
    let (mut inside, mut closed) = (false, false);
    for (i, &id) in ids.iter().enumerate() {
        let code = codes[id as usize];
        let opens = code & OPEN != 0;
        if opens {
            closed = if code & INSIDE_AFTER != 0 {
                next_closes[i]
            } else {
                code & SELF_CLOSED != 0
            };
            if closed {
                out.units.push(i..i + 1);
            }
        }
        let member = closed && (inside || opens);
        if member {
            out.units.last_mut().unwrap().end = i + 1;
        }
        if code != 0 {
            inside = code & INSIDE_AFTER != 0;
        }
        // Tokenizer::open verifies the checkpoint's exact pair ordering.
        let tag = (102400..102414).contains(&id);
        if tag {
            let stack = &mut stacks[((id - 102400) / 2) as usize];
            if id % 2 == 0 {
                stack.push(i);
            } else {
                stack.pop();
            }
        }
        let silent = member || tag;
        out.silent.push(silent);
        out.sources.push(if silent {
            vec![]
        } else {
            stacks.iter().filter_map(|s| s.last().copied()).collect()
        });
    }
    out
}

impl Device {
    pub fn duration(&self, ids: &[u32], c: &Conditions) -> Result<f32> {
        let codes = self.bracket_codes()?;
        ensure!(
            !ids.is_empty()
                && ids.len() == c.text.rows
                && ids.iter().all(|&id| (id as usize) < codes.len()),
            "invalid duration tokens"
        );
        let spans = layout(ids, &codes);
        let speaker = match &c.speaker {
            Some(s) => self.range(s, 0, 1)?,
            None => self.w("duration_predictor.null_speaker")?,
        };
        let speaker = self.silu(&speaker)?;
        let pooled = |x: &T| self.silu(&self.mean(x)?);
        let voice = c.voice.as_ref().map(pooled).transpose()?;
        let style = c.style.as_ref().map(pooled).transpose()?;
        let mut h = self.linear(&c.text, "duration_predictor.token_input_proj")?;
        let d = h.d;
        for i in 0..3 {
            let p = format!("{ROOT}.token_blocks.{i}");
            let mut modulation = self.linear(&speaker, &format!("{p}.modulation"))?;
            for (name, x) in [("voice", &voice), ("style", &style)] {
                if let Some(x) = x {
                    modulation = self.add(
                        &modulation,
                        &self.linear(x, &format!("{p}.{name}_modulation"))?,
                    )?;
                }
            }
            let shift = self.slice(&modulation, 0, d)?;
            let scale = self.round(self.unary(&self.slice(&modulation, d, d)?, 9)?)?;
            let gate = self.round(self.unary(&self.slice(&modulation, 2 * d, d)?, 6)?)?;
            let normalized = self.norm(&h, &format!("{p}.norm"), false)?;
            let scaled = self.round(self.map(&normalized, 1, Some(&scale), None, 1.)?)?;
            let x = self.add(&scaled, &shift)?;
            h = self.gated(&h, &gate, &self.mlp(&x, &p)?)?;
            self.dump(&format!("duration_{i}"), &h)?;
        }
        self.duration_sum(&h, spans)
    }

    fn duration_head(&self, h: &T, name: &str) -> Result<T> {
        let prefix = format!("{ROOT}.{name}");
        let norm = self.norm(h, &format!("{prefix}_norm"), false)?;
        let suffix = if name == "scope_rate" {
            "_out_proj"
        } else {
            "_proj"
        };
        let logits = self.linear(&norm, &format!("{prefix}{suffix}"))?;
        self.dump(&format!("duration_{name}{suffix}"), &logits)?;
        Ok(logits)
    }

    fn gather_scalars(&self, x: &T, indices: &[u32]) -> Result<T> {
        let rows = indices.len();
        let ids = self.put(indices, 1)?;
        self.op(
            rows,
            1,
            iro_gpu::Op::Gather { rows, d: 1 },
            x,
            Some(&ids),
            None,
        )
    }

    fn duration_sum(&self, h: &T, layout: Layout) -> Result<f32> {
        let n = h.rows;
        let mut frames = self.unary(&self.duration_head(h, "token_out")?, 12)?;
        if layout.silent.iter().any(|&v| v) {
            let alpha = self.duration_head(h, "scope_rate")?;
            let zero = self.put(&[0f32], 1)?;
            let table = self.cat(&[&alpha, &zero])?;
            let mut log_rate = None;
            for slot in 0..layout
                .sources
                .iter()
                .map(Vec::len)
                .max()
                .unwrap_or_default()
            {
                let ids = layout
                    .sources
                    .iter()
                    .map(|s| s.get(slot).copied().unwrap_or(n) as u32)
                    .collect::<Vec<_>>();
                let rate = self.gather_scalars(&table, &ids)?;
                log_rate = Some(match log_rate {
                    None => rate,
                    Some(acc) => self.map(&acc, 0, Some(&rate), None, 1.)?,
                });
            }
            if let Some(rate) = log_rate {
                frames = self.map(&frames, 1, Some(&self.unary(&rate, 13)?), None, 1.)?;
            }
            let mask = layout
                .silent
                .iter()
                .map(|&s| if s { 0f32 } else { 1. })
                .collect::<Vec<_>>();
            frames = self.map(&frames, 1, Some(&self.put(&mask, 1)?), None, 1.)?;
        }
        if !layout.units.is_empty() {
            // Match the padded head shape and per-token equal sharing. Units
            // are contiguous, so there is no need for scatter-add atomics.
            let pooled = self.put(&vec![0f32; h.len()], h.d)?;
            let mut index = vec![0u32; n];
            let mut share = vec![0f32; n];
            for (i, span) in layout.units.into_iter().enumerate() {
                let mean = self.mean(&self.range(h, span.start, span.len())?)?;
                self.copy(&pooled, &mean, 0, i * h.d, h.d)?;
                let proportion = 1. / span.len() as f32;
                index[span.clone()].fill(i as u32);
                share[span].fill(proportion);
            }
            let unit = self.unary(&self.duration_head(&pooled, "unit_out")?, 12)?;
            let gathered = self.gather_scalars(&unit, &index)?;
            let part = self.map(&gathered, 1, Some(&self.put(&share, 1)?), None, 1.)?;
            frames = self.map(&frames, 0, Some(&part), None, 1.)?;
        }
        // FP32, including for a BF16 model. Only one scalar crosses to the
        // scheduler, which needs it to allocate the diffusion input.
        let total = self.op(
            1,
            1,
            iro_gpu::Op::Mean { rows: n, d: 1 },
            &frames,
            None,
            None,
        )?;
        let log_frames = (self.read(&total)?[0] * n as f32).max(0.).ln_1p();
        if self.trace.is_some() {
            self.dump("duration", &self.put(&[log_frames], 1)?)?;
        }
        Ok(log_frames.exp_m1())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bracket_encoding_and_nested_scopes() {
        let mut codes = vec![0; 102414];
        codes[2] = OPEN | INSIDE_AFTER;
        codes[3] = CLOSE_FIRST;
        codes[4] = OPEN | SELF_CLOSED;
        codes[5] = OPEN | INSIDE_AFTER | CLOSE_FIRST;
        let l = layout(&[1, 2, 1, 3, 4, 1, 2, 1, 5, 1, 3, 1, 2, 1], &codes);
        assert_eq!(l.units, [1..4, 4..5, 6..8, 8..11]);
        assert!(!l.silent[12]);
        let l = layout(
            &[1, 102401, 102400, 102400, 1, 102401, 102402, 1, 102401, 1],
            &codes,
        );
        assert_eq!(l.sources[4], [3]);
        assert_eq!(l.sources[7], [2, 6]);
        assert_eq!(l.sources[9], [6]);
        assert!(l.silent[1]);
    }

    #[test]
    #[ignore = "requires real weights, GPU and tools/golden/capture.py --predict"]
    fn predicted_frames() -> Result<()> {
        let models = std::path::PathBuf::from(std::env::var("IRODORI_MODELS")?);
        let source = std::path::PathBuf::from(std::env::var("GOLDEN")?);
        let trace = std::env::var_os("TRACE").map(Into::into);
        let backend = crate::backend(&std::env::var("BACKEND")?, 0)?;
        let d = Device::open(backend, &models, false, 6144, trace)?;
        let load = |name: &str| -> Result<Vec<f32>> {
            let data = std::fs::read(source.join(format!("{name}.f32")))?;
            Ok(bytemuck::cast_slice(&data).to_vec())
        };
        let optional = |name: &str, width| -> Result<Option<T>> {
            if load(&format!("{name}_mask"))?.iter().any(|&x| x != 0.) {
                return Ok(Some(d.put(&load(name)?, width)?));
            }
            Ok(None)
        };
        let ids = load("ids")?
            .into_iter()
            .map(|x| x as u32)
            .collect::<Vec<_>>();
        let c = Conditions {
            text: d.put(&load("text")?, 512)?,
            speaker: optional("speaker", 768)?,
            voice: optional("voice", 512)?,
            style: optional("style", 512)?,
            prefix: None,
            offset: 0,
            plain: None,
        };
        let frames = d.duration(&ids, &c)?;
        let expected = load("duration")?[0].exp_m1();
        eprintln!("Expected {expected} frames, got {frames}");
        ensure!((frames - expected).abs() < 1e-3, "duration differs");
        Ok(())
    }
}
