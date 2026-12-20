use crate::{
    audio, backend,
    device::{Device, T},
    flow::Sampling,
    model::Conditions,
};
use anyhow::{ensure, Result};
use iro_weights::lora::LoraDeltaSet;
use iro_weights::Tokenizer;

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    fs,
    path::{Path, PathBuf},
    time::Instant,
};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Reference {
    File(PathBuf),
    Files(Vec<PathBuf>),
}
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(default)]
pub struct Request {
    #[serde(alias = "input")]
    pub text: String,
    pub seconds: Option<f64>,
    pub min_seconds: f64,
    pub max_seconds: Option<f64>,
    pub duration_scale: f32,
    pub trim_tail: bool,
    pub tail_window_size: usize,
    pub tail_std_threshold: f32,
    pub tail_mean_threshold: f32,
    pub seed: Option<u64>,
    #[serde(alias = "ref_wav", alias = "refer_wav_path")]
    pub reference_audio: Option<Reference>,
    pub ref_normalize_db: Option<f32>,
    pub ref_ensure_max: bool,
    pub max_ref_seconds: Option<f64>,
    pub original_text: Option<String>,
    pub continuation_wav: Option<PathBuf>,
    pub voice_caption: Option<String>,
    #[serde(alias = "emotion_text")]
    pub style_caption: Option<String>,
    #[serde(flatten)]
    pub sampler: Sampling,
}
impl Default for Request {
    fn default() -> Self {
        Self {
            text: String::new(),
            seconds: None,
            min_seconds: 0.5,
            max_seconds: None,
            duration_scale: 1.,
            trim_tail: true,
            tail_window_size: 20,
            tail_std_threshold: 0.05,
            tail_mean_threshold: 0.1,
            seed: None,
            reference_audio: None,
            ref_normalize_db: Some(-16.),
            ref_ensure_max: true,
            max_ref_seconds: None,
            original_text: None,
            continuation_wav: None,
            voice_caption: None,
            style_caption: None,
            sampler: Sampling::default(),
        }
    }
}
pub struct Engine {
    d: Device,
    tok: Tokenizer,
    backend: String,
    index: usize,
    step: usize,
    last_ref: Option<(String, T)>,
    last_text: Option<(Vec<u32>, T)>,
    pub setup_ms: f64,
    pub last: Value,
}
pub fn devices() -> Value {
    let mut map = json!({});
    #[cfg(feature = "cuda")]
    {
        map["cuda"] = json!(iro_cuda::devices().unwrap_or_default());
    }
    #[cfg(feature = "vulkan")]
    {
        map["vulkan"] = json!(iro_vulkan::devices().unwrap_or_default());
    }
    map
}
fn ms(t: Instant) -> f64 {
    t.elapsed().as_secs_f64() * 1000.
}
fn trim(z: &[f32], r: &Request) -> usize {
    let size = r.tail_window_size.clamp(1, 1500);
    let width = (size * 32) as f32;
    let n = z.len() / 32;
    for i in 0..n {
        let window = &z[i * 32..((i + size).min(n) * 32)];
        let mean = window.iter().sum::<f32>() / width;
        let var = window.iter().map(|v| v * v).sum::<f32>() / width - mean * mean;
        if mean.abs() < r.tail_mean_threshold && var.max(0.).sqrt() < r.tail_std_threshold {
            return i;
        }
    }
    n
}
impl Engine {
    // Validate the whole reference path before changing arithmetic on another
    // device. On Vulkan the FMA input still fails the continuation regression.
    fn fused_fir(&self) -> bool {
        std::env::var("IRO_LUFS_FMA").map_or_else(
            |_| self.backend == "cuda" && self.d.reference_schedule(),
            |s| s == "1",
        )
    }
    #[allow(clippy::too_many_arguments)]
    pub fn open(
        main_dir: &Path,
        codec_dir: &Path,
        name: &str,
        index: usize,
        dtype: &str,
        budget: usize,
        step: usize,
        trace: Option<PathBuf>,
    ) -> Result<Self> {
        let mut engine =
            Self::open_strict(main_dir, codec_dir, name, index, dtype, budget, step, trace)?;
        engine.set_decoder_auto()?;
        Ok(engine)
    }
    /// Start with strict decoder math so a caller can apply its own policy
    /// after automatic backend selection, without initializing TF32 first.
    #[allow(clippy::too_many_arguments)]
    pub fn open_strict(
        main_dir: &Path,
        codec_dir: &Path,
        name: &str,
        index: usize,
        dtype: &str,
        budget: usize,
        step: usize,
        trace: Option<PathBuf>,
    ) -> Result<Self> {
        let t = Instant::now();
        let name = match name {
            "auto" if !cfg!(feature = "vulkan") => "cuda",
            "auto" if !cfg!(feature = "cuda") => "vulkan",
            other => other,
        };
        let (name, gpu) = if name == "auto" {
            match backend("cuda", index) {
                Ok(b) => ("cuda", b),
                Err(e) => {
                    eprintln!("CUDA unavailable ({e}), trying Vulkan");
                    ("vulkan", backend("vulkan", index)?)
                }
            }
        } else {
            (name, backend(name, index)?)
        };
        let gpu_ms = ms(t);
        let tok = Tokenizer::open(main_dir.join("tokenizer/tokenizer.json"))?;
        let tokenizer_ms = ms(t) - gpu_ms;
        ensure!(
            matches!(dtype, "fp16" | "bf16" | "fp32" | "auto"),
            "invalid dtype"
        );
        let d = Device::from_dirs(gpu, main_dir, codec_dir, dtype != "fp32", budget, trace)?;
        if d.profiling() {
            eprintln!("setup gpu_ms={gpu_ms:.4} tokenizer_ms={tokenizer_ms:.4} weights_and_device_ms={:.4}", ms(t)-gpu_ms-tokenizer_ms);
        }
        if dtype == "fp16" {
            d.set_fp16()?
        }
        Ok(Self {
            d,
            tok,
            backend: name.into(),
            index,
            step,
            last_ref: None,
            last_text: None,
            setup_ms: ms(t),
            last: Value::Null,
        })
    }
    /// Tensor storage and accumulators stay FP32 in both modes.
    pub fn set_decoder_tf32(&mut self, enabled: bool) -> Result<()> {
        self.d.configure_decoder(enabled)
    }
    pub fn set_decoder_auto(&mut self) -> Result<()> {
        // Preserve the strict automatic policy when CUDA TF32 is disabled by the driver.
        if self.backend == "cuda" && !self.supports_decoder_tf32() {
            return self.set_decoder_tf32(false);
        }
        self.d.configure_auto_decoder()
    }
    pub fn enable_fp16_decoder(&mut self) -> Result<()> {
        self.d.configure_fp16_decoder()
    }
    /// Install a LoRA adapter; cached weights it changes are dropped.
    pub fn set_lora(&self, set: LoraDeltaSet) -> Result<()> {
        self.d.set_lora(set)
    }
    /// Drop the active adapter and its cached weights.
    pub fn clear_lora(&self) {
        self.d.clear_lora()
    }
    pub fn backend_name(&self) -> &str {
        &self.backend
    }
    pub fn decoder_math(&self) -> &'static str {
        self.d.decoder_math()
    }
    pub fn supports_decoder_tf32(&self) -> bool {
        self.d.supports_decoder_tf32()
    }
    pub fn info(&self) -> Value {
        let mut info = json!({"host":rss(),"usage_budget":self.d.driver_memory(),"status":"ok","backend":self.backend,"device":self.index,"dtype":self.d.dtype(),"codec":"fp32","sample_rate":48000,"setup_ms":self.setup_ms,"memory":self.d.stats(),"last":self.last,"streaming_granularity":"phrase","continuous_text_to_audio":true});
        info["codec_math"] = json!(self.d.decoder_math());
        info["decoder_fp16_ready"] = json!(self.d.decoder_fp16_ready());
        info["decoder_tf32_supported"] = json!(self.supports_decoder_tf32());
        info["decoder_tf32_scope"] = json!(self.d.decoder_scope());
        #[cfg(feature = "cuda")]
        if self.backend == "cuda" {
            if let Ok(m) = iro_cuda::memory(self.index) {
                info["cuda"] = json!({"total":m.total,"free":m.free,"pool_supported":m.pool_supported,"pool_reserved":m.pool_reserved,"pool_reserved_peak":m.pool_reserved_peak,"pool_used":m.pool_used,"pool_used_peak":m.pool_used_peak});
            }
        }
        info
    }
    fn speaker(&mut self, r: &Request) -> Result<(Option<T>, bool)> {
        let paths = match &r.reference_audio {
            Some(Reference::File(p)) => std::slice::from_ref(p),
            Some(Reference::Files(v)) => v.as_slice(),
            None => return Ok((None, false)),
        };
        if paths.is_empty() {
            return Ok((None, false));
        }
        let limit = r
            .max_ref_seconds
            .filter(|&s| s > 0.)
            .unwrap_or(120.)
            .min(120.);
        let cap = (limit * 25.).ceil() as usize;
        let fused = self.fused_fir();
        let mut key = format!(
            "{:?}:{}:{}:{fused}",
            r.ref_normalize_db, r.ref_ensure_max, limit
        );
        for p in paths {
            let m = fs::metadata(p)?;
            key += &format!("{:?}:{}:{:?}", p.canonicalize()?, m.len(), m.modified()?);
        }
        if let Some((k, t)) = &self.last_ref {
            if *k == key {
                return Ok((Some(t.clone()), true));
            }
        }
        let mut parts = vec![];
        let mut frames = 0;
        for path in paths {
            let wav = self.d.measured("reference_preprocess", || {
                audio::prepare_reference_filtered(
                    path,
                    r.ref_normalize_db,
                    r.ref_ensure_max,
                    limit,
                    fused,
                )
            })?;
            let mut z = self
                .d
                .measured("reference_codec", || self.d.encode_audio(&wav))?;
            if z.rows > cap - frames {
                z = self.d.range(&z, 0, cap - frames)?;
            }
            frames += z.rows;
            parts.push(z);
            if frames >= cap {
                break;
            }
        }
        let z = self.d.cat(&parts.iter().collect::<Vec<_>>())?;
        let t = self
            .d
            .measured("speaker", || self.d.latent_encoder(&z, "speaker"))?;
        self.last_ref = Some((key, t.clone()));
        Ok((Some(t), false))
    }
    pub fn synth(&mut self, r: &Request, noise_path: Option<&Path>) -> Result<Vec<f32>> {
        let start = Instant::now();
        self.d.take_profile();
        let stats_before = self.d.stats();
        self.d.age_idle_buffers()?;
        ensure!(
            !r.text.trim().is_empty() && r.text.len() <= 65536,
            "invalid text"
        );
        ensure!(
            r.min_seconds > 0. && r.duration_scale > 0.,
            "invalid duration"
        );
        let original = r.original_text.as_deref().unwrap_or_default();
        ensure!(
            r.continuation_wav.is_some() == !original.trim().is_empty(),
            "continuation requires original_text and original audio"
        );
        let new_text = iro_weights::normalize(&r.text);
        ensure!(!new_text.trim().is_empty(), "empty normalized text");
        let combined = iro_weights::normalize(original) + &new_text;
        let ids = self
            .d
            .measured("tokenizer", || self.tok.encode_raw(combined.trim(), 1024))?;
        let (speaker, hit) = self.speaker(r)?;
        let d = &self.d;
        let text = if let Some((_, state)) = self.last_text.as_ref().filter(|(k, _)| *k == ids) {
            state.clone()
        } else {
            let h = d.measured("text", || d.text(&ids, "text"))?;
            self.last_text = Some((ids.clone(), h.clone()));
            h
        };
        let caption = |kind: &str, s: &Option<String>| -> Result<Option<T>> {
            self.tok
                .caption(kind, s.as_deref().unwrap_or(""))?
                .map(|tok| d.text(&tok, &kind.to_lowercase()))
                .transpose()
        };
        let mut c = Conditions {
            text,
            speaker,
            voice: caption("Voice", &r.voice_caption)?,
            style: caption("Style", &r.style_caption)?,
            prefix: None,
            offset: 0,
            plain: None,
        };
        let max = r
            .max_seconds
            .unwrap_or(60.)
            .min(if r.continuation_wav.is_some() {
                59.
            } else {
                60.
            });
        ensure!(max >= r.min_seconds, "bad duration bounds");
        ensure!((max * 48000.) >= 1., "duration shorter than a sample");
        let samples = d.measured("duration", || {
            Ok(if let Some(seconds) = r.seconds {
                ensure!(seconds > 0. && seconds.is_finite(), "bad seconds");
                ((seconds.clamp(r.min_seconds, max) * 48000.) as usize).max(1)
            } else {
                let pred = if r.continuation_wav.is_some() {
                    let new_ids = self.tok.encode_raw(new_text.trim(), 1024)?;
                    let previous = std::mem::replace(&mut c.text, d.text(&new_ids, "new")?);
                    let estimate = d.duration(&new_ids, &c)?;
                    c.text = previous;
                    estimate
                } else {
                    d.duration(&ids, &c)?
                };
                ensure!(pred.is_finite(), "duration not finite");
                ((pred * r.duration_scale).round_ties_even() as usize)
                    .min((max * 48000.) as usize / 1920)
                    .max((r.min_seconds * 25.).ceil() as usize)
                    * 1920
            }
            .min((max * 48000.) as usize))
        })?;
        let frames = samples.div_ceil(1920);
        if let Some(plain) = r
            .sampler
            .needs_tag_branch()
            .then(|| iro_weights::tag_dropout(combined.trim()))
            .flatten()
        {
            let ids = self.tok.encode_raw(&plain, 1024)?;
            c.plain = Some(d.text(&ids, "plain")?);
        }
        let mut history = None;
        if let Some(path) = &r.continuation_wav {
            let z = d.encode_audio(&audio::prepare_reference_filtered(
                path,
                Some(-16.),
                true,
                120.,
                self.fused_fir(),
            )?)?;
            c.offset = z.rows.min(1500 - frames);
            c.prefix =
                Some(d.latent_encoder(&d.range(&z, z.rows - c.offset, c.offset)?, "prefix")?);
            let n = z.rows.min(25);
            let context = d.range(&z, z.rows - n, n)?;
            // Python casts history to the sampled latent dtype before cat.
            // Only the left context is affected. The codec still runs in FP32.
            history = Some(
                if std::env::var("IRO_HISTORY_DTYPE").as_deref() == Ok("1") {
                    d.round(context)?
                } else {
                    context
                },
            );
        }
        let seed = r.seed.unwrap_or_else(rand::random);
        let initial = if let Some(path) = noise_path {
            let buf = fs::read(path)?;
            ensure!(
                buf.len() == frames * 32 * 4,
                "noise length must be {} bytes",
                frames * 32 * 4
            );
            let noise: Vec<_> = buf
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            ensure!(noise.iter().all(|v| v.is_finite()), "bad noise");
            d.put(&noise, 32)?
        } else {
            d.normal(frames, 32, seed, 0)?
        };
        d.sync()?;
        let prepare_ms = ms(start);
        let t = Instant::now();
        ensure!(
            noise_path.is_none() || r.sampler.speaker_uncond_mode != "noise",
            "external noise is incompatible with speaker noise"
        );
        d.start_sample();
        let z = d
            .flow(&c, &initial, &r.sampler, seed)
            .inspect_err(|_| d.graph_abort())?;
        d.sync()?;
        let sample_ms = ms(t);
        let sample_peak = d.stats().stage_peak;
        let t = Instant::now();
        let mut keep = samples;
        if r.trim_tail {
            let end = trim(&d.read(&z)?, r);
            if end > 0 {
                keep = keep.min(end * 1920)
            }
        }
        let (z, skip) = if let Some(h) = history {
            (d.cat(&[&h, &z])?, h.rows * 1920)
        } else {
            (z, 0)
        };
        let (base, tile) = d.begin_decode(self.step);
        let y = d.measured("decoder", || d.decode(&z, tile))?;
        let decode_extra = d.end_decode(base);
        let mut audio = d.measured("wave_readback", || d.read(&y))?;
        audio.drain(..skip);
        audio.truncate(keep);
        ensure!(audio.len() == keep, "short decode");
        let decode_ms = ms(t);
        if let Some(dir) = &d.trace {
            fs::write(dir.join("audio.f32"), bytemuck::cast_slice(&audio))?;
            fs::write(dir.join("audio.wav"), audio::wav(&audio)?)?;
        }
        let stats = self.d.stats();
        if stats.h2d - stats_before.h2d > 16 * 1024 * 1024 {
            self.d.main.release_pages()?;
            self.d.codec.release_pages()?;
        }
        let total = ms(start);
        self.last = json!({"tile":tile,"decode_extra":decode_extra,"allocations":stats.allocations-stats_before.allocations,"h2d":stats.h2d-stats_before.h2d,"d2h":stats.d2h-stats_before.d2h,"seed":seed,"frames":frames,"samples":keep,"steps":r.sampler.num_steps,"reference_hit":hit,"prepare_ms":prepare_ms,"sample_ms":sample_ms,"decode_ms":decode_ms,"total_ms":total,"rtf":total*48./keep as f64});
        let window = self.d.decoder_window(tile);
        self.last["decoder_window"] = json!(window);
        self.last["codec_math"] = json!(self.d.decoder_math());
        self.last["decoder_tf32_scope"] = json!(self.d.decoder_scope());
        let limit = if window > 0 {
            window
        } else {
            tile.div_ceil(120) * 3
        };
        self.last["compact_tail"] =
            json!(self.d.compact_tail(tile) && frames + skip / 1920 > limit);
        self.last["reference_schedule"] = json!(self.d.reference_schedule());
        if let Some(mut profile) = self.d.take_profile() {
            profile["sample_active_peak"] = json!(sample_peak);
            profile["last_text_bytes"] =
                json!(self.last_text.as_ref().map_or(0, |(_, t)| t.capacity()));
            profile["last_reference_bytes"] =
                json!(self.last_ref.as_ref().map_or(0, |(_, t)| t.capacity()));
            self.last["diagnostic"] = profile;
        }
        Ok(audio)
    }
}
#[test]
fn flat_tail() {
    assert_eq!(trim(&[0.; 640], &Request::default()), 0);
    assert_eq!(trim(&[0.6; 640], &Request::default()), 20);
}
#[cfg(windows)]
fn rss() -> Value {
    // PROCESS_MEMORY_COUNTERS for the current process, no privileged handle.
    #[repr(C)]
    #[derive(Default)]
    struct Counters {
        cb: u32,
        faults: u32,
        peak: usize,
        current: usize,
        rest: [usize; 6],
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> *mut std::ffi::c_void;
        fn K32GetProcessMemoryInfo(
            process: *mut std::ffi::c_void,
            counters: *mut Counters,
            size: u32,
        ) -> i32;
    }
    let mut c = Counters {
        cb: std::mem::size_of::<Counters>() as u32,
        ..Default::default()
    };
    // SAFETY: a live current-process pseudo-handle and correctly sized writable output.
    if unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) } == 0 {
        return Value::Null;
    }
    json!({"rss":c.current,"peak_rss":c.peak})
}
#[cfg(not(windows))]
fn rss() -> Value {
    Value::Null
}
