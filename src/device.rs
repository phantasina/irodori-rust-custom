use anyhow::{ensure, Context, Result};
use iro_gpu::{Backend, Dtype, Id, Op};
use iro_weights::lora::{LoraDelta, LoraDeltaSet, LoraDtype, LoraOverride};
use iro_weights::{DType, Weights};
use serde::Serialize;
use std::{
    cell::RefCell,
    collections::{BTreeMap, HashMap},
    path::{Path, PathBuf},
    rc::Rc,
    time::Instant,
};
#[derive(Default, Debug, Clone, Serialize)]
pub struct Stats {
    pub reserved: usize,
    pub active: usize,
    pub peak: usize,
    pub reserved_peak: usize,
    pub allocations: usize,
    pub h2d: usize,
    pub d2h: usize,
    pub dispatches: usize,
    pub retries: usize,
    pub evictions: usize,
    pub decode_scratch_peak: usize,
    #[serde(skip)]
    pub stage_peak: usize,
}
struct Pool {
    backend: Box<dyn Backend>,
    idle: Vec<(Id, usize, u64)>,
    request: u64,
    stats: Stats,
    budget: usize,
}
impl Pool {
    fn purge(&mut self) -> Result<()> {
        self.backend.sync()?;
        while let Some((id, n, _)) = self.idle.pop() {
            self.backend.free(id)?;
            self.stats.reserved -= n
        }
        Ok(())
    }
    // Destroying a buffer can invalidate an executable graph. Only age out
    // idle allocations at a request boundary, after the preceding readback.
    fn next_request(&mut self, duplicate_weights: usize) -> Result<()> {
        const MIB: usize = 1024 * 1024;
        self.request += 1;
        // Count both layouts against the hard budget, but keep the same
        // idle working set when mixed lengths have loaded both copies.
        if self.stats.reserved <= 2304 * MIB + duplicate_weights || self.request < 3 {
            return Ok(());
        }
        self.idle
            .sort_unstable_by_key(|&(_, n, last)| (std::cmp::Reverse(last), n));
        let mut synced = false;
        while self.stats.reserved > 2100 * MIB + duplicate_weights {
            let Some(&(id, n, last)) = self.idle.last() else {
                break;
            };
            if last >= self.request - 1 {
                break;
            }
            if !synced {
                self.backend.sync()?;
                synced = true;
            }
            self.backend.free(id)?;
            self.idle.pop();
            self.stats.reserved -= n;
            self.stats.evictions += 1;
        }
        Ok(())
    }
    fn take(&mut self, n: usize, persistent: bool) -> Result<(Id, usize)> {
        let reuse = self
            .idle
            .iter()
            .enumerate()
            .filter(|(_, (_, s, _))| *s >= n && *s <= if persistent { n } else { n + n / 3 })
            .min_by_key(|(_, (_, s, _))| *s)
            .map(|(i, _)| i);
        let (id, bytes) = if let Some(i) = reuse {
            let (id, bytes, _) = self.idle.swap_remove(i);
            (id, bytes)
        } else {
            if self.stats.reserved + n > self.budget {
                self.purge()?
            }
            ensure!(
                self.stats.reserved + n <= self.budget,
                "GPU memory budget exceeded ({} + {} > {})",
                self.stats.reserved,
                n,
                self.budget
            );
            let id = match self.backend.alloc(n) {
                Err(_) if !self.idle.is_empty() => {
                    self.stats.retries += 1;
                    self.purge()?;
                    self.backend.alloc(n)?
                }
                res => res?,
            };
            self.stats.allocations += 1;
            self.stats.reserved += n;
            self.stats.reserved_peak = self.stats.reserved_peak.max(self.stats.reserved);
            (id, n)
        };
        self.stats.active += bytes;
        self.stats.peak = self.stats.peak.max(self.stats.active);
        self.stats.stage_peak = self.stats.stage_peak.max(self.stats.active);
        Ok((id, bytes))
    }
}
struct Storage {
    pool: Rc<RefCell<Pool>>,
    id: Id,
    bytes: usize,
}
impl Drop for Storage {
    fn drop(&mut self) {
        let mut p = self.pool.borrow_mut();
        p.stats.active -= self.bytes;
        let request = p.request;
        p.idle.push((self.id, self.bytes, request))
    }
}
#[derive(Clone)]
pub struct T {
    buf: Rc<Storage>,
    pub rows: usize,
    pub d: usize,
}
impl T {
    pub(crate) fn capacity(&self) -> usize {
        self.buf.bytes
    }
    pub fn id(&self) -> Id {
        self.buf.id
    }
    pub fn len(&self) -> usize {
        self.rows * self.d
    }
    pub fn shape(&self, rows: usize, d: usize) -> Self {
        assert_eq!(rows * d, self.len());
        Self {
            buf: self.buf.clone(),
            rows,
            d,
        }
    }
}
pub(crate) struct ScheduleCache {
    pub times: Vec<f32>,
    pub batches: Vec<usize>,
    pub table: T,
    pub packed: T,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum DecoderMath {
    Fp32,
    Tf32,
    Fp16Acc32,
}
/// LoRA state kept next to the weight cache. Deltas are per-module ΔW and
/// overrides are whole-tensor replacements; both are indexed by base name with
/// the PEFT `base_model.model.` prefix already stripped.
struct ActiveLora {
    deltas: HashMap<String, LoraDelta>,
    overrides: HashMap<String, LoraOverride>,
}

impl ActiveLora {
    fn from_set(set: LoraDeltaSet) -> Self {
        Self {
            deltas: set
                .deltas
                .into_iter()
                .map(|d| (d.base_name.clone(), d))
                .collect(),
            overrides: set
                .overrides
                .into_iter()
                .map(|o| (o.base_name.clone(), o))
                .collect(),
        }
    }

    fn find_delta(&self, name: &str) -> Option<&LoraDelta> {
        let base = name.strip_suffix(".weight").unwrap_or(name);
        self.deltas.get(base)
    }

    fn find_override(&self, name: &str) -> Option<&LoraOverride> {
        self.overrides.get(name)
    }

    /// Whether a cache key would be rebuilt differently under this adapter.
    fn affects(&self, key: &str) -> bool {
        let name = key.strip_prefix("tile16:").unwrap_or(key);
        self.find_delta(name).is_some() || self.find_override(name).is_some()
    }
}

/// Add a row-major ΔW onto `base` in place, rejecting non-finite results.
fn apply_delta_f32(base: &mut [f32], delta: &[f32]) -> Result<()> {
    ensure!(base.len() == delta.len(), "LoRA delta length mismatch");
    for (value, d) in base.iter_mut().zip(delta) {
        *value += d;
        ensure!(value.is_finite(), "non-finite LoRA delta");
    }
    Ok(())
}

/// Choose the upload bytes for one main-model weight under an active adapter.
/// An exact override wins over a per-module ΔW; otherwise the base bytes are
/// borrowed unchanged.
fn resolve_overlay<'a>(
    name: &str,
    base_bytes: &'a [u8],
    base_shape: &[usize],
    active: &'a ActiveLora,
) -> Result<std::borrow::Cow<'a, [u8]>> {
    if let Some(over) = active.find_override(name) {
        ensure!(
            over.dtype == LoraDtype::F32,
            "non-F32 LoRA override {name}"
        );
        ensure!(
            over.shape.as_slice() == base_shape,
            "LoRA override shape {name}"
        );
        return Ok(std::borrow::Cow::Borrowed(over.data.as_slice()));
    }
    if let Some(delta) = active.find_delta(name) {
        ensure!(
            delta.data.len() * 4 == base_bytes.len(),
            "LoRA delta size {name}"
        );
        let mut values: Vec<f32> = base_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        apply_delta_f32(&mut values, &delta.data)
            .with_context(|| format!("apply LoRA delta {name}"))?;
        return Ok(std::borrow::Cow::Owned(
            values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        ));
    }
    Ok(std::borrow::Cow::Borrowed(base_bytes))
}

/// Cache keys whose resident weight would be rebuilt under `active`.
fn stale_keys<'a>(keys: impl Iterator<Item = &'a str>, active: &ActiveLora) -> Vec<String> {
    keys.filter(|key| active.affects(key))
        .map(str::to_owned)
        .collect()
}

pub struct Device {
    decoder: DecoderMath,
    decoder_scope: &'static str,
    pub(crate) early_release: bool,
    stages: Option<RefCell<BTreeMap<&'static str, (usize, f64)>>>,
    pool: Rc<RefCell<Pool>>,
    pub main: Weights,
    pub codec: Weights,
    cache: RefCell<HashMap<String, T>>,
    active_lora: RefCell<Option<ActiveLora>>,
    pub(crate) schedule_cache: RefCell<Option<ScheduleCache>>,
    pub bf: bool,
    pub trace: Option<PathBuf>,
    inject: Option<PathBuf>,
    trace_filter: Option<Vec<String>>,
    trace_hashes: bool,
}
impl Device {
    #[cfg(test)]
    pub fn open(
        backend: Box<dyn Backend>,
        path: &Path,
        bf: bool,
        mib: usize,
        trace: Option<PathBuf>,
    ) -> Result<Self> {
        Self::from_dirs(
            backend,
            &path.join("Irodori-TTS-v5-Small"),
            &path.join("Semantic-DACVAE-Japanese-32dim"),
            bf,
            mib,
            trace,
        )
    }
    pub fn from_dirs(
        mut backend: Box<dyn Backend>,
        main_dir: &Path,
        codec_dir: &Path,
        bf: bool,
        mib: usize,
        trace: Option<PathBuf>,
    ) -> Result<Self> {
        backend.set_bf16(bf);
        let main = Weights::open(main_dir.join("model.safetensors"))?;
        let codec = Weights::open(codec_dir.join("weights.pth"))?;
        ensure!(
            main.config["model_dim"] == 1280
                && main.config["num_layers"] == 12
                && main.config["latent_dim"] == 32
                && codec.config["sample_rate"] == 48000,
            "unsupported model"
        );
        let inject = std::env::var_os("IRO_INJECT_DIR").map(PathBuf::from);
        ensure!(
            inject.is_none() || trace.is_some(),
            "injection requires --trace"
        );
        if let Some(dir) = &trace {
            std::fs::create_dir_all(dir)?;
            if let Some(src) = &inject {
                ensure!(
                    src.is_dir() && src.canonicalize()? != dir.canonicalize()?,
                    "injection requires a separate input directory"
                );
            }
        }
        Ok(Self {
            decoder: DecoderMath::Fp32,
            decoder_scope: "off",
            early_release: std::env::var("IRO_EARLY_RELEASE")
                .map_or_else(|_| bf && backend.reference_schedule(), |v| v == "1"),
            stages: (std::env::var("IRO_STAGE_PROFILE").as_deref() == Ok("1"))
                .then(Default::default),
            main,
            codec,
            cache: Default::default(),
            active_lora: RefCell::new(None),
            schedule_cache: Default::default(),
            pool: Rc::new(RefCell::new(Pool {
                backend,
                idle: vec![],
                request: 0,
                stats: Stats::default(),
                budget: mib * 1048576,
            })),
            bf,
            trace,
            inject,
            trace_hashes: std::env::var("IRO_TRACE_HASHES").as_deref() == Ok("1"),
            trace_filter: std::env::var("IRO_TRACE_FILTER")
                .ok()
                .map(|s| s.split(',').map(|s| s.trim().to_owned()).collect()),
        })
    }
    pub fn stats(&self) -> Stats {
        self.pool.borrow().stats.clone()
    }
    pub fn age_idle_buffers(&self) -> Result<()> {
        if std::env::var("IRO_POOL_TRIM").map_or_else(|_| self.reference_schedule(), |s| s == "1") {
            let cache = self.cache.borrow();
            let duplicates = cache
                .iter()
                .filter_map(|(key, t)| {
                    let name = key.strip_prefix("tile16:")?;
                    cache.contains_key(name).then(|| t.capacity())
                })
                .sum();
            self.pool.borrow_mut().next_request(duplicates)?;
        }
        Ok(())
    }
    pub(crate) fn profiling(&self) -> bool {
        self.stages.is_some()
    }
    /// Diagnostic, inclusive synchronized wall time. Nested spans overlap.
    #[inline]
    pub(crate) fn measured<R>(
        &self,
        name: &'static str,
        run: impl FnOnce() -> Result<R>,
    ) -> Result<R> {
        let Some(stages) = &self.stages else {
            return run();
        };
        self.sync()?;
        let start = Instant::now();
        let value = run()?;
        self.sync()?;
        let elapsed = start.elapsed().as_secs_f64() * 1e3;
        let mut stages = stages.borrow_mut();
        let entry = stages.entry(name).or_default();
        entry.0 += 1;
        entry.1 += elapsed;
        Ok(value)
    }
    pub(crate) fn take_profile(&self) -> Option<serde_json::Value> {
        let stages = self.stages.as_ref()?;
        let cache: usize = self.cache.borrow().values().map(T::capacity).sum();
        let schedule = self
            .schedule_cache
            .borrow()
            .as_ref()
            .map_or(0, |s| s.table.capacity() + s.packed.capacity());
        Some(serde_json::json!({
            "calls_inclusive_ms": stages.take(), "parameter_cache_bytes": cache,
            "schedule_cache_bytes": schedule
        }))
    }
    pub(crate) fn start_sample(&self) {
        let mut p = self.pool.borrow_mut();
        p.stats.stage_peak = p.stats.active;
    }
    pub fn prefer_modulate(&self) -> bool {
        self.pool.borrow().backend.prefer_modulate()
    }
    pub fn reference_schedule(&self) -> bool {
        self.dtype() == "bf16" && self.pool.borrow().backend.reference_schedule()
    }
    pub fn configure_decoder(&mut self, tf32: bool) -> Result<()> {
        self.decoder_scope = if tf32 {
            let mut pool = self.pool.borrow_mut();
            // The FP32 main-model contract has tighter waveform limits.
            pool.backend
                .set_decoder_tf32_scope(if self.bf { "all" } else { "late" })?;
            pool.backend.set_decoder_tf32(true)?;
            let supported = pool.backend.decoder_tf32();
            let scope = pool.backend.decoder_tf32_scope();
            pool.backend.set_decoder_tf32(false)?;
            ensure!(supported, "TF32 decoder unavailable");
            scope
        } else {
            "off"
        };
        self.decoder = if tf32 {
            DecoderMath::Tf32
        } else {
            DecoderMath::Fp32
        };
        Ok(())
    }
    pub fn decoder_fp16_ready(&self) -> bool {
        self.pool.borrow().backend.decoder_fp16_ready()
    }
    pub fn configure_auto_decoder(&mut self) -> Result<()> {
        if self.dtype() == "bf16" && self.prepare_fp16_decoder(true)? {
            return Ok(());
        }
        self.configure_decoder(self.supports_decoder_tf32())
    }
    pub fn configure_fp16_decoder(&mut self) -> Result<()> {
        ensure!(
            self.dtype() == "bf16",
            "FP16 decoder requires BF16 main model"
        );
        self.prepare_fp16_decoder(false).map(|_| ())
    }
    fn prepare_fp16_decoder(&mut self, automatic: bool) -> Result<bool> {
        let mut pool = self.pool.borrow_mut();
        if let Err(err) = pool.backend.set_decoder_fp16(true) {
            if !automatic {
                return Err(err);
            }
            eprintln!("automatic FP16 decoder unavailable: {err:#}");
            return Ok(false);
        }
        // A failure restoring the backend must never be treated as unsupported hardware.
        pool.backend.set_decoder_fp16(false)?;
        self.decoder_scope = "off";
        self.decoder = DecoderMath::Fp16Acc32;
        Ok(true)
    }
    pub(crate) fn fixed_fp16_window(&self) -> bool {
        self.decoder == DecoderMath::Fp16Acc32 && self.pool.borrow().backend.fixed_fp16_window()
    }
    pub fn decoder_scope(&self) -> &'static str {
        self.decoder_scope
    }
    pub fn supports_decoder_tf32(&self) -> bool {
        self.pool.borrow().backend.supports_decoder_tf32()
    }
    pub fn decoder_math(&self) -> &'static str {
        match self.decoder {
            DecoderMath::Fp32 => "fp32",
            DecoderMath::Tf32 => "tf32",
            DecoderMath::Fp16Acc32 => "fp16_acc32",
        }
    }
    pub(crate) fn with_decoder_math<R>(&self, decode: impl FnOnce() -> Result<R>) -> Result<R> {
        if self.decoder == DecoderMath::Fp32 {
            return decode();
        }
        let enable = |enabled| {
            let mut p = self.pool.borrow_mut();
            match self.decoder {
                DecoderMath::Fp16Acc32 => p.backend.set_decoder_fp16(enabled),
                DecoderMath::Tf32 => p.backend.set_decoder_tf32(enabled),
                DecoderMath::Fp32 => Ok(()),
            }
        };
        // Restore before propagating an error to the next HTTP request.
        enable(true)?;
        let result = decode();
        enable(false)?;
        result
    }
    pub fn compact_tail(&self, step: usize) -> bool {
        step >= 1024
            && match std::env::var("IRO_COMPACT_TAIL") {
                Ok(value) => value == "1",
                Err(_) => {
                    self.decoder == DecoderMath::Tf32
                        || self.pool.borrow().backend.prefer_compact_tail()
                }
            }
    }
    pub fn fused_residual(&self) -> bool {
        match std::env::var("IRO_RESIDUAL7") {
            Ok(value) => value == "1",
            Err(_) => self.pool.borrow().backend.prefer_residual7(),
        }
    }
    /// Use mmap offsets directly as DMA sources. Only the output of the
    /// embedding lookup is resident. All rounding remains on the device.
    pub fn embedding(&self, key: &str, ids: &[u32]) -> Result<T> {
        let src = self.main.get(key)?;
        ensure!(
            src.dtype == DType::F32
                && src.shape.len() == 2
                && src.shape[1] == 768
                && !ids.is_empty()
                && ids.iter().all(|&id| (id as usize) < src.shape[0]),
            "invalid token or embedding"
        );
        if std::env::var_os("IRO_FULL_VOCAB").is_some() {
            return self.op(
                ids.len(),
                768,
                Op::Gather {
                    rows: ids.len(),
                    d: 768,
                },
                &self.w(key)?,
                Some(&self.put(ids, 1)?),
                None,
            );
        }
        let out = self.empty(ids.len(), 768)?;
        const STRIDE: usize = 768 * 4;
        {
            let mut pool = self.pool.borrow_mut();
            for (i, &id) in ids.iter().enumerate() {
                let off = id as usize * STRIDE;
                pool.backend
                    .upload_at(out.id(), i * STRIDE, &src.data[off..off + STRIDE])?;
                pool.stats.h2d += STRIDE;
            }
        }
        self.round(out)
    }
    pub fn begin_decode(&self, requested: usize) -> (usize, usize) {
        let mut p = self.pool.borrow_mut();
        let start = p.stats.active;
        p.stats.stage_peak = start;
        let spare = p.budget.saturating_sub(start);
        // Preserve explicit whole-tensor mode. Reserve headroom for loading
        // codec weights. Bucket sizes stabilize the pool across requests.
        let max_step = match spare / 1048576 {
            0..=512 => 1024,
            513..=1024 => 2048,
            _ => usize::MAX,
        };
        // Last mono K=7 projection expands each tile position into
        // 16 * 96 * 7 f32s. Include the two 16-position halos.
        let range = p.backend.max_buffer_bytes();
        let mut width = requested.min(max_step);
        while width > 1 && (width + 32) > range / (16 * 96 * 7 * 4) {
            width /= 2;
        }
        (start, width)
    }
    pub fn end_decode(&self, start: usize) -> usize {
        let mut p = self.pool.borrow_mut();
        let delta = p.stats.stage_peak.saturating_sub(start);
        p.stats.decode_scratch_peak = p.stats.decode_scratch_peak.max(delta);
        delta
    }
    pub fn sync(&self) -> Result<()> {
        self.pool.borrow_mut().backend.sync()
    }
    fn alloc(&self, rows: usize, d: usize, size: usize, persist: bool) -> Result<T> {
        ensure!(
            rows > 0 && d > 0 && rows * d <= i32::MAX as usize,
            "bad tensor {rows}x{d}"
        );
        let (id, bytes) = self.pool.borrow_mut().take(rows * d * size, persist)?;
        Ok(T {
            buf: Rc::new(Storage {
                pool: self.pool.clone(),
                id,
                bytes,
            }),
            rows,
            d,
        })
    }
    pub fn empty(&self, rows: usize, d: usize) -> Result<T> {
        self.alloc(rows, d, 4, false)
    }
    fn upload(&self, t: &T, data: &[u8]) -> Result<()> {
        ensure!(t.len() * 4 == data.len(), "upload shape mismatch");
        let mut p = self.pool.borrow_mut();
        p.stats.h2d += data.len();
        p.backend.upload(t.id(), data)
    }
    pub fn put<A: bytemuck::Pod>(&self, data: &[A], d: usize) -> Result<T> {
        let t = self.empty(data.len() / d, d)?;
        self.upload(&t, bytemuck::cast_slice(data))?;
        Ok(t)
    }
    pub fn read(&self, t: &T) -> Result<Vec<f32>> {
        let mut data = vec![0.; t.len()];
        let mut p = self.pool.borrow_mut();
        p.stats.d2h += t.len() * 4;
        p.backend
            .download(t.id(), bytemuck::cast_slice_mut(&mut data))?;
        ensure!(data.iter().all(|x: &f32| x.is_finite()), "nonfinite tensor");
        Ok(data)
    }
    pub fn dump(&self, name: &str, t: &T) -> Result<()> {
        if let Some(dir) = &self.trace {
            let file = format!("{name}.f32");
            if self
                .trace_filter
                .as_ref()
                .is_none_or(|v| v.iter().any(|key| key == name))
            {
                let data = self.read(t)?;
                let bytes = bytemuck::cast_slice(&data);
                // The next decoder tile will overwrite the same .f32 file.
                // Record every occurrence in execution order before injection.
                if self.trace_hashes {
                    use sha2::{Digest, Sha256};
                    eprintln!(
                        "trace_sha256 {name} {} {} {:x}",
                        t.rows,
                        t.d,
                        Sha256::digest(bytes)
                    );
                }
                std::fs::write(dir.join(&file), bytes)?;
            }
            // Preserve the computed value on disk before replacing the live activation.
            if let Some(src) = &self.inject {
                let path = src.join(file);
                if path.try_exists()? {
                    ensure!(
                        name != "ids"
                            && !name.ends_with("_ids")
                            && name != "duration"
                            && (!name.starts_with("block_") || name.starts_with("block_all_")),
                        "{name} is a snapshot, not a live activation"
                    );
                    let data = std::fs::read(path)?;
                    validate_injection(&data, t.len()).with_context(|| format!("inject {name}"))?;
                    self.upload(t, &data)?;
                    eprintln!("injected {name} {}x{}", t.rows, t.d);
                }
            }
        }
        Ok(())
    }
    pub(crate) fn dispatch(
        &self,
        op: Op,
        out: &T,
        a: &T,
        b: Option<&T>,
        c: Option<&T>,
    ) -> Result<()> {
        let mut p = self.pool.borrow_mut();
        p.stats.dispatches += 1;
        p.backend
            .run(op, out.id(), a.id(), b.map_or(0, T::id), c.map_or(0, T::id))
            .with_context(|| format!("{op:?}"))
    }
    pub fn op(
        &self,
        rows: usize,
        d: usize,
        op: Op,
        a: &T,
        b: Option<&T>,
        c: Option<&T>,
    ) -> Result<T> {
        let y = self.empty(rows, d)?;
        self.dispatch(op, &y, a, b, c)?;
        Ok(y)
    }
    pub fn copy(&self, y: &T, x: &T, src: usize, dst: usize, len: usize) -> Result<()> {
        ensure!(src + len <= x.len() && dst + len <= y.len(), "copy bounds");
        self.dispatch(Op::Copy { src, dst, len }, y, x, None, None)
    }
    pub fn range(&self, x: &T, start: usize, rows: usize) -> Result<T> {
        let y = self.empty(rows, x.d)?;
        self.copy(&y, x, start * x.d, 0, y.len())?;
        Ok(y)
    }
    pub fn cat(&self, xs: &[&T]) -> Result<T> {
        let d = xs[0].d;
        let y = self.empty(xs.iter().map(|x| x.rows).sum(), d)?;
        let mut off = 0;
        for x in xs {
            ensure!(x.d == d, "cat shape");
            self.copy(&y, x, 0, off, x.len())?;
            off += x.len()
        }
        Ok(y)
    }
    pub fn slice(&self, x: &T, start: usize, d: usize) -> Result<T> {
        ensure!(start + d <= x.d, "slice bounds");
        self.op(
            x.rows,
            d,
            Op::Slice {
                rows: x.rows,
                stride: x.d,
                start,
                d,
            },
            x,
            None,
            None,
        )
    }
    pub fn cached(&self, key: &str, f: impl FnOnce() -> Result<T>) -> Result<T> {
        if let Some(t) = self.cache.borrow().get(key) {
            return Ok(t.clone());
        }
        let t = f()?;
        self.cache.borrow_mut().insert(key.into(), t.clone());
        Ok(t)
    }
    pub fn raw(&self, codec: bool, name: &str, pack: bool, persist: bool) -> Result<T> {
        let t = if codec { &self.codec } else { &self.main }.get(name)?;
        ensure!(t.dtype == DType::F32, "not F32 {name}");
        // Codec weights are never adapted; only the main model gets the overlay.
        let active = self.active_lora.borrow();
        let data: std::borrow::Cow<'_, [u8]> = if codec {
            std::borrow::Cow::Borrowed(t.data)
        } else if let Some(lora) = active.as_ref() {
            resolve_overlay(name, t.data, t.shape, lora)?
        } else {
            std::borrow::Cow::Borrowed(t.data)
        };
        let rows = if t.shape.len() > 1 { t.shape[0] } else { 1 };
        let d = t.data.len() / 4 / rows;
        let src = self.alloc(rows, d, 4, persist && !pack)?;
        self.measured("weight_upload", || self.upload(&src, data.as_ref()))?;
        if !pack {
            return Ok(src);
        }
        let y = self.alloc(rows, d, 2, true)?;
        self.measured("weight_pack", || {
            self.dispatch(Op::Pack { len: rows * d }, &y, &src, None, None)
        })?;
        Ok(y)
    }
    pub fn w(&self, name: &str) -> Result<T> {
        self.cached(name, || self.round(self.raw(false, name, false, true)?))
    }
    /// Install an adapter and drop every cached weight it would change.
    pub fn set_lora(&self, set: LoraDeltaSet) -> Result<()> {
        let active = ActiveLora::from_set(set);
        // Collect while the shared borrow is live, then drop it before mutating.
        let stale = {
            let cache = self.cache.borrow();
            stale_keys(cache.keys().map(String::as_str), &active)
        };
        {
            let mut cache = self.cache.borrow_mut();
            for key in stale {
                cache.remove(&key);
            }
        }
        *self.active_lora.borrow_mut() = Some(active);
        Ok(())
    }
    /// Restore base weights, dropping every cached weight the adapter changed.
    pub fn clear_lora(&self) {
        if let Some(active) = self.active_lora.borrow().as_ref() {
            let stale = {
                let cache = self.cache.borrow();
                stale_keys(cache.keys().map(String::as_str), active)
            };
            let mut cache = self.cache.borrow_mut();
            for key in stale {
                cache.remove(&key);
            }
        }
        *self.active_lora.borrow_mut() = None;
    }
    /// Raw I8 bracket codes, honouring a LoRA override when one is active.
    pub fn bracket_codes(&self) -> Result<Vec<u8>> {
        let active = self.active_lora.borrow();
        if let Some(over) = active
            .as_ref()
            .and_then(|lora| lora.find_override("duration_predictor.bracket_codes"))
        {
            ensure!(
                over.dtype == LoraDtype::I8,
                "bracket_codes override must be I8"
            );
            return Ok(over.data.clone());
        }
        Ok(self
            .main
            .get("duration_predictor.bracket_codes")?
            .data
            .to_vec())
    }
    pub(crate) fn direct_branch(&self, rows: usize) -> bool {
        let pool = self.pool.borrow();
        self.trace.is_none()
            && ((pool.backend.prefer_joint_attention()
                && rows <= pool.backend.joint_attention_limit())
                || pool.backend.prefer_packed_attention())
    }
    pub(crate) fn joint_branch(
        &self,
        out: &T,
        qkv: [&T; 3],
        ctx: &[&(T, T)],
        rows: usize,
        row_offset: usize,
        start: usize,
    ) -> Result<bool> {
        ensure!(
            out.d == 1280
                && row_offset <= out.rows
                && rows <= out.rows - row_offset
                && qkv.iter().all(|t| (t.rows, t.d) == (out.rows, out.d))
                && ctx
                    .iter()
                    .all(|(k, v)| k.rows == v.rows && k.d == 1280 && v.d == 1280),
            "invalid CFG attention branch"
        );
        let [q, k, v] = qkv.map(T::id);
        let pairs: Vec<_> = ctx.iter().map(|(k, v)| (k.id(), v.id(), k.rows)).collect();
        self.pool.borrow_mut().backend.joint_attention(
            out.id(),
            q,
            k,
            v,
            &pairs,
            rows,
            row_offset,
            start,
        )
    }
    pub(crate) fn prefer_masked_attention(&self) -> bool {
        self.pool.borrow().backend.prefer_masked_attention()
    }
    pub(crate) fn prefer_encoder_attention(&self) -> bool {
        self.bf && self.pool.borrow().backend.prefer_encoder_attention()
    }
    pub(crate) fn prefer_encoder_linear(&self) -> bool {
        self.pool.borrow().backend.prefer_encoder_linear()
    }
    pub(crate) fn encoder_linear(&self, x: &T, w: &T, b: &T) -> Result<Option<T>> {
        ensure!(x.d == w.d && b.len() == w.rows, "encoder linear shape");
        let y = self.empty(x.rows, w.rows)?;
        let used = self.pool.borrow_mut().backend.encoder_linear(
            y.id(),
            x.id(),
            w.id(),
            b.id(),
            [x.rows, w.rows, x.d],
        )?;
        Ok(used.then_some(y))
    }
    pub(crate) fn masked_attention(
        &self,
        q: &T,
        k: &T,
        v: &T,
        gaps: &[(usize, usize)],
    ) -> Result<Option<T>> {
        ensure!(
            q.d == k.d && k.d == v.d && k.rows == v.rows && q.d.is_multiple_of(64),
            "masked attention shapes"
        );
        let y = self.empty(q.rows, q.d)?;
        let used = self.pool.borrow_mut().backend.masked_attention(
            y.id(),
            q.id(),
            k.id(),
            v.id(),
            q.rows,
            q.d / 64,
            k.rows,
            gaps,
        )?;
        Ok(used.then_some(y))
    }
    pub(crate) fn prefer_packed_mlp(&self, rows: usize) -> bool {
        let p = self.pool.borrow();
        p.backend.prefer_packed_mlp()
            && rows >= p.backend.packed_mlp_min_rows()
            && rows <= p.backend.packed_mlp_max_rows()
            && (rows >= 1024 || p.backend.prefer_short_mlp())
    }
    pub(crate) fn packed_attention(
        &self,
        x: &T,
        p: &str,
        parts: &[Vec<&(T, T)>],
        start: usize,
    ) -> Result<Option<T>> {
        if !self.bf || self.trace.is_some() || !self.pool.borrow().backend.prefer_packed_attention()
        {
            return Ok(None);
        }
        ensure!(
            x.d == 1280 && !parts.is_empty() && x.rows.is_multiple_of(parts.len()),
            "invalid packed CFG shape"
        );
        let load = |suffix: &str| -> Result<T> {
            let key = format!("{p}.{suffix}.weight");
            ensure!(
                self.main.get(&format!("{p}.{suffix}.bias")).is_err(),
                "unexpected attention bias"
            );
            let t = self.cached(&key, || self.raw(false, &key, true, true))?;
            ensure!((t.rows, t.d) == (1280, 1280), "projection shape {key}");
            Ok(t)
        };
        let weights = [
            load("wq")?,
            load("wk")?,
            load("wv")?,
            load("gate")?,
            self.w(&format!("{p}.q_norm.weight"))?,
            self.w(&format!("{p}.k_norm.weight"))?,
        ];
        ensure!(
            weights[4..].iter().all(|w| (w.rows, w.d) == (20, 64)),
            "packed head norm shape"
        );
        let mut branches = Vec::with_capacity(parts.len());
        for ctx in parts {
            ensure!(
                ctx.iter()
                    .all(|(k, v)| k.rows == v.rows && k.d == 1280 && v.d == 1280),
                "packed context shape"
            );
            branches.push(ctx.iter().map(|(k, v)| (k.id(), v.id(), k.rows)).collect());
        }
        let y = self.empty(x.rows, 1280)?;
        let used = self.pool.borrow_mut().backend.packed_attention(
            y.id(),
            x.id(),
            weights.each_ref().map(T::id),
            &branches,
            x.rows,
            start,
        )?;
        Ok(used.then_some(y))
    }
    pub(crate) fn packed_adaln(&self, x: &T, table: &T, index: usize) -> Result<Option<T>> {
        if !self.pool.borrow().backend.prefer_packed_adaln() {
            return Ok(None);
        }
        ensure!(
            x.d == 1280 && index + 2 <= table.len() / 1280,
            "invalid modulation table"
        );
        let y = self.empty(x.rows, x.d)?;
        let used = self.pool.borrow_mut().backend.packed_adaln(
            y.id(),
            x.id(),
            table.id(),
            x.rows,
            index,
        )?;
        Ok(used.then_some(y))
    }
    fn use_tiled_weight(&self, m: usize, n: usize) -> bool {
        let p = self.pool.borrow();
        // Mixed lengths can retain both layouts. Keep constrained pools on one.
        self.bf && p.budget >= 4096 * 1048576 && p.backend.prefer_tiled_weight(m, n)
    }
    fn tiled_weight(&self, name: &str, n: usize) -> Result<T> {
        self.cached(&format!("tile16:{name}"), || {
            let t = self.main.get(name)?;
            ensure!(
                t.dtype == DType::F32 && t.shape == [n, 1280],
                "invalid tiled weight {name}"
            );
            let src = self.raw(false, name, false, false)?;
            let y = self.alloc(n, 1280, 2, true)?;
            self.measured("weight_pack", || {
                let mut p = self.pool.borrow_mut();
                p.stats.dispatches += 1;
                p.backend.pack_tiled_weight(y.id(), src.id(), n)
            })?;
            Ok(y)
        })
    }
    pub(crate) fn packed_mlp(&self, x: &T, block: &str) -> Result<Option<T>> {
        let tiled = self.use_tiled_weight(x.rows, 3680);
        let load = |suffix: &str, rows: usize, cols: usize| -> Result<T> {
            let name = format!("{block}.mlp.{suffix}");
            ensure!(
                self.main.get(&format!("{name}.bias")).is_err(),
                "unexpected MLP bias"
            );
            let key = format!("{name}.weight");
            if tiled && rows == 3680 {
                return self.tiled_weight(&key, rows);
            }
            let t = self.cached(&key, || self.raw(false, &key, true, true))?;
            ensure!((t.rows, t.d) == (rows, cols), "MLP shape {key}");
            Ok(t)
        };
        let params = [
            load("w1", 3680, 1280)?,
            load("w3", 3680, 1280)?,
            load("w2", 1280, 3680)?,
        ];
        let y = self.empty(x.rows, 1280)?;
        let weights = params.each_ref().map(T::id);
        let mut p = self.pool.borrow_mut();
        let used = if tiled {
            p.backend.tiled_mlp(y.id(), x.id(), weights, x.rows)?
        } else {
            p.backend.packed_mlp(y.id(), x.id(), weights, x.rows)?
        };
        Ok(used.then_some(y))
    }
    pub(crate) fn group_modulations(&self) -> bool {
        self.pool.borrow().backend.group_modulations()
    }
    pub fn linear(&self, x: &T, name: &str) -> Result<T> {
        self.linear_rows(x, name, false)
    }
    pub(crate) fn linear_rows(&self, x: &T, name: &str, gemv: bool) -> Result<T> {
        let key = format!("{name}.weight");
        let bias = format!("{name}.bias");
        let packed = self.bf
            && self
                .main
                .get(&key)?
                .shape
                .get(1)
                .is_some_and(|n| n.is_multiple_of(2));
        if packed
            && !gemv
            && x.d == 1280
            && self.use_tiled_weight(x.rows, 1280)
            && self.main.get(&key)?.shape == [1280, 1280]
            && self.main.get(&bias).is_err()
        {
            let w = self.tiled_weight(&key, 1280)?;
            let y = self.empty(x.rows, 1280)?;
            let mut p = self.pool.borrow_mut();
            if p.backend.tiled_projection(y.id(), x.id(), w.id(), x.rows)? {
                p.stats.dispatches += 1;
                return Ok(y);
            }
        }
        let w = self.cached(&key, || self.raw(false, &key, packed, true))?;
        let b = self
            .main
            .get(&bias)
            .ok()
            .map(|_| self.w(&bias))
            .transpose()?;
        if gemv {
            ensure!(
                packed && x.d == w.d && b.as_ref().is_none_or(|v| v.len() == w.rows),
                "invalid modulation GEMV"
            );
            let y = self.empty(x.rows, w.rows)?;
            let mut pool = self.pool.borrow_mut();
            pool.stats.dispatches += 1;
            pool.backend.modulation_gemv(
                Op::Linear {
                    m: x.rows,
                    n: w.rows,
                    k: x.d,
                    dtype: Dtype::Bf16,
                },
                [y.id(), x.id(), w.id(), b.as_ref().map_or(0, T::id)],
            )?;
            return Ok(y);
        }
        let dtype = if packed {
            self.pool.borrow().backend.linear_dtype()
        } else {
            Dtype::F32
        };
        let y = self
            .gemm(x, &w, b.as_ref(), dtype)
            .with_context(|| name.to_string())?;
        if packed && self.pool.borrow().backend.linear_round_fused() {
            Ok(y)
        } else {
            self.round(y)
        }
    }
    pub fn gemm(&self, x: &T, w: &T, b: Option<&T>, dtype: Dtype) -> Result<T> {
        ensure!(
            x.d == w.d && b.is_none_or(|v| v.len() == w.rows),
            "GEMM shape {} {} {}",
            x.d,
            w.d,
            w.rows
        );
        self.op(
            x.rows,
            w.rows,
            Op::Linear {
                m: x.rows,
                n: w.rows,
                k: x.d,
                dtype,
            },
            x,
            Some(w),
            b,
        )
    }
    pub fn map(&self, a: &T, kind: u32, b: Option<&T>, c: Option<&T>, scale: f32) -> Result<T> {
        let d = b.map_or(a.len(), T::len);
        ensure!(
            a.len().is_multiple_of(d) && c.is_none_or(|v| v.len() == d),
            "map shape"
        );
        self.op(
            a.rows,
            a.d,
            Op::Map {
                len: a.len(),
                d,
                kind,
                scale,
            },
            a,
            b,
            c,
        )
    }
    pub fn unary(&self, x: &T, kind: u32) -> Result<T> {
        self.map(x, kind, None, None, 1.)
    }
    pub fn round(&self, x: T) -> Result<T> {
        if self.bf {
            self.unary(&x, 11)
        } else {
            Ok(x)
        }
    }
    pub fn add(&self, x: &T, y: &T) -> Result<T> {
        self.round(self.map(x, 0, Some(y), None, 1.)?)
    }
    pub fn norm(&self, x: &T, name: &str, layer: bool) -> Result<T> {
        let w = self.w(&format!("{name}.weight"))?;
        ensure!(x.d == w.len(), "norm shape {name}");
        self.round(self.op(
            x.rows,
            x.d,
            Op::Norm {
                rows: x.rows * w.rows,
                d: w.d,
                groups: w.rows,
                layer,
            },
            x,
            Some(&w),
            None,
        )?)
    }
    pub fn mean(&self, x: &T) -> Result<T> {
        self.round(self.op(
            1,
            x.d,
            Op::Mean {
                rows: x.rows,
                d: x.d,
            },
            x,
            None,
            None,
        )?)
    }
}
fn validate_injection(data: &[u8], elements: usize) -> Result<()> {
    ensure!(data.len() == elements * 4, "injection shape mismatch");
    ensure!(
        data.as_chunks::<4>()
            .0
            .iter()
            .all(|&b| f32::from_le_bytes(b).is_finite()),
        "nonfinite injection"
    );
    Ok(())
}
#[test]
fn injection_checks() {
    assert!(validate_injection(&1.0f32.to_le_bytes(), 1).is_ok());
    assert!(validate_injection(&[0; 5], 1).is_err());
    assert!(validate_injection(&f32::INFINITY.to_le_bytes(), 1).is_err());
    assert!(validate_injection(&f32::NAN.to_le_bytes(), 1).is_err());
}
impl Device {
    pub(crate) fn warm_capture(&self) -> bool {
        self.cache.borrow().contains_key("out_proj.weight")
            && self.pool.borrow().backend.prefer_first_step_capture()
    }
    pub fn graph_begin(&self) {
        self.pool.borrow_mut().backend.graph_begin()
    }
    pub fn graph_abort(&self) {
        self.pool.borrow_mut().backend.graph_abort()
    }
    pub fn graph_end(&self) -> Result<()> {
        self.pool.borrow_mut().backend.graph_end()
    }
    pub fn replay(&self) -> Result<bool> {
        self.pool.borrow_mut().backend.graph_replay()
    }
}
impl Device {
    pub fn driver_memory(&self) -> Option<(usize, usize)> {
        self.pool.borrow().backend.driver_memory()
    }
}
impl Device {
    pub fn conv7_mono(&self, x: &T, w: &T, b: &T) -> Result<Option<T>> {
        ensure!(
            x.d == 96 && w.rows == 1 && w.d == 672 && b.len() == 1,
            "mono shape"
        );
        let out = self.empty(x.rows, 1)?;
        let used =
            self.pool
                .borrow_mut()
                .backend
                .conv7_mono(out.id(), x.id(), w.id(), b.id(), x.rows)?;
        Ok(used.then_some(out))
    }
    pub fn residual7(&self, x: &T, weights: &[T; 6], dilation: usize) -> Result<Option<T>> {
        let [a, w, b, a2, w2, b2] = weights;
        ensure!(
            [a, b, a2, b2].iter().all(|v| v.len() == x.d)
                && (w.rows, w.d) == (x.d, 7 * x.d)
                && (w2.rows, w2.d) == (x.d, x.d),
            "invalid residual weight shape"
        );
        let out = self.empty(x.rows, x.d)?;
        let temp = if self
            .pool
            .borrow()
            .backend
            .reuse_residual7_output(x.rows, x.d)
        {
            out.clone()
        } else {
            self.empty(x.rows, x.d)?
        };
        let used = self.pool.borrow_mut().backend.residual7(
            out.id(),
            temp.id(),
            x.id(),
            weights.each_ref().map(T::id),
            x.rows,
            x.d,
            dilation,
        )?;
        Ok(used.then_some(out))
    }
    pub fn conv7(&self, x: &T, w: &T, b: &T, dilation: usize) -> Result<Option<T>> {
        let out = self.empty(x.rows, x.d)?;
        let success = self.pool.borrow_mut().backend.conv7(
            out.id(),
            x.id(),
            w.id(),
            b.id(),
            x.rows,
            x.d,
            dilation,
        )?;
        Ok(success.then_some(out))
    }
}
impl Device {
    pub fn normal(&self, rows: usize, d: usize, seed: u64, offset: u32) -> Result<T> {
        let y = self.empty(rows, d)?;
        self.pool
            .borrow_mut()
            .backend
            .normal(y.id(), y.len(), seed, offset)?;
        Ok(y)
    }
    pub fn timestep(&self, times: &[f32]) -> Result<T> {
        let t = self.round(self.put(times, 1)?)?;
        let y = self.empty(times.len(), 512)?;
        self.pool
            .borrow_mut()
            .backend
            .timestep(y.id(), t.id(), times.len())?;
        self.round(y)
    }
}
impl Device {
    pub fn set_fp16(&self) -> Result<()> {
        self.pool.borrow_mut().backend.set_fp16()
    }
    pub fn dtype(&self) -> &'static str {
        if self.bf {
            self.pool.borrow().backend.mixed_dtype()
        } else {
            "fp32"
        }
    }
}

#[cfg(test)]
mod lora_tests {
    use super::*;

    fn delta(base: &str, data: Vec<f32>, shape: Vec<usize>) -> LoraDelta {
        LoraDelta {
            base_name: base.into(),
            data,
            shape,
        }
    }

    fn over(base: &str, dtype: LoraDtype, data: Vec<u8>, shape: Vec<usize>) -> LoraOverride {
        LoraOverride {
            base_name: base.into(),
            dtype,
            shape,
            data,
        }
    }

    fn sample() -> ActiveLora {
        ActiveLora::from_set(LoraDeltaSet {
            deltas: vec![
                delta(
                    "blocks.0.attention.gate",
                    vec![1.0, 0.0, 0.0, 1.0],
                    vec![2, 2],
                ),
                delta(
                    "blocks.0.mlp.w1",
                    vec![0.5, 0.5, 0.5, 0.5],
                    vec![2, 2],
                ),
            ],
            overrides: vec![
                over(
                    "duration_predictor.null_speaker",
                    LoraDtype::F32,
                    vec![0u8; 8],
                    vec![2],
                ),
                over(
                    "duration_predictor.token_input_proj.weight",
                    LoraDtype::F32,
                    vec![0u8; 16],
                    vec![2, 2],
                ),
                over(
                    "duration_predictor.bracket_codes",
                    LoraDtype::I8,
                    vec![1u8, 2, 3],
                    vec![3],
                ),
            ],
            ignored_tensors: vec!["something.weight".into()],
        })
    }

    #[test]
    fn finds_delta_by_module_name() {
        let lora = sample();
        let found = lora
            .find_delta("blocks.0.attention.gate.weight")
            .expect("delta");
        assert_eq!(found.base_name, "blocks.0.attention.gate");
        assert_eq!(found.shape, vec![2, 2]);
        assert!(lora.find_delta("blocks.0.attention.gate.bias").is_none());
        assert!(lora.find_delta("blocks.0.attention.qkv.weight").is_none());
    }

    #[test]
    fn finds_override_by_exact_name() {
        let lora = sample();
        assert_eq!(
            lora.find_override("duration_predictor.null_speaker")
                .map(|o| o.dtype),
            Some(LoraDtype::F32)
        );
        assert_eq!(
            lora.find_override("duration_predictor.token_input_proj.weight")
                .map(|o| o.shape.clone()),
            Some(vec![2, 2])
        );
        // Overrides are exact: no `.weight` stripping.
        assert!(lora
            .find_override("duration_predictor.token_input_proj")
            .is_none());
    }

    #[test]
    fn affects_cache_keys() {
        let lora = sample();
        assert!(lora.affects("blocks.0.attention.gate.weight"));
        assert!(lora.affects("tile16:blocks.0.mlp.w1.weight"));
        assert!(lora.affects("duration_predictor.null_speaker"));
        assert!(!lora.affects("blocks.0.mlp.w3.weight"));
        // bracket_codes is an override too, so it counts as affected.
        assert!(lora.affects("duration_predictor.bracket_codes"));
    }

    #[test]
    fn applies_f32_delta_in_place() {
        let mut base = vec![1.0f32, 2.0, 3.0, 4.0];
        apply_delta_f32(&mut base, &[0.5, -0.5, 1.0, -1.0]).expect("apply");
        assert_eq!(base, vec![1.5, 1.5, 4.0, 3.0]);

        let mut short = vec![1.0f32];
        assert!(apply_delta_f32(&mut short, &[1.0, 1.0]).is_err());

        let mut base = vec![f32::MAX];
        assert!(apply_delta_f32(&mut base, &[f32::MAX]).is_err());
    }

    fn f32_bytes(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn resolve_overlay_override_hit() {
        let lora = sample();
        let base = f32_bytes(&[9.0, 9.0, 9.0, 9.0]);
        let out = resolve_overlay(
            "duration_predictor.token_input_proj.weight",
            &base,
            &[2, 2],
            &lora,
        )
        .expect("override");
        let expected = &lora
            .find_override("duration_predictor.token_input_proj.weight")
            .expect("override")
            .data;
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), expected.as_slice());
        assert_ne!(out.as_ref(), base.as_slice());
    }

    #[test]
    fn resolve_overlay_override_dtype_rejected() {
        let lora = sample();
        let base = f32_bytes(&[1.0, 2.0, 3.0]);
        // bracket_codes is I8, so an F32 base must reject it.
        let err = resolve_overlay(
            "duration_predictor.bracket_codes",
            &base,
            &[3],
            &lora,
        )
        .expect_err("dtype rejected");
        assert!(err.to_string().contains("non-F32 LoRA override"));
    }

    #[test]
    fn resolve_overlay_override_shape_rejected() {
        let lora = sample();
        let base = f32_bytes(&[1.0, 2.0]);
        let err = resolve_overlay("duration_predictor.token_input_proj.weight", &base, &[2], &lora)
            .expect_err("shape rejected");
        assert!(err.to_string().contains("LoRA override shape"));
    }

    #[test]
    fn resolve_overlay_delta_hit() {
        let lora = ActiveLora::from_set(LoraDeltaSet {
            deltas: vec![delta("blocks.0.attention.gate", vec![1.0; 4], vec![2, 2])],
            overrides: vec![],
            ignored_tensors: vec![],
        });
        let base = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let out = resolve_overlay("blocks.0.attention.gate.weight", &base, &[2, 2], &lora)
            .expect("delta");
        assert!(matches!(out, std::borrow::Cow::Owned(_)));
        let values: Vec<f32> = out
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(values, vec![2.0, 3.0, 4.0, 5.0]);
    }

    #[test]
    fn resolve_overlay_delta_size_rejected() {
        let lora = sample();
        let base = f32_bytes(&[1.0, 2.0]);
        let err = resolve_overlay("blocks.0.attention.gate.weight", &base, &[2], &lora)
            .expect_err("size rejected");
        assert!(err.to_string().contains("LoRA delta size"));
    }

    #[test]
    fn resolve_overlay_miss_returns_base() {
        let lora = sample();
        let base = f32_bytes(&[1.0, 2.0, 3.0, 4.0]);
        let out = resolve_overlay("blocks.0.mlp.w3.weight", &base, &[2, 2], &lora)
            .expect("miss");
        assert!(matches!(out, std::borrow::Cow::Borrowed(_)));
        assert_eq!(out.as_ref(), base.as_slice());
    }

    #[test]
    fn stale_keys_filters_affected() {
        let lora = sample();
        let keys = [
            "blocks.0.attention.gate.weight",
            "tile16:blocks.0.mlp.w1.weight",
            "duration_predictor.null_speaker",
            "blocks.0.mlp.w3.weight",
            "duration_predictor.bracket_codes",
        ];
        let stale = stale_keys(keys.iter().copied(), &lora);
        assert_eq!(
            stale,
            vec![
                "blocks.0.attention.gate.weight",
                "tile16:blocks.0.mlp.w1.weight",
                "duration_predictor.null_speaker",
                "duration_predictor.bracket_codes",
            ]
        );
        assert!(!stale.iter().any(|k| k == "blocks.0.mlp.w3.weight"));
    }
}
