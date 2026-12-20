//! Pure-CPU parsing of LoRA safetensors adapters and delta-weight computation.
//! This module never touches the Irodori main-model metadata or any GPU state.
use safetensors::{Dtype, SafeTensors};
use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

const A_SUFFIX: &str = ".lora_A.weight";
const B_SUFFIX: &str = ".lora_B.weight";

#[derive(Debug)]
pub enum LoraError {
    Io(std::io::Error),
    Safetensors(safetensors::SafeTensorError),
    MissingPair(String),
    ShapeMismatch(String),
    UnsupportedDtype { name: String, dtype: String },
    NonFinite(String),
}

impl fmt::Display for LoraError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "lora io error: {e}"),
            Self::Safetensors(e) => write!(f, "lora safetensors error: {e}"),
            Self::MissingPair(m) => write!(f, "missing lora pair: {m}"),
            Self::ShapeMismatch(m) => write!(f, "lora shape mismatch: {m}"),
            Self::UnsupportedDtype { name, dtype } => {
                write!(f, "unsupported lora dtype {dtype} for tensor {name}")
            }
            Self::NonFinite(m) => write!(f, "non-finite lora value: {m}"),
        }
    }
}

impl std::error::Error for LoraError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            Self::Safetensors(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for LoraError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

impl From<safetensors::SafeTensorError> for LoraError {
    fn from(value: safetensors::SafeTensorError) -> Self {
        Self::Safetensors(value)
    }
}

/// One computed ΔW for a base module, row-major `[out, in]`.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraDelta {
    pub base_name: String,
    pub data: Vec<f32>,
    pub shape: Vec<usize>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LoraDtype {
    F32,
    I8,
}

/// A full-tensor replacement (e.g. `modules_to_save`) kept as raw bytes.
#[derive(Debug, Clone, PartialEq)]
pub struct LoraOverride {
    pub base_name: String,
    pub dtype: LoraDtype,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

#[derive(Debug, Clone, Default)]
pub struct LoraDeltaSet {
    pub deltas: Vec<LoraDelta>,
    pub overrides: Vec<LoraOverride>,
    pub ignored_tensors: Vec<String>,
}

const PREFIX: &str = "base_model.model.";
const OVERRIDE_PREFIX: &str = "duration_predictor.";

/// Strip the PEFT wrapper prefix so names line up with base-model keys.
fn normalize_base_name(name: &str) -> &str {
    name.strip_prefix(PREFIX).unwrap_or(name)
}

struct Pair<'a> {
    base: String,
    a: &'a str,
    b: &'a str,
}

/// Classify names into A/B pairs, override names and ignored names.
fn classify<'a>(
    names: &[&'a str],
) -> Result<(Vec<Pair<'a>>, Vec<&'a str>, Vec<String>), LoraError> {
    let mut a_map: BTreeMap<&str, &str> = BTreeMap::new();
    let mut b_map: BTreeMap<&str, &str> = BTreeMap::new();
    for &name in names {
        if let Some(base) = name.strip_suffix(A_SUFFIX) {
            a_map.entry(normalize_base_name(base)).or_insert(name);
        } else if let Some(base) = name.strip_suffix(B_SUFFIX) {
            b_map.entry(normalize_base_name(base)).or_insert(name);
        }
    }

    let mut pairs = Vec::new();
    for (&base, &a) in &a_map {
        let b = b_map
            .get(base)
            .copied()
            .ok_or_else(|| LoraError::MissingPair(format!("{base}: A without B")))?;
        pairs.push(Pair {
            base: base.to_string(),
            a,
            b,
        });
    }
    for base in b_map.keys() {
        if !a_map.contains_key(base) {
            return Err(LoraError::MissingPair(format!("{base}: B without A")));
        }
    }

    let mut overrides = Vec::new();
    let mut ignored = Vec::new();
    for &name in names {
        if name.ends_with(A_SUFFIX) || name.ends_with(B_SUFFIX) {
            continue;
        }
        if normalize_base_name(name).starts_with(OVERRIDE_PREFIX) {
            overrides.push(name);
        } else {
            ignored.push(name.to_string());
        }
    }
    ignored.sort_unstable();
    ignored.dedup();
    Ok((pairs, overrides, ignored))
}

/// Extract little-endian F32 payload for one tensor info.
fn read_f32(
    name: &str,
    info: &safetensors::tensor::TensorInfo,
    bytes: &[u8],
    start: usize,
) -> Result<(Vec<f32>, Vec<usize>), LoraError> {
    if info.dtype != Dtype::F32 {
        return Err(LoraError::UnsupportedDtype {
            name: name.to_string(),
            dtype: format!("{:?}", info.dtype),
        });
    }
    let (a, b) = info.data_offsets;
    let lo = start
        .checked_add(a)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: offset overflow")))?;
    let hi = start
        .checked_add(b)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: offset overflow")))?;
    let raw = bytes
        .get(lo..hi)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: byte range out of file")))?;
    let count = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: shape overflow")))?;
    let expected = count
        .checked_mul(4)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: shape overflow")))?;
    if raw.len() != expected {
        return Err(LoraError::ShapeMismatch(format!(
            "{name}: {} payload bytes for {count} f32 elements",
            raw.len()
        )));
    }
    let data = raw
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    Ok((data, info.shape.clone()))
}

/// Extract raw little-endian bytes for an override tensor, validating dtype.
fn read_override(
    name: &str,
    info: &safetensors::tensor::TensorInfo,
    bytes: &[u8],
    start: usize,
) -> Result<LoraOverride, LoraError> {
    let (dtype, width) = match info.dtype {
        Dtype::F32 => (LoraDtype::F32, 4usize),
        Dtype::I8 => (LoraDtype::I8, 1usize),
        other => {
            return Err(LoraError::UnsupportedDtype {
                name: name.to_string(),
                dtype: format!("{other:?}"),
            })
        }
    };
    let (a, b) = info.data_offsets;
    let lo = start
        .checked_add(a)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: offset overflow")))?;
    let hi = start
        .checked_add(b)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: offset overflow")))?;
    let raw = bytes
        .get(lo..hi)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: byte range out of file")))?;
    let count = info
        .shape
        .iter()
        .try_fold(1usize, |acc, &d| acc.checked_mul(d))
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: shape overflow")))?;
    let expected = count
        .checked_mul(width)
        .ok_or_else(|| LoraError::ShapeMismatch(format!("{name}: shape overflow")))?;
    if raw.len() != expected {
        return Err(LoraError::ShapeMismatch(format!(
            "{name}: {} payload bytes for {count} {dtype:?} elements",
            raw.len()
        )));
    }
    if dtype == LoraDtype::F32 {
        for (i, chunk) in raw.chunks_exact(4).enumerate() {
            let value = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            if !value.is_finite() {
                return Err(LoraError::NonFinite(format!("{name}[{i}] is {value}")));
            }
        }
    }
    Ok(LoraOverride {
        base_name: normalize_base_name(name).to_string(),
        dtype,
        shape: info.shape.clone(),
        data: raw.to_vec(),
    })
}

/// ΔW = scale * (B × A), A `[r, in]`, B `[out, r]`, output `[out, in]`.
pub fn compute_delta(
    a: &[f32],
    a_shape: &[usize],
    b: &[f32],
    b_shape: &[usize],
    scale: f32,
) -> Result<Vec<f32>, LoraError> {
    if !scale.is_finite() {
        return Err(LoraError::NonFinite(format!("scale {scale}")));
    }
    if a_shape.len() != 2 || b_shape.len() != 2 {
        return Err(LoraError::ShapeMismatch(format!(
            "lora A/B must be 2-D, got {a_shape:?} and {b_shape:?}"
        )));
    }
    let (rank, in_dim) = (a_shape[0], a_shape[1]);
    let (out_dim, b_rank) = (b_shape[0], b_shape[1]);
    if rank != b_rank {
        return Err(LoraError::ShapeMismatch(format!(
            "lora rank mismatch: A {a_shape:?} vs B {b_shape:?}"
        )));
    }
    let a_expected = rank
        .checked_mul(in_dim)
        .ok_or_else(|| LoraError::ShapeMismatch("A shape overflow".into()))?;
    let b_expected = out_dim
        .checked_mul(rank)
        .ok_or_else(|| LoraError::ShapeMismatch("B shape overflow".into()))?;
    if a.len() != a_expected || b.len() != b_expected {
        return Err(LoraError::ShapeMismatch(format!(
            "lora payload length mismatch: A {} (want {a_expected}), B {} (want {b_expected})",
            a.len(),
            b.len()
        )));
    }

    let out_len = out_dim
        .checked_mul(in_dim)
        .ok_or_else(|| LoraError::ShapeMismatch("output shape overflow".into()))?;
    let mut out = vec![0f32; out_len];
    for i in 0..out_dim {
        for j in 0..in_dim {
            let mut acc = 0f32;
            for k in 0..rank {
                acc += b[i * rank + k] * a[k * in_dim + j];
            }
            let value = scale * acc;
            if !value.is_finite() {
                return Err(LoraError::NonFinite(format!(
                    "delta[{i},{j}] is {value}"
                )));
            }
            out[i * in_dim + j] = value;
        }
    }
    Ok(out)
}

fn compute_pair(
    pair: &Pair<'_>,
    tensors: &std::collections::HashMap<String, &safetensors::tensor::TensorInfo>,
    bytes: &[u8],
    start: usize,
    scale: f32,
) -> Result<LoraDelta, LoraError> {
    let a_info = tensors
        .get(pair.a)
        .ok_or_else(|| LoraError::MissingPair(format!("{}: A vanished", pair.base)))?;
    let b_info = tensors
        .get(pair.b)
        .ok_or_else(|| LoraError::MissingPair(format!("{}: B vanished", pair.base)))?;
    let (a_data, a_shape) = read_f32(pair.a, a_info, bytes, start)?;
    let (b_data, b_shape) = read_f32(pair.b, b_info, bytes, start)?;
    let data = compute_delta(&a_data, &a_shape, &b_data, &b_shape, scale)?;
    Ok(LoraDelta {
        base_name: pair.base.clone(),
        data,
        shape: vec![b_shape[0], a_shape[1]],
    })
}

/// Parse an `adapter_model.safetensors` file into per-module ΔW values.
pub fn load_lora_deltas(path: &Path, scale: f32) -> Result<LoraDeltaSet, LoraError> {
    let bytes = std::fs::read(path)?;
    let (header_len, meta) = SafeTensors::read_metadata(&bytes)?;
    let start = header_len + 8;
    let tensors = meta.tensors();

    let mut names: Vec<&str> = tensors.keys().map(String::as_str).collect();
    names.sort_unstable();
    let (pairs, override_names, ignored_tensors) = classify(&names)?;

    let workers = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .min(pairs.len().max(1));
    let results: Vec<Result<LoraDelta, LoraError>> = if pairs.len() <= 1 || workers <= 1 {
        let mut out = Vec::with_capacity(pairs.len());
        for pair in &pairs {
            out.push(compute_pair(pair, &tensors, &bytes, start, scale));
        }
        out
    } else {
        let idx = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers);
            for _ in 0..workers {
                handles.push(s.spawn(|| {
                    let mut local = Vec::new();
                    loop {
                        let i = idx.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if i >= pairs.len() {
                            break;
                        }
                        let r = compute_pair(&pairs[i], &tensors, &bytes, start, scale);
                        local.push((i, r));
                    }
                    local
                }));
            }
            let mut slots: Vec<Option<Result<LoraDelta, LoraError>>> =
                (0..pairs.len()).map(|_| None).collect();
            for h in handles {
                for (i, r) in h.join().expect("lora worker panicked") {
                    slots[i] = Some(r);
                }
            }
            slots
                .into_iter()
                .map(|s| s.expect("slot filled"))
                .collect()
        })
    };
    // Preserve the original serial error priority: lowest pair index first.
    let mut deltas = Vec::with_capacity(pairs.len());
    for r in results {
        deltas.push(r?);
    }

    let mut overrides = Vec::with_capacity(override_names.len());
    for name in override_names {
        let info = tensors
            .get(name)
            .ok_or_else(|| LoraError::MissingPair(format!("{name}: vanished")))?;
        overrides.push(read_override(name, info, &bytes, start)?);
    }
    overrides.sort_by(|a, b| a.base_name.cmp(&b.base_name));

    Ok(LoraDeltaSet {
        deltas,
        overrides,
        ignored_tensors,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn computes_scaled_delta() {
        // A = [[1,2],[3,4]], B = [[1,2],[3,4]] => B*A = [[7,10],[15,22]].
        let a = [1.0f32, 2.0, 3.0, 4.0];
        let b = [1.0f32, 2.0, 3.0, 4.0];
        let out = compute_delta(&a, &[2, 2], &b, &[2, 2], 2.0).expect("delta");
        assert_eq!(out, vec![14.0, 20.0, 30.0, 44.0]);
        assert!(compute_delta(&a, &[2, 2], &b, &[2, 2], f32::NAN).is_err());
    }

    #[test]
    fn rejects_shape_mismatch() {
        let a = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b = [1.0f32, 2.0, 3.0];
        // A rank 2 vs B rank 3.
        assert!(matches!(
            compute_delta(&a, &[2, 3], &b, &[1, 3], 1.0),
            Err(LoraError::ShapeMismatch(_))
        ));
        // Wrong payload length for the declared shape.
        assert!(matches!(
            compute_delta(&a[..5], &[2, 3], &b, &[1, 2], 1.0),
            Err(LoraError::ShapeMismatch(_))
        ));
    }

    #[test]
    fn pairs_lora_and_ignores_other_names() {
        let names = [
            "blocks.0.attn.lora_B.weight",
            "modules_to_save.embed.weight",
            "blocks.0.attn.lora_A.weight",
            "base.weight",
        ];
        let (pairs, overrides, ignored) = classify(&names).expect("pairs");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].base, "blocks.0.attn");
        assert_eq!(pairs[0].a, "blocks.0.attn.lora_A.weight");
        assert_eq!(pairs[0].b, "blocks.0.attn.lora_B.weight");
        assert!(overrides.is_empty());
        assert_eq!(ignored, vec!["base.weight", "modules_to_save.embed.weight"]);

        // Prefixed and bare spellings of the same module pair up after
        // normalization instead of becoming an orphan.
        let mixed = [
            "base_model.model.blocks.0.attn.lora_A.weight",
            "blocks.0.attn.lora_B.weight",
        ];
        let (pairs, _, _) = classify(&mixed).expect("mixed prefixes");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].base, "blocks.0.attn");

        let orphan = ["only.lora_A.weight"];
        assert!(matches!(
            classify(&orphan),
            Err(LoraError::MissingPair(_))
        ));
    }

    #[test]
    fn loads_synthetic_safetensors() {
        // Minimal SafeTensors: 8-byte LE header length + JSON header + data.
        let json = concat!(
            r#"{"a.lora_A.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"#,
            r#""a.lora_B.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]},"#,
            r#""ignored.weight":{"dtype":"F32","shape":[1],"data_offsets":[32,36]}}"#,
        );
        let mut header = json.as_bytes().to_vec();
        // SafeTensors requires the header to be padded to 8-byte alignment.
        while (header.len() + 8) % 8 != 0 {
            header.push(b' ');
        }

        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        for v in [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 7.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "iro_weights_lora_{}_{unique}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).expect("write fixture");

        let set = load_lora_deltas(&path, 2.0);
        std::fs::remove_file(&path).expect("remove fixture");
        let set = set.expect("load deltas");

        assert_eq!(set.deltas.len(), 1);
        let delta = &set.deltas[0];
        assert_eq!(delta.base_name, "a");
        assert_eq!(delta.shape, vec![2, 2]);
        assert_eq!(delta.data, vec![14.0, 20.0, 30.0, 44.0]);
        assert!(set
            .ignored_tensors
            .iter()
            .any(|name| name == "ignored.weight"));
    }

    /// Write a minimal SafeTensors file (8-byte LE header len + padded header +
    /// data) to a unique temp path and return it.
    fn write_fixture(json: &str, data: &[u8]) -> std::path::PathBuf {
        let mut header = json.as_bytes().to_vec();
        while (header.len() + 8) % 8 != 0 {
            header.push(b' ');
        }
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(&header);
        bytes.extend_from_slice(data);

        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .expect("clock")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "iro_weights_lora_{}_{unique}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &bytes).expect("write fixture");
        path
    }

    #[test]
    fn classifies_prefixed_deltas_and_overrides() {
        // Layout: A [0,16) B [16,32) null_speaker [32,40)
        //         bracket_codes [40,43) something [43,47)
        let json = concat!(
            r#"{"base_model.model.layer.lora_A.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]},"#,
            r#""base_model.model.layer.lora_B.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[16,32]},"#,
            r#""base_model.model.duration_predictor.null_speaker":{"dtype":"F32","shape":[2],"data_offsets":[32,40]},"#,
            r#""base_model.model.duration_predictor.bracket_codes":{"dtype":"I8","shape":[3],"data_offsets":[40,43]},"#,
            r#""something.weight":{"dtype":"F32","shape":[1],"data_offsets":[43,47]}}"#,
        );
        let mut data = Vec::new();
        for v in [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0] {
            data.extend_from_slice(&v.to_le_bytes());
        }
        data.extend_from_slice(&[0x01, 0x80, 0xff]);
        data.extend_from_slice(&8.0f32.to_le_bytes());

        let path = write_fixture(json, &data);
        let set = load_lora_deltas(&path, 1.0);
        std::fs::remove_file(&path).expect("remove fixture");
        let set = set.expect("load deltas");

        // ΔW: prefix stripped, still F32-only.
        assert_eq!(set.deltas.len(), 1);
        assert_eq!(set.deltas[0].base_name, "layer");
        assert_eq!(set.deltas[0].shape, vec![2, 2]);
        assert_eq!(set.deltas[0].data, vec![7.0, 10.0, 15.0, 22.0]);

        // Overrides sorted by base_name; raw bytes preserved.
        let names: Vec<&str> = set
            .overrides
            .iter()
            .map(|o| o.base_name.as_str())
            .collect();
        assert_eq!(
            names,
            vec![
                "duration_predictor.bracket_codes",
                "duration_predictor.null_speaker"
            ]
        );
        let codes = &set.overrides[0];
        assert_eq!(codes.dtype, LoraDtype::I8);
        assert_eq!(codes.shape, vec![3]);
        assert_eq!(codes.data, vec![0x01, 0x80, 0xff]);
        let speaker = &set.overrides[1];
        assert_eq!(speaker.dtype, LoraDtype::F32);
        assert_eq!(speaker.shape, vec![2]);
        assert_eq!(speaker.data.len(), 8);
        let speaker_f32: Vec<f32> = speaker
            .data
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        assert_eq!(speaker_f32, vec![5.0, 6.0]);

        // Non-LoRA, non-override keys keep their original spelling.
        assert_eq!(set.ignored_tensors, vec!["something.weight"]);
    }

    #[test]
    fn loads_many_pairs_in_sorted_order() {
        // Eight [2,2] A/B pairs named in reverse so sorting is observable.
        let mut entries = Vec::new();
        let mut offset = 0usize;
        let mut data = Vec::new();
        for i in (0..8).rev() {
            let a_name = format!("base_model.model.blocks.{i}.lora_A.weight");
            let b_name = format!("base_model.model.blocks.{i}.lora_B.weight");
            entries.push(format!(
                r#""{a_name}":{{"dtype":"F32","shape":[2,2],"data_offsets":[{offset},{}]}}"#,
                offset + 16
            ));
            offset += 16;
            entries.push(format!(
                r#""{b_name}":{{"dtype":"F32","shape":[2,2],"data_offsets":[{offset},{}]}}"#,
                offset + 16
            ));
            offset += 16;
            for v in [1.0f32, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0] {
                data.extend_from_slice(&v.to_le_bytes());
            }
        }
        let json = format!("{{{}}}", entries.join(","));
        let path = write_fixture(&json, &data);
        let set = load_lora_deltas(&path, 2.0);
        std::fs::remove_file(&path).expect("remove fixture");
        let set = set.expect("load deltas");

        assert_eq!(set.deltas.len(), 8);
        let names: Vec<&str> = set.deltas.iter().map(|d| d.base_name.as_str()).collect();
        let expected: Vec<String> = (0..8).map(|i| format!("blocks.{i}")).collect();
        assert_eq!(names, expected.iter().map(String::as_str).collect::<Vec<_>>());
        for delta in &set.deltas {
            assert_eq!(delta.shape, vec![2, 2]);
            assert_eq!(delta.data, vec![14.0, 20.0, 30.0, 44.0]);
        }
    }

    #[test]
    fn rejects_orphan_a_in_loader() {
        let json = concat!(
            r#"{"lonely.lora_A.weight":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#,
        );
        let data: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let path = write_fixture(json, &data);
        let result = load_lora_deltas(&path, 1.0);
        std::fs::remove_file(&path).expect("remove fixture");
        let err = result.expect_err("missing B");
        assert!(
            matches!(err, LoraError::MissingPair(ref m) if m == "lonely: A without B"),
            "unexpected error: {err}"
        );
    }
}
