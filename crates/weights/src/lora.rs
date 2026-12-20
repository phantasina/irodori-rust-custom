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

#[derive(Debug, Clone, Default)]
pub struct LoraDeltaSet {
    pub deltas: Vec<LoraDelta>,
    pub ignored_tensors: Vec<String>,
}

struct Pair<'a> {
    base: &'a str,
    a: &'a str,
    b: &'a str,
}

/// Split tensor names into sorted A/B pairs and sorted ignored names.
fn pair_names<'a>(
    names: &[&'a str],
) -> Result<(Vec<Pair<'a>>, Vec<String>), LoraError> {
    let mut a_map: BTreeMap<&str, &str> = BTreeMap::new();
    let mut b_map: BTreeMap<&str, &str> = BTreeMap::new();
    for &name in names {
        if let Some(base) = name.strip_suffix(A_SUFFIX) {
            a_map.insert(base, name);
        } else if let Some(base) = name.strip_suffix(B_SUFFIX) {
            b_map.insert(base, name);
        }
    }

    let mut pairs = Vec::new();
    for (&base, &a) in &a_map {
        let b = b_map
            .get(base)
            .copied()
            .ok_or_else(|| LoraError::MissingPair(format!("{base}: A without B")))?;
        pairs.push(Pair { base, a, b });
    }
    for base in b_map.keys() {
        if !a_map.contains_key(base) {
            return Err(LoraError::MissingPair(format!("{base}: B without A")));
        }
    }

    let mut ignored = Vec::new();
    for &name in names {
        if !name.ends_with(A_SUFFIX) && !name.ends_with(B_SUFFIX) {
            ignored.push(name.to_string());
        }
    }
    ignored.sort_unstable();
    ignored.dedup();
    Ok((pairs, ignored))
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

/// Parse an `adapter_model.safetensors` file into per-module ΔW values.
pub fn load_lora_deltas(path: &Path, scale: f32) -> Result<LoraDeltaSet, LoraError> {
    let bytes = std::fs::read(path)?;
    let (header_len, meta) = SafeTensors::read_metadata(&bytes)?;
    let start = header_len + 8;
    let tensors = meta.tensors();

    let mut names: Vec<&str> = tensors.keys().map(String::as_str).collect();
    names.sort_unstable();
    let (pairs, ignored_tensors) = pair_names(&names)?;

    let mut deltas = Vec::with_capacity(pairs.len());
    for pair in pairs {
        let a_info = tensors
            .get(pair.a)
            .ok_or_else(|| LoraError::MissingPair(format!("{}: A vanished", pair.base)))?;
        let b_info = tensors
            .get(pair.b)
            .ok_or_else(|| LoraError::MissingPair(format!("{}: B vanished", pair.base)))?;
        let (a_data, a_shape) = read_f32(pair.a, a_info, &bytes, start)?;
        let (b_data, b_shape) = read_f32(pair.b, b_info, &bytes, start)?;
        let data = compute_delta(&a_data, &a_shape, &b_data, &b_shape, scale)?;
        deltas.push(LoraDelta {
            base_name: pair.base.to_string(),
            data,
            shape: vec![b_shape[0], a_shape[1]],
        });
    }

    Ok(LoraDeltaSet {
        deltas,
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
        let (pairs, ignored) = pair_names(&names).expect("pairs");
        assert_eq!(pairs.len(), 1);
        assert_eq!(pairs[0].base, "blocks.0.attn");
        assert_eq!(pairs[0].a, "blocks.0.attn.lora_A.weight");
        assert_eq!(pairs[0].b, "blocks.0.attn.lora_B.weight");
        assert_eq!(ignored, vec!["base.weight", "modules_to_save.embed.weight"]);

        let orphan = ["only.lora_A.weight"];
        assert!(matches!(
            pair_names(&orphan),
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
}
