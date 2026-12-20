//! Zero-copy, read-only views over the published Irodori and DACVAE checkpoints.
//! Keep model files immutable for the lifetime of the mapping.
use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, fs::File, ops::Range, path::Path};

pub mod lora;
mod pth;
mod text;
pub use text::{normalize, tag_dropout, Tokenizer};

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum DType {
    F32,
    I8,
}

pub struct Tensor<'a> {
    pub shape: &'a [usize],
    pub dtype: DType,
    pub data: &'a [u8],
}

struct Entry {
    shape: Vec<usize>,
    dtype: DType,
    bytes: Range<usize>,
}
type Index = BTreeMap<String, Entry>;

// tools/golden/schema.py regenerates these independently on a trusted
// checkpoint. A schema change requires reviewing the fixed GPU layouts.
const MAIN_SCHEMA: &str = "1ac34b71eb59aeaebef556559f57615873016dc9dc15c39f1819c4396180aa1f";
const CODEC_SCHEMA: &str = "bed774163ae68597a69f16abb156d5c854a22bad24411e026caf391dc00b9408";

/// Hash one compact JSON line [name,dtype,shape] per tensor in lexical order.
/// Do not page in tensor storage. The optional tools/verify-models.ps1 verifies
/// all payload bytes separately against a trusted models-lock.json.
fn schema(index: &Index, file_len: usize) -> Result<String> {
    let mut hash = Sha256::new();
    for (name, entry) in index {
        ensure!(
            (1..=3).contains(&entry.shape.len()) && !entry.shape.contains(&0),
            "bad shape for {name}: {:?}",
            entry.shape
        );
        let (kind, unit) = match entry.dtype {
            DType::F32 => ("F32", 4usize),
            DType::I8 => ("I8", 1usize),
        };
        let length = entry
            .shape
            .iter()
            .copied()
            .try_fold(unit, usize::checked_mul)
            .with_context(|| format!("shape overflow for {name}"))?;
        ensure!(
            entry.bytes.end <= file_len && entry.bytes.len() == length,
            "bad byte length for {name}"
        );
        hash.update(serde_json::to_vec(&(name, kind, &entry.shape))?);
        hash.update(b"\n");
    }
    Ok(format!("{:x}", hash.finalize()))
}

fn validate(index: &Index, file_len: usize, config: &Value, text: Option<&Value>) -> Result<()> {
    let (count, expected) = if let Some(t) = text {
        ensure!(
            config["flow_parameterization"] == "rf_velocity"
                && config["text_add_bos"] == true
                && config["norm_eps"] == 1e-5
                && config["latent_dim"] == 32
                && config["model_dim"] == 1280
                && config["num_heads"] == 20
                && config["num_layers"] == 12
                && config["speaker_patch_size"] == 4
                && config["prefix_patch_size"] == 4
                && config["text_vocab_size"] == 102400
                && t["model_type"] == "modernbert"
                && t["num_hidden_layers"] == 25
                && t["hidden_size"] == 768
                && t["num_attention_heads"] == 12
                && t["local_attention"] == 128
                && t["rope_parameters"]["sliding_attention"]["rope_theta"].as_f64() == Some(10000.)
                && t["rope_parameters"]["full_attention"]["rope_theta"].as_f64() == Some(160000.),
            "unsupported Irodori v5 Small configuration"
        );
        (1027, MAIN_SCHEMA)
    } else {
        ensure!(
            config["sample_rate"] == 48000
                && config["encoder_dim"] == 64
                && config["latent_dim"] == 1024
                && config["decoder_dim"] == 1536
                && config["codebook_dim"] == 32
                && config["encoder_rates"] == serde_json::json!([2, 8, 10, 12])
                && config["decoder_rates"] == serde_json::json!([12, 10, 8, 2]),
            "unsupported DACVAE configuration"
        );
        (317, CODEC_SCHEMA)
    };
    ensure!(
        index.len() == count,
        "expected {count} tensors, found {}",
        index.len()
    );
    let actual = schema(index, file_len)?;
    ensure!(
        actual == expected,
        "incompatible tensor names, shapes or dtypes: {actual}, expected {expected}"
    );
    Ok(())
}

pub struct Weights {
    file: File,
    map: Mmap,
    index: Index,
    /// Main config_json or codec metadata.kwargs.
    pub config: Value,
    /// text_encoder_config_json for the TTS checkpoint.
    pub text_config: Option<Value>,
}

impl Weights {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        Self::map_file(path).with_context(|| format!("open {}", path.display()))
    }

    fn map_file(path: &Path) -> Result<Self> {
        let mut options = File::options();
        options.read(true);
        #[cfg(windows)]
        {
            use std::os::windows::fs::OpenOptionsExt;
            options.share_mode(1); // FILE_SHARE_READ, deny writers
        }
        let file = options.open(path)?;
        // SAFETY: read-only map, model files must remain immutable during inference.
        let map = unsafe { Mmap::map(&file)? };
        let is_zip = map.starts_with(b"PK\x03\x04");
        if let Some(ext) = path.extension() {
            ensure!(
                !(ext.eq_ignore_ascii_case("pth") && !is_zip
                    || ext.eq_ignore_ascii_case("safetensors") && is_zip),
                "checkpoint container does not match filename"
            );
        }
        let (index, config, text_config) = if is_zip {
            let (index, config) = pth::read(&map)?;
            (index, config, None)
        } else {
            let len = u64::from_le_bytes(map.get(..8).context("truncated checkpoint")?.try_into()?);
            ensure!(
                (2..=4 * 1024 * 1024).contains(&len),
                "invalid Irodori SafeTensors header size"
            );
            let (len, meta) = SafeTensors::read_metadata(&map)?;
            let start = len + 8;
            let mut index = Index::new();
            for (key, info) in meta.tensors() {
                let dtype = match info.dtype {
                    Dtype::F32 => DType::F32,
                    Dtype::I8 => DType::I8,
                    other => bail!("unsupported {other:?} tensor {key}"),
                };
                let (a, b) = info.data_offsets;
                index.insert(
                    key,
                    Entry {
                        shape: info.shape.clone(),
                        dtype,
                        bytes: start.checked_add(a).context("offset overflow")?
                            ..start.checked_add(b).context("offset overflow")?,
                    },
                );
            }
            let fields = meta
                .metadata()
                .as_ref()
                .context("missing Irodori metadata")?;
            let config = serde_json::from_str(fields.get("config_json").context("config_json")?)?;
            let text_config = serde_json::from_str(
                fields
                    .get("text_encoder_config_json")
                    .context("text_encoder_config_json")?,
            )?;
            (index, config, Some(text_config))
        };
        validate(&index, map.len(), &config, text_config.as_ref())?;
        Ok(Self {
            file,
            map,
            index,
            config,
            text_config,
        })
    }

    pub fn get(&self, name: &str) -> Result<Tensor<'_>> {
        let e = self
            .index
            .get(name)
            .with_context(|| format!("missing tensor {name}"))?;
        Ok(Tensor {
            shape: &e.shape,
            dtype: e.dtype,
            data: self.map.get(e.bytes.clone()).context("bad tensor range")?,
        })
    }

    /// Remap the same open file to release resident upload pages without
    /// evicting unrelated pages or accepting a replacement at the same path.
    pub fn release_pages(&mut self) -> Result<()> {
        // SAFETY: the read-only file and its exclusive writer restriction
        // remain alive, and &mut self excludes all outstanding views.
        self.map = unsafe { Mmap::map(&self.file)? };
        Ok(())
    }
    pub fn names(&self) -> impl ExactSizeIterator<Item = &str> {
        self.index.keys().map(String::as_str)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_shape_before_gpu_upload() -> Result<()> {
        let entry = |shape| {
            Index::from([(
                "test".into(),
                Entry {
                    shape,
                    dtype: DType::F32,
                    bytes: 8..32,
                },
            )])
        };
        let valid = schema(&entry(vec![2, 3]), 32)?;
        assert_ne!(valid, schema(&entry(vec![3, 2]), 32)?);
        assert!(schema(&entry(vec![2, 3]), 31).is_err());
        for bad in [
            vec![],
            vec![0, 3],
            vec![1, 2, 3, 1],
            vec![usize::MAX],
            vec![3, 3],
        ] {
            assert!(schema(&entry(bad), 32).is_err());
        }
        Ok(())
    }
}
