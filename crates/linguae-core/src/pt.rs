//! Loading the single-file `linguae.pt` artifact.
//!
//! The file is a PyTorch zip archive produced by `export_models.py`
//! (`torch.save` of `{"config", "state_dict", "vocab", "labels"}`). It is
//! self-contained: weights, model configuration, character vocabulary and
//! label mapping all live in one file, so no sibling JSON files are needed.

use std::collections::HashMap;
use std::io::{BufReader, Cursor, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use candle_core::pickle::{Object, Stack};
use candle_core::{DType, Device};
use candle_nn::VarBuilder;

use crate::config::Config;
use crate::error::{Error, Result};
use crate::text::{PAD_ID, UNK_ID};

/// The model bundled into the binary, so the CLI works without downloading
/// or locating an artifact file.
const EMBEDDED_PT: &[u8] = include_bytes!("../model/linguae.pt");

static EMBEDDED_PATH: OnceLock<PathBuf> = OnceLock::new();

/// Materialize the bundled `linguae.pt` into the temp dir and return its path.
///
/// candle's `.pt` reader is path-based, so the embedded bytes are written out
/// once per process; the file is only (re)written when missing or stale.
pub fn embedded_path() -> Result<PathBuf> {
    if let Some(path) = EMBEDDED_PATH.get() {
        return Ok(path.clone());
    }
    let path = materialize_embedded()?;
    let _ = EMBEDDED_PATH.set(path.clone());
    Ok(path)
}

fn materialize_embedded() -> Result<PathBuf> {
    let directory = std::env::temp_dir().join("linguae-core");
    std::fs::create_dir_all(&directory).map_err(|source| Error::Read {
        path: directory.clone(),
        source,
    })?;
    let path = directory.join("linguae.pt");
    let stale = std::fs::metadata(&path)
        .map(|meta| meta.len() != EMBEDDED_PT.len() as u64)
        .unwrap_or(true);
    if stale {
        std::fs::write(&path, EMBEDDED_PT).map_err(|source| Error::Read {
            path: path.clone(),
            source,
        })?;
    }
    Ok(path)
}

/// Everything inference needs, unpacked from a `.pt` archive.
pub struct PtArtifact {
    pub config: Config,
    pub vocabulary: HashMap<char, u32>,
    pub labels: Vec<String>,
    pub var_builder: VarBuilder<'static>,
}

/// Open a `.pt` file and extract config, vocabulary, labels and weights.
pub fn load(path: &Path, device: &Device) -> Result<PtArtifact> {
    let tensors = candle_core::pickle::read_all_with_key(path, Some("state_dict"))
        .map_err(|source| Error::InvalidArtifact(format!("cannot read {path:?}: {source}")))?
        .into_iter()
        .map(|(name, tensor)| {
            tensor
                .to_device(device)
                .map(|tensor| (name, tensor))
                .map_err(Error::from)
        })
        .collect::<Result<HashMap<_, _>>>()?;

    let root = read_pickle_root(path)?;
    let entries = as_dict(&root).ok_or_else(|| {
        Error::InvalidArtifact(format!("{path:?}: top-level pickle object is not a dict"))
    })?;

    let config_obj = get(entries, "config")
        .ok_or_else(|| Error::InvalidArtifact(format!("{path:?}: missing 'config' key")))?;
    let config = parse_config(
        as_dict(config_obj)
            .ok_or_else(|| Error::InvalidArtifact(format!("{path:?}: 'config' is not a dict")))?,
    )?;
    config.validate()?;

    let vocabulary = parse_vocabulary(
        get(entries, "vocab")
            .ok_or_else(|| Error::InvalidArtifact(format!("{path:?}: missing 'vocab' key")))?,
    )?;

    let labels = parse_labels(
        get(entries, "labels")
            .ok_or_else(|| Error::InvalidArtifact(format!("{path:?}: missing 'labels' key")))?,
        config.num_classes,
    )?;

    if tensors.is_empty() {
        return Err(Error::InvalidArtifact(format!(
            "{path:?}: no tensors under 'state_dict'"
        )));
    }
    let var_builder = VarBuilder::from_tensors(tensors, DType::F32, device);

    Ok(PtArtifact {
        config,
        vocabulary,
        labels,
        var_builder,
    })
}

/// Read `*/data.pkl` from the archive and unpickle it into an `Object` tree.
fn read_pickle_root(path: &Path) -> Result<Object> {
    let file = std::fs::File::open(path).map_err(|source| Error::Read {
        path: path.to_path_buf(),
        source,
    })?;
    let mut archive = zip::ZipArchive::new(std::io::BufReader::new(file))
        .map_err(|source| Error::InvalidArtifact(format!("{path:?}: {source}")))?;

    let name = archive
        .file_names()
        .filter_map(std::result::Result::ok)
        .find(|name| name.ends_with("data.pkl"))
        .map(|name| name.into_owned())
        .ok_or_else(|| {
            Error::InvalidArtifact(format!("{path:?}: no data.pkl inside the archive"))
        })?;
    let mut entry = archive.by_name(&name).map_err(|source| {
        Error::InvalidArtifact(format!("{path:?}: cannot open {name}: {source}"))
    })?;
    let mut bytes = Vec::new();
    entry
        .read_to_end(&mut bytes)
        .map_err(|source| Error::Read {
            path: path.to_path_buf(),
            source,
        })?;

    let mut stack = Stack::empty();
    stack
        .read_loop(&mut BufReader::new(Cursor::new(bytes)))
        .map_err(|source| {
            Error::InvalidArtifact(format!("{path:?}: cannot unpickle {name}: {source}"))
        })?;
    stack.finalize().map_err(|source| {
        Error::InvalidArtifact(format!("{path:?}: cannot unpickle {name}: {source}"))
    })
}

fn as_dict(object: &Object) -> Option<&[(Object, Object)]> {
    match object {
        Object::Dict(entries) => Some(entries),
        _ => None,
    }
}

fn get<'a>(entries: &'a [(Object, Object)], key: &str) -> Option<&'a Object> {
    entries.iter().find_map(|(k, v)| match k {
        Object::Unicode(k) if k == key => Some(v),
        _ => None,
    })
}

fn as_i64(object: &Object) -> Option<i64> {
    match object {
        Object::Int(value) => Some(i64::from(*value)),
        Object::Long(value) => Some(*value),
        _ => None,
    }
}

fn as_usize(object: &Object) -> Option<usize> {
    as_i64(object).and_then(|value| usize::try_from(value).ok())
}

fn as_f64(object: &Object) -> Option<f64> {
    match object {
        Object::Float(value) => Some(*value),
        Object::Int(value) => Some(f64::from(*value)),
        Object::Long(value) => Some(*value as f64),
        _ => None,
    }
}

fn as_bool(object: &Object) -> Option<bool> {
    match object {
        Object::Bool(value) => Some(*value),
        _ => None,
    }
}

fn as_str(object: &Object) -> Option<&str> {
    match object {
        Object::Unicode(value) => Some(value),
        _ => None,
    }
}

fn as_list(object: &Object) -> Option<&[Object]> {
    match object {
        Object::List(items) => Some(items),
        Object::Tuple(items) => Some(items),
        _ => None,
    }
}

fn required_usize(entries: &[(Object, Object)], key: &str) -> Result<usize> {
    get(entries, key)
        .and_then(as_usize)
        .ok_or_else(|| Error::InvalidArtifact(format!("config.{key} is missing or not an int")))
}

fn optional_usize(entries: &[(Object, Object)], key: &str, default: usize) -> usize {
    get(entries, key).and_then(as_usize).unwrap_or(default)
}

fn optional_bool(entries: &[(Object, Object)], key: &str) -> bool {
    get(entries, key).and_then(as_bool).unwrap_or(false)
}

fn usize_list(object: Option<&Object>) -> Result<Vec<usize>> {
    let items = object
        .and_then(as_list)
        .ok_or_else(|| Error::InvalidArtifact("expected a list of ints".into()))?;
    items
        .iter()
        .map(|item| {
            as_usize(item).ok_or_else(|| Error::InvalidArtifact("expected a list of ints".into()))
        })
        .collect()
}

fn parse_config(entries: &[(Object, Object)]) -> Result<Config> {
    Ok(Config {
        embedding_dim: required_usize(entries, "embedding_dim")?,
        num_filters: usize_list(get(entries, "num_filters"))?,
        kernel_sizes: usize_list(get(entries, "kernel_sizes"))?,
        dropout: get(entries, "dropout").and_then(as_f64).unwrap_or(0.0) as f32,
        vocab_size: required_usize(entries, "vocab_size")?,
        num_classes: required_usize(entries, "num_classes")?,
        max_length: required_usize(entries, "max_length")?,
        padding_idx: get(entries, "padding_idx")
            .and_then(as_i64)
            .unwrap_or(PAD_ID as i64) as u32,
        unknown_idx: get(entries, "unknown_idx")
            .and_then(as_i64)
            .unwrap_or(UNK_ID as i64) as u32,
        lowercase: optional_bool(entries, "lowercase"),
        length_embedding: optional_bool(entries, "length_embedding"),
        length_embedding_dim: optional_usize(entries, "length_embedding_dim", 8),
        mean_pooling: optional_bool(entries, "mean_pooling"),
    })
}

fn parse_vocabulary(object: &Object) -> Result<HashMap<char, u32>> {
    let entries =
        as_dict(object).ok_or_else(|| Error::InvalidArtifact("'vocab' is not a dict".into()))?;
    let mut vocabulary = HashMap::with_capacity(entries.len());
    for (key, value) in entries {
        let Some(token) = as_str(key) else {
            continue;
        };
        // Multi-character keys are the `<pad>`/`<unk>` special tokens; only
        // single characters participate in encoding (same as artifact.rs).
        let mut chars = token.chars();
        let (Some(character), None) = (chars.next(), chars.next()) else {
            continue;
        };
        let Some(index) = as_i64(value) else {
            continue;
        };
        vocabulary.insert(character, index as u32);
    }
    Ok(vocabulary)
}

fn parse_labels(object: &Object, num_classes: usize) -> Result<Vec<String>> {
    let entries =
        as_dict(object).ok_or_else(|| Error::InvalidArtifact("'labels' is not a dict".into()))?;
    let mut labels: Vec<Option<String>> = vec![None; num_classes];
    for (key, value) in entries {
        let (Some(index), Some(label)) = (as_str(key), as_str(value)) else {
            continue;
        };
        let Ok(index) = index.parse::<usize>() else {
            continue;
        };
        if let Some(slot) = labels.get_mut(index) {
            *slot = Some(label.to_string());
        }
    }
    labels
        .into_iter()
        .enumerate()
        .map(|(index, label)| {
            label.ok_or_else(|| Error::InvalidArtifact(format!("labels is missing index {index}")))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn loads_the_bundled_pt_file() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("model/linguae.pt");
        let artifact = crate::Artifact::load(&path, "cpu").expect("bundled .pt loads");
        let prediction = artifact
            .predict_text(
                "Hello world, this is a longer English text to test language detection",
                3,
            )
            .expect("prediction succeeds");
        assert_eq!(prediction.language, "eng");
        assert!(prediction.confidence > 0.5);
    }

    #[test]
    fn embedded_path_materializes_the_bundled_model() {
        let path = embedded_path().expect("embedded model materializes");
        assert!(path.is_file());
        assert_eq!(path.extension().and_then(|e| e.to_str()), Some("pt"));
    }
}
