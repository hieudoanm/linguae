//! CSV loading for the landmark dataset.
//!
//! One row per image: `FEATURE_COUNT` feature columns followed by the
//! label column. Standard library only — the contract crate stays
//! dependency-free.

use std::fs;
use std::io;
use std::path::Path;

use crate::data::labels::LABELS;
use crate::data::schema::FEATURE_COUNT;

/// One extracted sign sample.
#[derive(Debug, Clone, PartialEq)]
pub struct LandmarkSample {
    pub features: Vec<f32>,
    pub label: String,
}

/// Load a `landmarks.csv` file into samples.
///
/// Returns an error on rows whose column count or feature values are
/// invalid.
pub fn load_csv(path: impl AsRef<Path>) -> io::Result<Vec<LandmarkSample>> {
    let text = fs::read_to_string(path)?;
    let mut samples = Vec::new();
    for (row_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() != FEATURE_COUNT + 1 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "row {}: expected {} columns (features + label), got {}",
                    row_no + 1,
                    FEATURE_COUNT + 1,
                    cols.len()
                ),
            ));
        }
        let mut features = Vec::with_capacity(FEATURE_COUNT);
        for col in &cols[..FEATURE_COUNT] {
            features.push(col.trim().parse::<f32>().map_err(|_| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("row {}: invalid feature value {col:?}", row_no + 1),
                )
            })?);
        }
        let label = cols[FEATURE_COUNT].trim().to_string();
        if !LABELS.contains(&label.as_str()) {
            if samples.is_empty() {
                continue; // header row ("0,…,126" or "f0,…,label")
            }
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("row {}: unknown label {label:?}", row_no + 1),
            ));
        }
        samples.push(LandmarkSample { features, label });
    }
    Ok(samples)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    #[test]
    fn parses_features_and_label() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        let row = vec!["0.5".to_string(); FEATURE_COUNT]
            .into_iter()
            .chain(["A".to_string()])
            .collect::<Vec<_>>()
            .join(",");
        writeln!(f, "{row}").unwrap();
        let samples = load_csv(f.path()).unwrap();
        assert_eq!(samples.len(), 1);
        assert_eq!(samples[0].label, "A");
        assert_eq!(samples[0].features.len(), FEATURE_COUNT);
    }

    #[test]
    fn rejects_wrong_column_count() {
        let mut f = tempfile::NamedTempFile::new().unwrap();
        writeln!(f, "1,2,3").unwrap();
        assert!(load_csv(f.path()).is_err());
    }
}
