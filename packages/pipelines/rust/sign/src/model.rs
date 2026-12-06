//! Model persistence + prediction — the Rust counterpart of the Python
//! `train`/`test` stages.
//!
//! smartcore's RandomForest works on numeric class labels, so labels are
//! encoded to `u32` indices and the class table travels inside `model.json`
//! alongside the serde-serialised forest. `model.json` is the Rust-side
//! equivalent of `sign_model.pkl` — and unlike pickle it is portable.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use crate::data::schema::FEATURE_COUNT;
use rand::prelude::*;
use serde::{Deserialize, Serialize};
use smartcore::ensemble::random_forest_classifier::{
    RandomForestClassifier, RandomForestClassifierParameters,
};
use smartcore::linalg::basic::matrix::DenseMatrix;

type Forest = RandomForestClassifier<f32, u32, DenseMatrix<f32>, Vec<u32>>;

/// On-disk model format.
#[derive(Serialize, Deserialize)]
pub struct ModelFile {
    pub classes: Vec<String>,
    pub n_features: usize,
    pub forest: Forest,
}

impl ModelFile {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let text = fs::read_to_string(path).map_err(|e| e.to_string())?;
        serde_json::from_str(&text).map_err(|e| format!("invalid model.json: {e}"))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let text = serde_json::to_string(self).map_err(|e| e.to_string())?;
        fs::write(path, text).map_err(|e| e.to_string())
    }

    /// Predict the label for one feature vector.
    pub fn predict(&self, features: &[f32]) -> Result<String, String> {
        let rows = vec![features.to_vec()];
        let x = DenseMatrix::from_2d_vec(&rows).map_err(|e| e.to_string())?;
        let y = self.forest.predict(&x).map_err(|e| e.to_string())?;
        let idx = *y.first().ok_or("empty prediction")? as usize;
        self.classes
            .get(idx)
            .cloned()
            .ok_or_else(|| format!("class index {idx} out of range"))
    }
}

/// Train a RandomForest on `(features, label)` rows.
///
/// Performs a stratified `test_size` split (per-class shuffle, seeded)
/// and returns the fitted model plus hold-out accuracy.
pub fn train(
    samples: &[(Vec<f32>, String)],
    n_trees: u16,
    test_size: f64,
    seed: u64,
) -> Result<(ModelFile, f64), String> {
    // Encode labels → u32 class indices (sorted for determinism).
    let mut classes: Vec<String> = samples.iter().map(|(_, l)| l.clone()).collect();
    classes.sort();
    classes.dedup();
    let class_map: HashMap<&str, u32> = classes
        .iter()
        .enumerate()
        .map(|(i, c)| (c.as_str(), i as u32))
        .collect();
    let enc: Vec<(Vec<f32>, u32)> = samples
        .iter()
        .map(|(f, l)| (f.clone(), class_map[l.as_str()]))
        .collect();

    // Stratified split: shuffle indices within each class.
    let mut by_class: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, (_, y)) in enc.iter().enumerate() {
        by_class.entry(*y).or_default().push(i);
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(seed);
    let mut train_idx = Vec::new();
    let mut test_idx = Vec::new();
    for idxs in by_class.values_mut() {
        idxs.shuffle(&mut rng);
        let n_test = ((idxs.len() as f64) * test_size).round().max(1.0) as usize;
        let (test, train) = idxs.split_at(n_test.min(idxs.len() - 1));
        test_idx.extend_from_slice(test);
        train_idx.extend_from_slice(train);
    }

    let make_xy = |idxs: &[usize]| -> (DenseMatrix<f32>, Vec<u32>) {
        let rows: Vec<Vec<f32>> = idxs.iter().map(|&i| enc[i].0.clone()).collect();
        let x = DenseMatrix::from_2d_vec(&rows).expect("dense matrix");
        let y = idxs.iter().map(|&i| enc[i].1).collect();
        (x, y)
    };
    let (x_train, y_train) = make_xy(&train_idx);
    let (x_test, y_test) = make_xy(&test_idx);

    // Consider all features at each split — the dataset is small (126
    // features) and dense, so the sqrt(p) default costs accuracy for
    // no meaningful decorrelation benefit.
    let params = RandomForestClassifierParameters::default()
        .with_n_trees(n_trees)
        .with_m(FEATURE_COUNT)
        .with_seed(seed);
    let forest = RandomForestClassifier::fit(&x_train, &y_train, params)
        .map_err(|e| format!("fit failed: {e}"))?;

    let y_hat = forest.predict(&x_test).map_err(|e| e.to_string())?;
    let correct = y_hat
        .iter()
        .zip(y_test.iter())
        .filter(|(a, b)| a == b)
        .count();
    let accuracy = correct as f64 / y_test.len().max(1) as f64;

    Ok((
        ModelFile {
            classes,
            n_features: FEATURE_COUNT,
            forest,
        },
        accuracy,
    ))
}
