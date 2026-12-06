//! Feature-layout constants for the landmark dataset.
//!
//! Each sample is `FEATURE_COUNT` floats followed by one label column:
//! 21 MediaPipe hand landmarks × 3 wrist-normalised coordinates, then
//! 21 hand connections × 3 bone vectors.

use crate::data::labels::LABELS;

/// MediaPipe hand landmarks per frame.
pub const N_LANDMARKS: usize = 21;
/// Edges in the MediaPipe hand skeleton.
pub const N_CONNECTIONS: usize = 21;
/// Floats per sample: 21×3 landmark coords + 21×3 bone vectors.
pub const FEATURE_COUNT: usize = N_LANDMARKS * 3 + N_CONNECTIONS * 3;
/// Number of label classes.
pub const LABEL_COUNT: usize = LABELS.len();
