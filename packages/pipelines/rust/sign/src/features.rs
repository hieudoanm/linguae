//! Feature extraction — Rust port of `signers_pipeline.features`.
//!
//! Identical transform to the Python side: mirror X, express each of the
//! 21 landmarks relative to the wrist and divide by the wrist→middle-MCP
//! distance, then append the 21 hand-connection bone vectors. Output is
//! `crate::data::schema::FEATURE_COUNT` (126) floats.

use crate::data::schema::{FEATURE_COUNT, N_CONNECTIONS, N_LANDMARKS};

/// A landmark as `(x, y, z)` — matches MediaPipe's normalized coords.
pub type Landmark = (f32, f32, f32);

/// MediaPipe's 21-edge hand skeleton, in the same pinned order as the
/// Python `features::HAND_CONNECTIONS` (mediapipe 0.10.x frozenset order —
/// required for compatibility with the existing `landmarks.csv`).
pub const HAND_CONNECTIONS: [(usize, usize); N_CONNECTIONS] = [
    (3, 4),
    (0, 5),
    (17, 18),
    (0, 17),
    (13, 14),
    (13, 17),
    (18, 19),
    (5, 6),
    (5, 9),
    (14, 15),
    (0, 1),
    (9, 10),
    (1, 2),
    (9, 13),
    (10, 11),
    (19, 20),
    (6, 7),
    (15, 16),
    (2, 3),
    (11, 12),
    (7, 8),
];

fn distance(a: Landmark, b: Landmark) -> f32 {
    ((a.0 - b.0).powi(2) + (a.1 - b.1).powi(2) + (a.2 - b.2).powi(2)).sqrt()
}

/// Convert 21 hand landmarks into the 126-float feature vector.
///
/// Returns an error on the wrong landmark count or a degenerate hand
/// (wrist and middle-MCP at the same position).
pub fn extract_features(landmarks: &[Landmark]) -> Result<Vec<f32>, String> {
    if landmarks.len() != N_LANDMARKS {
        return Err(format!(
            "expected {N_LANDMARKS} landmarks, got {}",
            landmarks.len()
        ));
    }

    // Mirror X so the features match a webcam preview.
    let mirrored: Vec<Landmark> = landmarks.iter().map(|l| (1.0 - l.0, l.1, l.2)).collect();

    let wrist = mirrored[0];
    let scale = distance(mirrored[0], mirrored[9]);
    if scale == 0.0 {
        return Err("degenerate hand: wrist and middle-MCP coincide".into());
    }

    let mut features = Vec::with_capacity(FEATURE_COUNT);
    for lm in &mirrored {
        features.extend_from_slice(&[
            (lm.0 - wrist.0) / scale,
            (lm.1 - wrist.1) / scale,
            (lm.2 - wrist.2) / scale,
        ]);
    }
    for &(a, b) in &HAND_CONNECTIONS {
        let (la, lb) = (mirrored[a], mirrored[b]);
        features.extend_from_slice(&[lb.0 - la.0, lb.1 - la.1, lb.2 - la.2]);
    }
    debug_assert_eq!(features.len(), FEATURE_COUNT);
    Ok(features)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hand() -> Vec<Landmark> {
        // Plausible hand: wrist low, fingers extending +y.
        let mut pts = vec![(0.5f32, 0.8f32, 0.0f32)];
        for i in 1..5 {
            pts.push((
                0.4 - i as f32 * 0.05,
                0.75 - i as f32 * 0.05,
                0.02 * i as f32,
            ));
        }
        for (k, base) in [5usize, 9, 13, 17].iter().enumerate() {
            let x = 0.5 + (*base - 5) as f32 * 0.04;
            pts.push((x, 0.7, 0.0));
            pts.push((x, 0.6 - k as f32 * 0.05, 0.01));
            pts.push((x, 0.5 - k as f32 * 0.05, 0.02));
            pts.push((x, 0.4 - k as f32 * 0.05, 0.03));
        }
        pts.truncate(N_LANDMARKS);
        pts
    }

    #[test]
    fn feature_count_and_layout() {
        let feats = extract_features(&hand()).unwrap();
        assert_eq!(feats.len(), FEATURE_COUNT);
        assert_eq!(feats.len(), 126);
        // Wrist maps to the origin of the normalised block.
        assert!((feats[0]).abs() < 1e-6);
        assert!((feats[1]).abs() < 1e-6);
        assert!((feats[2]).abs() < 1e-6);
    }

    #[test]
    fn scale_and_translation_invariance() {
        let h = hand();
        let f1 = extract_features(&h).unwrap();
        let scaled: Vec<Landmark> = h
            .iter()
            .map(|l| (l.0 * 2.0 + 0.1, l.1 * 2.0 - 0.3, l.2 * 2.0))
            .collect();
        let f2 = extract_features(&scaled).unwrap();
        for i in 0..63 {
            assert!((f2[i] - f1[i]).abs() < 1e-4, "feature {i} diverged");
        }
        for i in 63..FEATURE_COUNT {
            assert!((f2[i] - f1[i] * 2.0).abs() < 1e-3, "bone {i} diverged");
        }
    }

    #[test]
    fn rejects_wrong_count() {
        assert!(extract_features(&hand()[..20]).is_err());
    }
}
