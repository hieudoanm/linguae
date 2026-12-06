//! ASL alphabet labels — the 24 static fingerspelling letters.
//!
//! `J` and `Z` are dynamic signs (motion is the signal) and are excluded.

/// The 24 static ASL letters, in dataset order: A–I, K–Y.
pub const LABELS: [&str; 24] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y",
];
