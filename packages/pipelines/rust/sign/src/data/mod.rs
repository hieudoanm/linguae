//! Shared ASL landmark dataset contract.
//!
//! Mirrors `signers_pipeline.data` in `src/signers_pipeline/data` — same
//! labels, same feature layout, same CSV shape. Keep the two
//! implementations in sync.

pub mod dataset;
pub mod labels;
pub mod schema;
