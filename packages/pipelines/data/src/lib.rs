//! Data preparation for the Linguae language detector.
//!
//! The crate converts the raw WiLI-2018 split files and the Tatoeba TSV into
//! the CSV layout consumed by training, and extracts a per-language word
//! dataset from WiLI for short-string detection.

pub mod error;
pub mod io;
pub mod paths;
pub mod stats;
pub mod tatoeba;
pub mod wili;
pub mod words;

pub use error::{Error, Result};
pub use io::{FileSummary, file_sha256};
pub use paths::{Layout, expand_tilde, find_data_root};
pub use stats::{LengthHistogram, LengthStats};
pub use tatoeba::{TatoebaOptions, TatoebaReport, convert as convert_tatoeba};
pub use wili::{WiliOptions, WiliReport, convert as convert_wili};
pub use words::{DEFAULT_MAX_WORDS, WordOptions, WordReport, extract as extract_words, tokenize};
