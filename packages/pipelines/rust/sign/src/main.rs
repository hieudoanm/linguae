//! signers — Rust twin of the `signers-pipeline` Python CLI.
//!
//! Subcommands map to the pipeline stages:
//!
//! | Python (`signers`)      | Rust (`signers-rs`)      | Notes                                  |
//! | ----------------------- | ------------------------ | -------------------------------------- |
//! | `extract` (MediaPipe)   | `features`               | raw 63-landmark rows → contract CSV;   |
//! |                         |                          | image→landmark detection stays Python  |
//! | `train`                 | `train`                  | smartcore RF → `model.json`            |
//! | `test` (webcam)         | `infer`                  | batch prediction; webcam stays Python  |
//! | `convert` (pkl→onnx)    | —                        | `model.json` is already portable;      |
//! |                         |                          | ONNX export stays on the Python path   |

use std::path::PathBuf;
use std::process::ExitCode;

use signers_pipeline::data::schema::{FEATURE_COUNT, N_LANDMARKS};
use signers_pipeline::features::extract_features;
use signers_pipeline::model::{ModelFile, train};

const RAW_FEATURES: usize = N_LANDMARKS * 3; // 63 raw landmark floats

fn usage() -> ! {
    eprintln!(
        "usage: signers-rs <stage> [options]\n\
         \n\
         stages:\n\
         \x20 features --input raw.csv --output landmarks.csv   raw 63-landmark rows → contract CSV\n\
         \x20 train     --csv landmarks.csv --output model.json [--test-size 0.2] [--seed 42] [--n-trees 200]\n\
         \x20 infer     --model model.json --csv rows.csv [--raw]   predict labels (accuracy if labels present)"
    );
    std::process::exit(2);
}

fn arg_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .cloned()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn parse_f64(args: &[String], flag: &str, default: f64) -> f64 {
    arg_value(args, flag)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn parse_u64(args: &[String], flag: &str, default: u64) -> u64 {
    arg_value(args, flag)
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Parse a CSV of feature rows. With `raw`, each row holds 63 landmark
/// floats plus a label and is transformed through `extract_features`;
/// otherwise the file must follow the `signers_pipeline.data` contract (`load_csv`
/// validates labels and skips the header row).
fn load_samples(path: &PathBuf, raw: bool) -> Result<Vec<(Vec<f32>, String)>, String> {
    if !raw {
        return signers_pipeline::data::dataset::load_csv(path)
            .map(|samples| samples.into_iter().map(|s| (s.features, s.label)).collect())
            .map_err(|e| format!("{path:?}: {e}"));
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("{path:?}: {e}"))?;
    let mut samples = Vec::new();
    for (row_no, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split(',').collect();
        if cols.len() != RAW_FEATURES + 1 {
            // Tolerate a single header row.
            if samples.is_empty() && row_no == 0 {
                continue;
            }
            return Err(format!(
                "{path:?}:{}: expected {} columns, got {}",
                row_no + 1,
                RAW_FEATURES + 1,
                cols.len()
            ));
        }
        let floats: Result<Vec<f32>, _> = cols[..RAW_FEATURES]
            .iter()
            .map(|c| c.trim().parse())
            .collect();
        let floats = match floats {
            Ok(v) => v,
            Err(_) if samples.is_empty() => continue, // header row
            Err(e) => return Err(format!("{path:?}:{}: bad float: {e}", row_no + 1)),
        };
        let label = cols[RAW_FEATURES].trim().to_string();
        let landmarks: Vec<_> = floats
            .as_chunks::<3>()
            .0
            .iter()
            .map(|c| (c[0], c[1], c[2]))
            .collect();
        samples.push((extract_features(&landmarks)?, label));
    }
    Ok(samples)
}

fn write_contract_csv(path: &PathBuf, samples: &[(Vec<f32>, String)]) -> Result<(), String> {
    use std::fmt::Write as _;
    let mut out = String::new();
    for i in 0..FEATURE_COUNT {
        let _ = write!(out, "f{i},");
    }
    out.push_str("label\n");
    for (features, label) in samples {
        for v in features {
            let _ = write!(out, "{v},");
        }
        let _ = writeln!(out, "{label}");
    }
    std::fs::write(path, out).map_err(|e| format!("{path:?}: {e}"))
}

fn run() -> Result<(), String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let Some(stage) = args.first() else { usage() };
    let rest = &args[1..];

    match stage.as_str() {
        "features" => {
            let input =
                PathBuf::from(arg_value(rest, "--input").ok_or("features: --input required")?);
            let output = PathBuf::from(
                arg_value(rest, "--output").unwrap_or_else(|| "landmarks.csv".into()),
            );
            let samples = load_samples(&input, true)?;
            write_contract_csv(&output, &samples)?;
            println!("wrote {} rows -> {output:?}", samples.len());
        }
        "train" => {
            let csv = PathBuf::from(arg_value(rest, "--csv").ok_or("train: --csv required")?);
            let output =
                PathBuf::from(arg_value(rest, "--output").unwrap_or_else(|| "model.json".into()));
            let samples = load_samples(&csv, false)?;
            let (model, acc) = train(
                &samples,
                parse_u64(rest, "--n-trees", 200) as u16,
                parse_f64(rest, "--test-size", 0.2),
                parse_u64(rest, "--seed", 42),
            )?;
            model.save(&output)?;
            println!("accuracy: {:.2}%", acc * 100.0);
            println!(
                "model saved -> {output:?} ({} classes)",
                model.classes.len()
            );
        }
        "infer" => {
            let model_path =
                PathBuf::from(arg_value(rest, "--model").ok_or("infer: --model required")?);
            let csv = PathBuf::from(arg_value(rest, "--csv").ok_or("infer: --csv required")?);
            let model = ModelFile::load(&model_path)?;
            let raw = has_flag(rest, "--raw");
            let samples = load_samples(&csv, raw)?;
            let mut correct = 0usize;
            for (i, (features, label)) in samples.iter().enumerate() {
                let pred = model.predict(features)?;
                let mark = if pred == *label {
                    correct += 1;
                    "ok"
                } else {
                    "MISS"
                };
                println!("{i:>4}  true={label:<3} pred={pred:<3} {mark}");
            }
            if !samples.is_empty() {
                println!(
                    "accuracy: {:.2}% ({correct}/{})",
                    correct as f64 / samples.len() as f64 * 100.0,
                    samples.len()
                );
            }
        }
        other => {
            eprintln!("unknown stage: {other}");
            usage();
        }
    }
    Ok(())
}

fn main() -> ExitCode {
    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}
