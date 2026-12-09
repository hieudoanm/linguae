//! Command-line interface for the Voice language detector.

mod dictate;
mod mcp;
mod mcp_http;
mod serve;
mod transcribe;

use std::io::{IsTerminal, Read};
use std::path::PathBuf;

use clap::{CommandFactory, Parser};
use serde::Serialize;
use voice_core::{Artifact, Prediction};

#[derive(Debug, Parser)]
#[command(
    name = "voice",
    version,
    about = "Detect the language of text with the Voice character-level model.",
    long_about = None
)]
struct Cli {
    /// Text to classify. Reads stdin when omitted.
    #[arg(value_name = "TEXT")]
    text: Option<String>,

    /// Classify each non-empty line of a UTF-8 file.
    #[arg(short = 'f', long = "file", value_name = "PATH")]
    input_file: Option<PathBuf>,

    /// Artifact .pt file or directory (default: packages/pipelines/rust/written/artifacts/models/voice.pt, then packages/pipelines/rust/written/artifacts/voice).
    #[arg(
        short = 'a',
        long = "artifact",
        value_name = "PATH",
        env = "VOICE_ARTIFACT_DIR"
    )]
    artifact: Option<PathBuf>,

    /// Device for inference: cpu, cuda or metal (mps is an alias for metal).
    #[arg(long, default_value = "cpu", value_name = "TEXT")]
    device: String,

    /// Alternatives included in JSON output.
    #[arg(
        short = 'k',
        long = "top-k",
        default_value_t = 3,
        value_parser = clap::value_parser!(u16).range(1..=20),
        value_name = "INT"
    )]
    top_k: u16,

    /// Print the confidence score after the language code.
    #[arg(short = 'c', long = "confidence")]
    confidence: bool,

    /// Emit JSON Lines instead of plain text.
    #[arg(long = "json")]
    json: bool,
}

/// Extract `--http <addr>`/`--http=<addr>` and `--token <t>`/`--token=<t>`
/// from the arguments following `mcp`.
fn mcp_flag_args(args: impl Iterator<Item = String>) -> (Option<String>, Option<String>) {
    let mut http = None;
    let mut token = None;
    let mut args = args.peekable();
    while let Some(arg) = args.next() {
        if arg == "--http" {
            http = args.next();
        } else if let Some(value) = arg.strip_prefix("--http=") {
            http = Some(value.to_string());
        } else if arg == "--token" {
            token = args.next();
        } else if let Some(value) = arg.strip_prefix("--token=") {
            token = Some(value.to_string());
        }
    }
    (http, token)
}

/// Arguments for `voice serve` — an HTTP detection API.
#[derive(Debug, Parser)]
struct ServeArgs {
    /// Address to bind, e.g. 127.0.0.1:8080.
    #[arg(long, default_value = "127.0.0.1:8080")]
    addr: String,

    /// Bearer token required on every request (or VOICE_SERVE_TOKEN).
    #[arg(long)]
    token: Option<String>,

    /// Artifact .pt file or directory.
    #[arg(
        short = 'a',
        long = "artifact",
        value_name = "PATH",
        env = "VOICE_ARTIFACT_DIR"
    )]
    artifact: Option<PathBuf>,

    /// Device for inference: cpu, cuda or metal (mps is an alias for metal).
    #[arg(long, default_value = "cpu", value_name = "TEXT")]
    device: String,

    /// Alternatives included in each response.
    #[arg(
        short = 'k',
        long = "top-k",
        default_value_t = 3,
        value_parser = clap::value_parser!(u16).range(1..=20),
        value_name = "INT"
    )]
    top_k: u16,
}

fn main() -> std::process::ExitCode {
    let argv: Vec<String> = std::env::args().collect();
    if argv.get(1).map(String::as_str) == Some("transcribe") {
        return std::process::ExitCode::from(transcribe::run(&argv) as u8);
    }
    if argv.get(1).map(String::as_str) == Some("dictate") {
        return std::process::ExitCode::from(dictate::run(&argv) as u8);
    }
    if argv.get(1).map(String::as_str) == Some("tui") {
        return std::process::ExitCode::from(dictate::run_tui() as u8);
    }
    if std::env::args().nth(1).as_deref() == Some("serve") {
        let args: Vec<String> = std::iter::once("voice".to_string())
            .chain(std::env::args().skip(2))
            .collect();
        let cli = match ServeArgs::try_parse_from(args) {
            Ok(cli) => cli,
            Err(error) => {
                eprintln!("serve: {error}");
                return std::process::ExitCode::from(2);
            }
        };
        return match run_serve(&cli) {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("serve: {error}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    if std::env::args().nth(1).as_deref() == Some("mcp") {
        let (http, token) = mcp_flag_args(std::env::args().skip(2));
        let result = match http {
            Some(addr) => mcp::run_http(
                &addr,
                token.or_else(|| std::env::var("MCP_AUTH_TOKEN").ok()),
            ),
            None => mcp::run(),
        };
        return match result {
            Ok(()) => std::process::ExitCode::SUCCESS,
            Err(error) => {
                eprintln!("mcp: {error}");
                std::process::ExitCode::FAILURE
            }
        };
    }
    let cli = Cli::parse();
    match run(&cli) {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("error: {}", error.message);
            std::process::ExitCode::from(error.code)
        }
    }
}

#[derive(Debug)]
struct CliError {
    message: String,
    code: u8,
}

impl CliError {
    fn usage(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 2,
        }
    }

    fn runtime(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            code: 1,
        }
    }
}

fn run_serve(cli: &ServeArgs) -> Result<(), String> {
    let artifact_dir =
        voice_core::resolve(cli.artifact.as_deref()).map_err(|error| error.to_string())?;
    let artifact = Artifact::load(&artifact_dir, &cli.device).map_err(|error| error.to_string())?;
    let token = cli
        .token
        .clone()
        .or_else(|| std::env::var("VOICE_SERVE_TOKEN").ok());
    serve::run(&cli.addr, token, std::sync::Arc::new(artifact), cli.top_k)
        .map_err(|error| error.to_string())
}

fn run(cli: &Cli) -> Result<(), CliError> {
    let (texts, is_batch) = gather_texts(cli)?;
    let artifact_dir = voice_core::resolve(cli.artifact.as_deref())
        .map_err(|error| CliError::runtime(error.to_string()))?;
    let artifact = Artifact::load(&artifact_dir, &cli.device)
        .map_err(|error| CliError::runtime(error.to_string()))?;

    let predictions = if is_batch {
        artifact
            .predict_batch(&texts, voice_core::DEFAULT_BATCH_SIZE)
            .map_err(|error| CliError::runtime(error.to_string()))?
    } else {
        vec![
            artifact
                .predict_text(&texts[0], usize::from(cli.top_k))
                .map_err(|error| CliError::runtime(error.to_string()))?,
        ]
    };

    for prediction in &predictions {
        if cli.json {
            println!("{}", json_line(prediction));
        } else if cli.confidence {
            println!("{}\t{:.4}", prediction.language, prediction.confidence);
        } else {
            println!("{}", prediction.language);
        }
    }

    Ok(())
}

fn gather_texts(cli: &Cli) -> Result<(Vec<String>, bool), CliError> {
    if cli.input_file.is_some() && cli.text.is_some() {
        return Err(CliError::usage("provide either TEXT or --file, not both"));
    }

    if let Some(path) = &cli.input_file {
        let content = std::fs::read_to_string(path).map_err(|error| {
            CliError::usage(format!("could not read {}: {error}", path.display()))
        })?;
        let lines: Vec<String> = content
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(str::to_string)
            .collect();
        if lines.is_empty() {
            return Err(CliError::usage(format!(
                "{} contains no non-empty lines",
                path.display()
            )));
        }
        return Ok((lines, true));
    }

    if let Some(text) = &cli.text {
        let stripped = text.trim();
        if stripped.is_empty() {
            return Err(CliError::usage("text is empty"));
        }
        return Ok((vec![stripped.to_string()], false));
    }

    if std::io::stdin().is_terminal() {
        Cli::command().print_help().ok();
        println!();
        std::process::exit(1);
    }

    let mut content = String::new();
    std::io::stdin()
        .read_to_string(&mut content)
        .map_err(|error| CliError::usage(format!("could not read stdin: {error}")))?;
    let stripped = content.trim();
    if stripped.is_empty() {
        return Err(CliError::usage("no input text received on stdin"));
    }
    Ok((vec![stripped.to_string()], false))
}

#[derive(Serialize)]
struct JsonAlternative<'a> {
    language: &'a str,
    score: f64,
}

#[derive(Serialize)]
struct JsonPrediction<'a> {
    text: &'a str,
    language: &'a str,
    confidence: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    top_k: Option<Vec<JsonAlternative<'a>>>,
}

fn json_line(prediction: &Prediction) -> String {
    let payload = JsonPrediction {
        text: &prediction.text,
        language: &prediction.language,
        confidence: round6(prediction.confidence),
        top_k: prediction.top_k.as_ref().map(|alternatives| {
            alternatives
                .iter()
                .map(|alternative| JsonAlternative {
                    language: &alternative.language,
                    score: round6(alternative.score),
                })
                .collect()
        }),
    };
    serde_json::to_string(&payload).expect("a prediction always serializes to JSON")
}

fn round6(value: f32) -> f64 {
    let value = f64::from(value);
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rounds_to_six_decimal_places() {
        assert_eq!(round6(0.951_234_6), 0.951235);
        assert_eq!(round6(0.95), 0.95);
    }
}
