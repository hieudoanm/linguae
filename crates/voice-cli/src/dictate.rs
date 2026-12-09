//! `voice dictate` — record the microphone and transcribe locally —
//! and `voice tui` — the interactive terminal interface. Both run on
//! `voice-dictate`; transcription is in-process whisper.cpp via
//! `voice-whisper`.

use std::io::IsTerminal;
use std::path::PathBuf;
use std::time::Duration;

use clap::{ArgGroup, CommandFactory, Parser, error::ErrorKind};
use dictate::{audio, store};

#[derive(Parser)]
#[command(
    name = "voice",
    bin_name = "voice dictate",
    version,
    about = "Record the microphone and transcribe it locally",
    group = ArgGroup::new("mode").args(["seconds", "until_enter"]).multiple(false)
)]
struct DictateArgs {
    /// Record for N seconds, then transcribe.
    #[arg(long, value_name = "N", value_parser = clap::value_parser!(u64).range(1..))]
    seconds: Option<u64>,

    /// Record until Enter is pressed (default when stdin is a terminal).
    #[arg(long)]
    until_enter: bool,

    /// Model name (tiny, base, small, turbo, ...) or path to a .bin file.
    /// Defaults to the TUI setting, then 'base'.
    #[arg(short = 'm', long, value_name = "MODEL")]
    model: Option<String>,

    /// Spoken language code or 'auto'. Defaults to the TUI setting.
    #[arg(short = 'l', long, value_name = "LANG")]
    language: Option<String>,

    /// Translate recognized speech to English.
    #[arg(long)]
    translate: bool,

    /// Capture device (macOS: :default; Linux: default; Windows: audio=<device>).
    #[arg(short = 'i', long, value_name = "DEVICE")]
    input: Option<String>,

    /// Write the transcript to PATH instead of stdout.
    #[arg(short = 'o', long, value_name = "PATH")]
    output: Option<PathBuf>,
}

/// Entry point called from `main` when argv[1] == "dictate".
pub fn run(argv: &[String]) -> i32 {
    let args: Vec<String> = argv
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, s)| s.clone())
        .collect();
    let args = match DictateArgs::try_parse_from(&args) {
        Ok(a) => a,
        Err(e) => {
            let _ = e.print();
            return e.exit_code();
        }
    };
    if args.seconds == Some(0) {
        DictateArgs::command()
            .error(ErrorKind::ValueValidation, "--seconds must be >= 1")
            .print()
            .ok();
        return 2;
    }
    match real_main(&args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

/// Entry point for `voice tui`.
pub fn run_tui() -> i32 {
    match dictate_tui::run() {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("tui: {e}");
            1
        }
    }
}

fn setting(key: &str) -> Option<String> {
    store::Db::open_default()
        .ok()
        .and_then(|db| db.setting_get(key).ok().flatten())
}

fn real_main(args: &DictateArgs) -> Result<(), String> {
    let model = args
        .model
        .clone()
        .or_else(|| setting("model"))
        .unwrap_or_else(|| "base".into());
    let language = args
        .language
        .clone()
        .or_else(|| setting("language"))
        .unwrap_or_else(|| "auto".into());
    whisper::validate_language(&language)?;

    let prompt = store::Db::open_default()
        .ok()
        .and_then(|db| db.dict_list().ok())
        .and_then(|words| dictate::dictionary_prompt(&words));
    let opts = dictate::Options {
        model: &model,
        language: &language,
        translate: args.translate || setting("translate").as_deref() == Some("1"),
        threads: 0,
        quiet: false,
        prompt,
    };

    let interactive =
        args.until_enter || (args.seconds.is_none() && std::io::stdin().is_terminal());
    let text = if interactive {
        dictate_until_enter(args.input.as_deref(), &opts)?
    } else {
        let seconds = args.seconds.unwrap_or(10);
        dictate::dictate(args.input.as_deref(), Duration::from_secs(seconds), &opts)?
    };

    match &args.output {
        Some(path) => {
            std::fs::write(path, format!("{text}\n"))
                .map_err(|e| format!("cannot write {}: {e}", path.display()))?;
            eprintln!("wrote {}", path.display());
        }
        None => println!("{text}"),
    }
    Ok(())
}

/// Records until the user presses Enter, then stops and transcribes.
fn dictate_until_enter(input: Option<&str>, opts: &dictate::Options<'_>) -> Result<String, String> {
    let wav = std::env::temp_dir().join(format!(
        "voice-dictate-cli-{}-{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let recorder = audio::Recorder::start(&wav, input)?;
    eprintln!("Recording… press Enter to stop.");
    let mut line = String::new();
    let read = std::io::stdin().read_line(&mut line);
    let text = match recorder.stop() {
        Ok(wav) => dictate::transcribe_dictation(&wav, opts),
        Err(e) => Err(e),
    };
    let _ = read;
    let _ = std::fs::remove_file(&wav);
    text
}
