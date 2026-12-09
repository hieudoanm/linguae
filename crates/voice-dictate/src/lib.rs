//! Local dictation: microphone capture, whisper.cpp transcription via
//! `voice-whisper`, and SQLite persistence for history, dictionary, and
//! settings. Everything stays on-device; the only network operation is the
//! model download inside `models::model_path`.

pub mod audio;
pub mod store;

use std::path::{Path, PathBuf};
use std::time::Duration;

use whisper::TranscribeOptions as WhisperOptions;

/// Parameters for one transcription run.
pub struct Options<'a> {
    /// Model name (`base`, `large-v3-turbo`, …) or a path to a `.bin` file.
    pub model: &'a str,
    /// Whisper language code or `"auto"`.
    pub language: &'a str,
    /// Translate recognized speech to English.
    pub translate: bool,
    /// Decoder threads; `0` lets whisper.cpp pick.
    pub threads: usize,
    /// Suppress whisper.cpp progress output (required inside the TUI).
    pub quiet: bool,
    /// Vocabulary prompt built from the dictionary (see [`dictionary_prompt`]).
    pub prompt: Option<String>,
}

impl<'a> Options<'a> {
    pub fn new(model: &'a str) -> Self {
        Self {
            model,
            language: "auto",
            translate: false,
            threads: 0,
            quiet: false,
            prompt: None,
        }
    }
}

/// Transcribes an existing 16 kHz mono WAV at `wav`.
pub fn transcribe_wav(wav: &Path, opts: &Options<'_>) -> Result<String, String> {
    whisper::validate_language(opts.language)?;
    let model = models::model_path(opts.model)?;
    let transcript = whisper::transcribe(
        wav,
        &model,
        opts.language,
        &WhisperOptions {
            threads: opts.threads,
            initial_prompt: opts.prompt.clone(),
            translate: opts.translate,
            quiet: opts.quiet,
        },
    )?;
    Ok(transcript
        .segments
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ")
        .trim()
        .to_owned())
}

/// Extracts the audio of any media file `input` to 16 kHz mono WAV and
/// transcribes it. Temporary files are removed afterwards.
pub fn transcribe_file(input: &Path, opts: &Options<'_>) -> Result<String, String> {
    if !input.is_file() {
        return Err(format!("media file not found: {}", input.display()));
    }
    let work = temp_work_dir("dictate-file")?;
    let result = (|| {
        let wav = work.join("audio.wav");
        ffmpeg::extract_audio(input, &wav)?;
        transcribe_wav(&wav, opts)
    })();
    let _ = std::fs::remove_dir_all(&work);
    result
}

/// Records `input_device` for `duration` seconds, transcribes, and stores the
/// result in history as a dictation.
pub fn dictate(
    input_device: Option<&str>,
    duration: Duration,
    opts: &Options<'_>,
) -> Result<String, String> {
    let wav = temp_wav_path("dictate-recording");
    let result = (|| {
        audio::record(&wav, input_device, duration)?;
        let text = transcribe_wav(&wav, opts)?;
        save_history(&text, "mic", opts.model, opts.language);
        Ok(text)
    })();
    let _ = std::fs::remove_file(&wav);
    result
}

/// Transcribes a finished microphone recording (e.g. from
/// [`audio::Recorder::stop`]) and stores it in history as a dictation.
pub fn transcribe_dictation(wav: &Path, opts: &Options<'_>) -> Result<String, String> {
    let text = transcribe_wav(wav, opts)?;
    save_history(&text, "mic", opts.model, opts.language);
    Ok(text)
}

/// Transcribes a media file and stores it in history.
pub fn transcribe_file_to_history(input: &Path, opts: &Options<'_>) -> Result<String, String> {
    let text = transcribe_file(input, opts)?;
    save_history(&text, "file", opts.model, opts.language);
    Ok(text)
}

/// Best-effort history write: an unwritable database must not fail a
/// transcription the user already paid for in recording time.
pub fn save_history(text: &str, source: &str, model: &str, language: &str) {
    if let Ok(db) = store::Db::open_default() {
        if let Err(e) = db.add_history(
            text,
            source,
            model,
            if language == "auto" {
                None
            } else {
                Some(language)
            },
        ) {
            eprintln!("warning: could not save history: {e}");
        }
    }
}

/// Builds whisper's initial-prompt string from dictionary entries, capped at
/// whisper's practical prompt budget.
pub fn dictionary_prompt(words: &[String]) -> Option<String> {
    let mut prompt = String::new();
    for word in words {
        let separator = if prompt.is_empty() { "" } else { ", " };
        if prompt.len() + separator.len() + word.len() > 1024 {
            break;
        }
        prompt.push_str(separator);
        prompt.push_str(word);
    }
    (!prompt.is_empty()).then_some(prompt)
}

/// Model names known to whisper.cpp (see `voice-models`).
pub fn known_models() -> &'static [&'static str] {
    models::KNOWN_MODELS
}

/// Resolves `model` to a local `.bin` path, downloading it on first use.
pub fn download_model(model: &str) -> Result<PathBuf, String> {
    models::model_path(model)
}

/// Whether `model` resolves to an existing local file without downloading.
pub fn model_installed(model: &str) -> bool {
    let path = Path::new(model);
    if path.is_file() {
        return true;
    }
    if model.ends_with(".bin") || model.contains('/') || model.contains('\\') {
        return false;
    }
    let name = models::normalize_model_name(model);
    let dir = std::env::var_os("VOICE_MODEL_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| models::cache_dir().join("models"));
    dir.join(format!("ggml-{name}.bin")).is_file()
}

fn temp_work_dir(prefix: &str) -> Result<PathBuf, String> {
    let dir = std::env::temp_dir().join(format!(
        "voice-{prefix}-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    std::fs::create_dir_all(&dir).map_err(|e| format!("creating {}: {e}", dir.display()))?;
    Ok(dir)
}

fn temp_wav_path(prefix: &str) -> PathBuf {
    std::env::temp_dir().join(format!(
        "voice-{prefix}-{}-{}.wav",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dictionary_prompt_caps_at_prompt_budget() {
        let words: Vec<String> = (0..200).map(|i| format!("word{i}")).collect();
        let prompt = dictionary_prompt(&words).unwrap();
        assert!(prompt.len() <= 1024);
        assert!(prompt.contains("word0"));
        assert!(dictionary_prompt(&[]).is_none());
    }

    #[test]
    fn options_default_to_auto_language() {
        let opts = Options::new("base");
        assert_eq!(opts.language, "auto");
        assert!(!opts.translate);
    }
}
