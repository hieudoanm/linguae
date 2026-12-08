//! `linguae transcribe` — local transcription of video/audio files via
//! whisper.cpp (ported from the transcribers project).
//!
//! Pipeline: yt-dlp download for `--url` → ffprobe audio-stream check →
//! 16 kHz mono WAV extraction → in-process whisper transcription →
//! rendered txt/srt/vtt/json output. `--detect` additionally runs the
//! linguae language-identification model on the transcript text.

use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use clap::{error::ErrorKind, ArgGroup, CommandFactory, Parser};
use linguae_core::Artifact;
use whisper::{Format, TranscribeOptions};

#[derive(Parser)]
#[command(
    name = "linguae",
    bin_name = "linguae transcribe",
    version,
    about = "Extract transcripts from video and audio files locally",
    group = ArgGroup::new("input")
        .args(["file", "url"])
        .multiple(false)
)]
struct TranscribeArgs {
    /// Local video or audio file (mp4, mkv, mov, wav, mp3, ...).
    #[arg(long, value_name = "PATH")]
    file: Option<PathBuf>,

    /// http(s) URL — YouTube videos/shorts, Instagram reels, etc. —
    /// downloaded via yt-dlp first.
    #[arg(long, value_name = "URL")]
    url: Option<String>,

    /// Model name (tiny, base, small, medium, large, base.en, ...) or path
    /// to a .bin file. Missing models are downloaded automatically.
    #[arg(short = 'm', long, value_name = "MODEL", default_value = "base.en")]
    model: String,

    /// List known model names and exit.
    #[arg(long)]
    list_models: bool,

    /// Spoken language code or 'auto'.
    #[arg(short = 'l', long, value_name = "LANG", default_value = "auto")]
    language: String,

    /// Output format: txt, srt, vtt, json.
    #[arg(short = 'f', long, value_name = "FORMAT", default_value = "srt",
          value_parser = Format::parse)]
    format: Format,

    /// Write output to PATH instead of stdout; '-' means stdout. For
    /// srt/vtt/json the extension is appended unless PATH already ends with it.
    #[arg(short = 'o', long, value_name = "PATH")]
    output: Option<PathBuf>,

    /// Decoder threads. Default: auto (available parallelism, capped at 8).
    #[arg(short = 't', long, value_name = "N")]
    threads: Option<usize>,

    /// Start transcription at SEC seconds into the media.
    #[arg(long, value_name = "SEC", value_parser = parse_seconds)]
    start: Option<f64>,

    /// Transcribe at most SEC seconds.
    #[arg(long, value_name = "SEC", value_parser = parse_seconds)]
    duration: Option<f64>,

    /// Initial prompt to bias recognition (names, jargon, context).
    #[arg(long, value_name = "TEXT")]
    prompt: Option<String>,

    /// Translate speech to English.
    #[arg(long)]
    translate: bool,

    /// Keep the extracted 16 kHz WAV next to the output (or in the cwd).
    #[arg(long)]
    keep_audio: bool,

    /// Also write the audio track as wav, mp3 or m4a next to the transcript
    /// output (source sample rate kept).
    #[arg(short = 'a', long, value_name = "FORMAT",
          value_parser = ffmpeg::AudioFormat::parse)]
    audio: Option<ffmpeg::AudioFormat>,

    /// Only convert audio (--audio required); skips model download and
    /// transcription.
    #[arg(long)]
    audio_only: bool,

    /// Detect the transcript's language with the linguae identification
    /// model; prints `detected language: <code> (<confidence>)` to stderr.
    #[arg(long)]
    detect: bool,

    /// Device for --detect: cpu, metal, cuda, ...
    #[arg(long, value_name = "DEVICE", default_value = "cpu")]
    device: String,

    /// Path to the linguae language-identification artifact used by
    /// --detect (same resolution as the top-level CLI).
    #[arg(long, value_name = "PATH")]
    artifact: Option<PathBuf>,
}

pub(crate) fn parse_seconds(v: &str) -> Result<f64, String> {
    let s: f64 = v
        .parse()
        .map_err(|_| format!("'{v}' is not a number of seconds (e.g. 12.5)"))?;
    if !s.is_finite() || s < 0.0 {
        return Err(format!("'{v}' must be a non-negative number of seconds"));
    }
    Ok(s)
}

fn parse_args(argv: &[String]) -> Result<TranscribeArgs, i32> {
    let mut cli = match TranscribeArgs::try_parse_from(argv) {
        Ok(cli) => cli,
        Err(e) => {
            let _ = e.print();
            return Err(e.exit_code());
        }
    };
    if cli.output.as_ref().is_some_and(|p| p.as_os_str() == "-") {
        cli.output = None;
    }
    let fail = |kind: ErrorKind, msg: String| -> i32 {
        TranscribeArgs::command().error(kind, msg).print().ok();
        2
    };
    if !cli.list_models && cli.file.is_none() && cli.url.is_none() {
        return Err(fail(
            ErrorKind::MissingRequiredArgument,
            "missing input: pass --file <PATH> or --url <URL>".to_string(),
        ));
    }
    if cli.threads == Some(0) {
        return Err(fail(
            ErrorKind::ValueValidation,
            "thread count must be >= 1".to_string(),
        ));
    }
    if let Some(d) = cli.duration {
        if d <= 0.0 {
            return Err(fail(
                ErrorKind::ValueValidation,
                "--duration must be > 0".to_string(),
            ));
        }
    }
    if cli.audio_only && cli.audio.is_none() {
        return Err(fail(
            ErrorKind::MissingRequiredArgument,
            "--audio-only requires --audio <wav|mp3|m4a>".to_string(),
        ));
    }
    if let Some(url) = &cli.url {
        if !is_url(url) {
            return Err(fail(
                ErrorKind::ValueValidation,
                format!("--url must be an http(s) URL, got '{url}'"),
            ));
        }
    }
    Ok(cli)
}

pub(crate) fn default_threads() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get().min(8))
        .unwrap_or(4)
}

/// Entry point called from `main` when argv[1] == "transcribe".
/// `argv` is the full process argv; the subcommand word is skipped here.
pub fn run(argv: &[String]) -> i32 {
    // clap needs a binary name first; argv[0] is `linguae`, argv[1] the
    // subcommand — keep argv[0] and append the rest after "transcribe".
    let args: Vec<String> = argv
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != 1)
        .map(|(_, s)| s.clone())
        .collect();
    let args = match parse_args(&args) {
        Ok(a) => a,
        Err(code) => return code,
    };
    if args.list_models {
        for m in models::KNOWN_MODELS {
            println!("{m}");
        }
        return 0;
    }
    match real_main(&args) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("error: {e}");
            1
        }
    }
}

fn real_main(args: &TranscribeArgs) -> Result<(), String> {
    let work = env::temp_dir().join(format!("linguae-transcribe-{}", std::process::id()));
    fs::create_dir_all(&work).map_err(|e| format!("cannot create {}: {e}", work.display()))?;

    // `--url` downloads via yt-dlp into the work dir; `--file` is used
    // as-is. `media` is always a local file path from here on.
    let media = if let Some(url) = &args.url {
        download_media(url, &work)?
    } else {
        let p = args
            .file
            .clone()
            .expect("input group guarantees --file or --url");
        if !p.exists() {
            return Err(format!("input file not found: {}", p.display()));
        }
        p
    };
    let input = media.as_path();

    let extract = ffmpeg::ExtractOptions {
        start_s: args.start,
        duration_s: args.duration,
    };

    // Audio-only mode: convert and exit before touching models/whisper.
    if args.audio_only {
        // Fail fast on files with no audio stream (skipped when ffprobe is
        // absent or cannot parse the file — ffmpeg reports those itself).
        if let Some(has_audio) = ffmpeg::has_audio_stream(input)? {
            if !has_audio {
                return Err(format!("{}: no audio stream found", input.display()));
            }
        }
        let result = audio_dest(args, input).and_then(|dest| {
            ffmpeg::convert_audio(input, &dest, args.audio.unwrap(), &extract)?;
            Ok(dest)
        });
        let _ = fs::remove_dir_all(&work);
        match result {
            Ok(dest) => {
                eprintln!("wrote {}", dest.display());
                Ok(())
            }
            Err(e) => Err(e),
        }
    } else {
        let job = Job {
            model: args.model.clone(),
            language: args.language.clone(),
            format: args.format,
            threads: args.threads.unwrap_or_else(default_threads),
            start: args.start,
            duration: args.duration,
            prompt: args.prompt.clone(),
            translate: args.translate,
        };

        let result = transcribe_text(input, &work, &job);
        let out = match result {
            Ok(t) => t,
            Err(e) => {
                let _ = fs::remove_dir_all(&work);
                return Err(e);
            }
        };

        match &args.output {
            Some(path) => {
                let dest = if path.extension().is_some() {
                    path.clone()
                } else {
                    path.with_extension(args.format.extension())
                };
                if let Some(parent) = dest.parent() {
                    fs::create_dir_all(parent)
                        .map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
                }
                fs::write(&dest, &out.rendered)
                    .map_err(|e| format!("cannot write {}: {e}", dest.display()))?;
                eprintln!("wrote {}", dest.display());
            }
            None => print!("{}", out.rendered),
        }
        if args.keep_audio {
            match keep_audio_copy(&out.wav, input) {
                Ok(path) => eprintln!("audio: {}", path.display()),
                Err(e) => eprintln!("warning: could not keep audio: {e}"),
            }
        }
        if let Some(format) = args.audio {
            match audio_dest(args, input).and_then(|dest| {
                ffmpeg::convert_audio(input, &dest, format, &extract)?;
                Ok(dest)
            }) {
                Ok(dest) => eprintln!("wrote {}", dest.display()),
                Err(e) => eprintln!("warning: could not write audio: {e}"),
            }
        }
        let _ = fs::remove_dir_all(&work);
        if args.detect {
            detect_language(&out.plain, &args.device, args.artifact.as_deref())?;
        }
        Ok(())
    }
}

/// Transcription parameters shared by the CLI and the HTTP server.
pub(crate) struct Job {
    pub model: String,
    pub language: String,
    pub format: Format,
    pub threads: usize,
    pub start: Option<f64>,
    pub duration: Option<f64>,
    pub prompt: Option<String>,
    pub translate: bool,
}

/// Result of a transcription: rendered output, the extracted WAV path,
/// and the plain transcript text (segment texts joined by spaces).
pub(crate) struct TranscribeOutput {
    pub rendered: String,
    pub wav: PathBuf,
    pub plain: String,
}

/// Full transcription pipeline for a local media file: ffprobe audio-stream
/// check → language/model validation (cheap checks before any model
/// download) → 16 kHz WAV extraction into `work` → whisper → rendered text.
pub(crate) fn transcribe_text(
    input: &Path,
    work: &Path,
    job: &Job,
) -> Result<TranscribeOutput, String> {
    // Fail fast on files with no audio stream (skipped when ffprobe is
    // absent or cannot parse the file — ffmpeg reports those itself).
    if let Some(has_audio) = ffmpeg::has_audio_stream(input)? {
        if !has_audio {
            return Err(format!("{}: no audio stream found", input.display()));
        }
    }

    // Cheap checks first: a bad language code must not trigger a model download.
    whisper::validate_language(&job.language)?;
    let model = models::model_path(&job.model)?;

    let wav = work.join("audio.wav");
    let extract = ffmpeg::ExtractOptions {
        start_s: job.start,
        duration_s: job.duration,
    };
    ffmpeg::extract_audio_with(input, &wav, &extract)?;
    let transcript = whisper::transcribe(
        &wav,
        &model,
        &job.language,
        &TranscribeOptions {
            threads: job.threads,
            initial_prompt: job.prompt.clone(),
            translate: job.translate,
        },
    )?;
    if transcript.segments.is_empty() {
        eprintln!("warning: no speech detected");
    }
    let plain = transcript
        .segments
        .iter()
        .map(|s| s.text.as_str())
        .collect::<Vec<_>>()
        .join(" ");
    Ok(TranscribeOutput {
        rendered: whisper::render(job.format, &transcript),
        wav,
        plain,
    })
}

/// Runs linguae's language-identification model on `text` and reports the
/// top prediction to stderr. Non-fatal: returns Err only on hard failures.
fn detect_language(text: &str, device: &str, artifact: Option<&Path>) -> Result<(), String> {
    if text.trim().is_empty() {
        eprintln!("warning: --detect skipped, transcript is empty");
        return Ok(());
    }
    let artifact_dir = linguae_core::resolve(artifact)
        .map_err(|e| format!("cannot resolve linguae artifact: {e}"))?;
    let artifact = Artifact::load(&artifact_dir, device)
        .map_err(|e| format!("cannot load linguae artifact: {e}"))?;
    let prediction = artifact
        .predict_text(text, 1)
        .map_err(|e| format!("language detection failed: {e}"))?;
    eprintln!(
        "detected language: {} ({:.0}%)",
        prediction.language,
        prediction.confidence * 100.0
    );
    Ok(())
}

/// Resolves where `--audio` output goes: next to `-o` (same stem, audio
/// extension) when given, otherwise `<input-stem>.<ext>` in the cwd with a
/// numeric suffix on collision.
fn audio_dest(args: &TranscribeArgs, input: &Path) -> Result<PathBuf, String> {
    let format = args.audio.unwrap();
    let ext = format.extension();
    let (dir, stem) = match &args.output {
        Some(path) => {
            let dir = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .map(Path::to_path_buf)
                .unwrap_or_else(|| PathBuf::from("."));
            let stem = path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "audio".to_string());
            (dir, stem)
        }
        None => {
            let stem = input
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "audio".to_string());
            (PathBuf::from("."), stem)
        }
    };
    fs::create_dir_all(&dir).map_err(|e| format!("cannot create {}: {e}", dir.display()))?;
    for i in 0..1000u32 {
        let name = if i == 0 {
            format!("{stem}.{ext}")
        } else {
            format!("{stem}-{i}.{ext}")
        };
        let dest = dir.join(name);
        if !dest.exists() {
            return Ok(dest);
        }
    }
    Err("could not find a free filename for audio output".to_string())
}

/// Copies the extracted WAV to a stable, user-visible location: next to the
/// output file when `-o` is used, otherwise in the current directory as
/// `<input-stem>.16k.wav` (with a numeric suffix on collision).
fn keep_audio_copy(wav: &Path, input: &Path) -> Result<PathBuf, String> {
    let stem = input
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "audio".to_string());
    let dir = env::current_dir().map_err(|e| format!("cannot get cwd: {e}"))?;
    for i in 0..1000u32 {
        let name = if i == 0 {
            format!("{stem}.16k.wav")
        } else {
            format!("{stem}.16k-{i}.wav")
        };
        let dest = dir.join(name);
        if !dest.exists() {
            fs::copy(wav, &dest).map_err(|e| format!("cannot copy to {}: {e}", dest.display()))?;
            return Ok(dest);
        }
    }
    Err("could not find a free filename for kept audio".to_string())
}

pub(crate) fn is_url(s: &str) -> bool {
    s.starts_with("http://") || s.starts_with("https://")
}

/// Downloads the best audio-bearing media file for `url` into `work` using
/// the `yt-dlp` crate (native extractors + yt-dlp binary fallback) and
/// returns the local path. The file is named after the video title so
/// downstream naming (`--keep-audio`, `--audio`) stays sensible.
pub(crate) fn download_media(url: &str, work: &Path) -> Result<PathBuf, String> {
    eprintln!("downloading {url} ...");
    let rt =
        tokio::runtime::Runtime::new().map_err(|e| format!("cannot start async runtime: {e}"))?;
    rt.block_on(download_media_async(url, work))
}

async fn download_media_async(url: &str, work: &Path) -> Result<PathBuf, String> {
    use yt_dlp::client::deps::{Libraries, LibraryInstaller};
    use yt_dlp::Downloader;

    let ffmpeg = find_on_path("ffmpeg").ok_or_else(|| {
        "ffmpeg not found on PATH; install it (e.g. `brew install ffmpeg`)".to_string()
    })?;

    // Prefer an existing yt-dlp binary; otherwise install one into the
    // shared cache dir (only the yt-dlp binary — ffmpeg is required on
    // PATH anyway for the transcription pipeline).
    let yt_dlp = match find_on_path("yt-dlp") {
        Some(p) => p,
        None => {
            let dir = models::cache_dir().join("dlp");
            eprintln!(
                "yt-dlp not found on PATH; installing into {}",
                dir.display()
            );
            LibraryInstaller::new(dir)
                .install_youtube(None)
                .await
                .map_err(|e| format!("failed to install yt-dlp: {e}"))?
        }
    };

    let libs = Libraries::new(yt_dlp.clone(), ffmpeg);
    let downloader = Downloader::builder(libs, work.to_path_buf())
        .build()
        .await
        .map_err(|e| format!("cannot initialise downloader: {e}"))?;

    let video = match downloader.fetch_video_infos(url).await {
        Ok(video) => video,
        Err(e) => {
            // The crate's JSON model is YouTube-centric: non-YouTube sites
            // (e.g. Instagram) emit thumbnails without `preference` and
            // fail to parse. Fall back to driving the yt-dlp binary
            // directly, which handles every extractor yt-dlp supports.
            eprintln!("yt-dlp crate could not parse {url} ({e}); using yt-dlp binary");
            return download_via_binary(&yt_dlp, url, work);
        }
    };

    let stem: String = video
        .title
        .chars()
        .map(|c| {
            if c.is_alphanumeric() || c == ' ' || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join("_");
    let stem: String = stem.chars().take(80).collect();
    let stem = if stem.is_empty() { "media" } else { &stem };
    let out = work
        .join(format!("{stem}.media"))
        .to_string_lossy()
        .into_owned();

    downloader
        .download_audio_stream_to_path(&video, &out)
        .await
        .map_err(|e| format!("failed to download audio for {url}: {e}"))
}

/// Fallback for sites the `yt-dlp` crate cannot parse: run the yt-dlp
/// binary directly with `-f bestaudio/best` and a `%(title)` output
/// template, then locate the produced file in `work`.
fn download_via_binary(yt_dlp: &Path, url: &str, work: &Path) -> Result<PathBuf, String> {
    let template = work
        .join("%(title).80s.%(ext)s")
        .to_string_lossy()
        .into_owned();
    let status = std::process::Command::new(yt_dlp)
        .args([
            "--no-playlist",
            "-f",
            "bestaudio/best",
            "--no-progress",
            "-o",
            &template,
            url,
        ])
        .status()
        .map_err(|e| format!("failed to run {}: {e}", yt_dlp.display()))?;
    if !status.success() {
        return Err(format!("yt-dlp exited with {status} for {url}"));
    }
    // The work dir is per-process and empty except for this download;
    // pick the newest regular file (skipping .part leftovers).
    let mut files: Vec<PathBuf> = fs::read_dir(work)
        .map_err(|e| format!("cannot list {}: {e}", work.display()))?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            p.is_file()
                && !p
                    .file_name()
                    .map(|n| n.to_string_lossy().starts_with('.'))
                    .unwrap_or(false)
                && p.extension().map(|e| e != "part").unwrap_or(true)
        })
        .collect();
    files.sort_by_key(|p| {
        p.metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH)
    });
    files
        .pop()
        .ok_or_else(|| format!("yt-dlp produced no file for {url}"))
}

/// Finds an executable on PATH (no shell-out).
fn find_on_path(name: &str) -> Option<PathBuf> {
    let paths = env::var_os("PATH")?;
    for dir in env::split_paths(&paths) {
        let candidate = dir.join(name);
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            if candidate
                .metadata()
                .map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0)
                .unwrap_or(false)
            {
                return Some(candidate);
            }
        }
        #[cfg(not(unix))]
        {
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    None
}
