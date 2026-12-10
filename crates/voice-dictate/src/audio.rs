use std::fs::File;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::Duration;

const SAMPLE_RATE: u32 = 16_000;
const CHANNELS: u16 = 1;
const BITS_PER_SAMPLE: u16 = 16;

/// Capture a mono 16 kHz WAV with ffmpeg for `duration`. Device syntax is
/// platform-specific; `voice dictate --help` includes examples.
pub fn record(output: &Path, input: Option<&str>, duration: Duration) -> Result<(), String> {
    ensure_supported_platform()?;
    let mut cmd = Command::new("ffmpeg");
    cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
    push_input_args(&mut cmd, input);
    let status = cmd
        .arg("-t")
        .arg(duration.as_secs().to_string())
        .args(["-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le"])
        .arg(output)
        .output()
        .map_err(|e| format!("ffmpeg is required to record audio: {e}"))?;
    if !status.status.success() {
        return Err(recording_failure_message(&status));
    }
    Ok(())
}

fn recording_failure_message(output: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&output.stderr).trim().to_owned();
    let detail = if stderr.is_empty() {
        "ffmpeg reported no additional details".to_owned()
    } else {
        stderr
    };
    #[cfg(target_os = "macos")]
    {
        format!(
            "recording failed (ffmpeg exited with {}): {}. Check that the terminal app has Microphone access in System Settings > Privacy & Security > Microphone, then restart.",
            output.status, detail
        )
    }
    #[cfg(not(target_os = "macos"))]
    {
        format!(
            "recording failed (ffmpeg exited with {}): {}",
            output.status, detail
        )
    }
}

fn ensure_supported_platform() -> Result<(), String> {
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Err("audio recording is unsupported on this platform".to_string())
    }
    #[cfg(any(target_os = "macos", target_os = "linux", target_os = "windows"))]
    {
        Ok(())
    }
}

fn push_input_args(cmd: &mut Command, input: Option<&str>) {
    #[cfg(target_os = "macos")]
    {
        cmd.args(["-f", "avfoundation", "-i"])
            .arg(input.unwrap_or(":0"));
    }
    #[cfg(target_os = "linux")]
    {
        cmd.args(["-f", "pulse", "-i"])
            .arg(input.unwrap_or("default"));
    }
    #[cfg(target_os = "windows")]
    {
        cmd.args(["-f", "dshow", "-i"]).arg(
            input
                .map(|name| format!("audio={name}"))
                .unwrap_or_else(|| "audio=default".into()),
        );
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        let _ = (cmd, input);
    }
}

/// A microphone capture started with [`Recorder::start`] and finished with
/// [`Recorder::stop`]. Records raw PCM so the process can be killed at any
/// moment; `stop` wraps the PCM in a WAV header.
pub struct Recorder {
    child: Child,
    pcm_path: PathBuf,
    wav_path: PathBuf,
}

impl Recorder {
    /// Start capturing to `wav_path`'s sibling `.pcm` file. `wav_path` is only
    /// written by [`Recorder::stop`].
    pub fn start(wav_path: &Path, input: Option<&str>) -> Result<Self, String> {
        ensure_supported_platform()?;
        let pcm_path = wav_path.with_extension("pcm");
        let mut cmd = Command::new("ffmpeg");
        cmd.args(["-hide_banner", "-loglevel", "error", "-y"]);
        push_input_args(&mut cmd, input);
        let child = cmd
            .args([
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "s16le",
                "-c:a",
                "pcm_s16le",
            ])
            .arg(&pcm_path)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("ffmpeg is required to record audio: {e}"))?;
        Ok(Self {
            child,
            pcm_path,
            wav_path: wav_path.to_path_buf(),
        })
    }

    /// Stop capturing and finalize `wav_path`. Kills ffmpeg — safe because the
    /// intermediate is headerless PCM.
    pub fn stop(mut self) -> Result<PathBuf, String> {
        let _ = self.child.kill();
        let _ = self.child.wait();
        pcm_to_wav(&self.pcm_path, &self.wav_path)?;
        let _ = std::fs::remove_file(&self.pcm_path);
        Ok(self.wav_path.clone())
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        let _ = std::fs::remove_file(&self.pcm_path);
    }
}

fn pcm_to_wav(pcm_path: &Path, wav_path: &Path) -> Result<(), String> {
    let data_len = std::fs::metadata(pcm_path)
        .map_err(|e| format!("reading recording {}: {e}", pcm_path.display()))?
        .len() as u32;
    let byte_rate = SAMPLE_RATE * u32::from(CHANNELS) * u32::from(BITS_PER_SAMPLE / 8);
    let mut wav = File::create(wav_path)
        .map_err(|e| format!("creating recording {}: {e}", wav_path.display()))?;
    wav.write_all(b"RIFF").map_err(|e| e.to_string())?;
    wav.write_all(&(36 + data_len).to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(b"WAVEfmt ").map_err(|e| e.to_string())?;
    wav.write_all(&16u32.to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(&1u16.to_le_bytes())
        .map_err(|e| e.to_string())?; // PCM
    wav.write_all(&CHANNELS.to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(&SAMPLE_RATE.to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(&byte_rate.to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(&(CHANNELS * (BITS_PER_SAMPLE / 8)).to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(&BITS_PER_SAMPLE.to_le_bytes())
        .map_err(|e| e.to_string())?;
    wav.write_all(b"data").map_err(|e| e.to_string())?;
    wav.write_all(&data_len.to_le_bytes())
        .map_err(|e| e.to_string())?;
    let mut pcm = File::open(pcm_path)
        .map_err(|e| format!("reading recording {}: {e}", pcm_path.display()))?;
    io::copy(&mut pcm, &mut wav).map_err(|e| e.to_string())?;
    Ok(())
}

/// An input device as ffmpeg's `-i` argument expects it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputDevice {
    pub label: String,
    pub token: String,
}

pub fn input_devices() -> Result<Vec<InputDevice>, String> {
    #[cfg(target_os = "macos")]
    {
        let output = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-f",
                "avfoundation",
                "-list_devices",
                "true",
                "-i",
                "",
            ])
            .output()
            .map_err(|e| format!("ffmpeg is required to list audio devices: {e}"))?;
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(parse_avfoundation_devices(&text))
    }
    #[cfg(target_os = "linux")]
    {
        match Command::new("pactl")
            .args(["list", "sources", "short"])
            .output()
        {
            Ok(output) if output.status.success() => Ok(parse_pactl_sources(
                &String::from_utf8_lossy(&output.stdout),
            )),
            _ => Ok(Vec::new()),
        }
    }
    #[cfg(target_os = "windows")]
    {
        let output = Command::new("ffmpeg")
            .args([
                "-hide_banner",
                "-list_devices",
                "true",
                "-f",
                "dshow",
                "-i",
                "dummy",
            ])
            .output()
            .map_err(|e| format!("ffmpeg is required to list audio devices: {e}"))?;
        let text = format!(
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        Ok(parse_dshow_devices(&text))
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        Ok(Vec::new())
    }
}

#[cfg(target_os = "macos")]
fn parse_avfoundation_devices(text: &str) -> Vec<InputDevice> {
    let mut devices = Vec::new();
    let mut in_audio = false;
    for line in text.lines() {
        if line.contains("audio devices:") {
            in_audio = true;
        } else if line.contains("video devices:") {
            in_audio = false;
        } else if in_audio {
            if let Some((index, label)) = parse_bracket_device(line) {
                devices.push(InputDevice {
                    label,
                    token: format!(":{index}"),
                });
            }
        }
    }
    devices
}

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn parse_bracket_device(line: &str) -> Option<(u32, String)> {
    // Lines look like "[AVFoundation indev @ 0x…] [0] Device Name": the device
    // index is the last bracketed number, not the log prefix.
    let mut found = None;
    let mut rest = line;
    while let Some(start) = rest.find('[') {
        let after = &rest[start + 1..];
        let Some(end) = after.find(']') else {
            break;
        };
        if let Ok(index) = after[..end].trim().parse::<u32>() {
            found = Some((index, after[end + 1..].trim().to_owned()));
        }
        rest = &after[end + 1..];
    }
    found.filter(|(_, label)| !label.is_empty())
}

#[cfg(target_os = "windows")]
fn parse_dshow_devices(text: &str) -> Vec<InputDevice> {
    text.lines()
        .filter_map(|line| {
            let label = line
                .trim()
                .strip_suffix("(audio)")?
                .trim()
                .trim_matches('"');
            (!label.is_empty()).then(|| InputDevice {
                label: label.to_owned(),
                token: format!("audio={label}"),
            })
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn parse_pactl_sources(text: &str) -> Vec<InputDevice> {
    text.lines()
        .filter_map(|line| {
            let mut fields = line.split('\t');
            let _index = fields.next()?;
            let name = fields.next()?.trim();
            if name.is_empty() || name.ends_with(".monitor") {
                return None;
            }
            let description = fields.next().unwrap_or("").trim();
            Some(InputDevice {
                label: if description.is_empty() {
                    name.to_owned()
                } else {
                    description.to_owned()
                },
                token: name.to_owned(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "macos")]
    #[test]
    fn avfoundation_parser_keeps_only_audio_devices() {
        let text = "[AVFoundation indev @ 0x1] AVFoundation video devices:\n\
                    [AVFoundation indev @ 0x1] [0] FaceTime HD Camera\n\
                    [AVFoundation indev @ 0x1] AVFoundation audio devices:\n\
                    [AVFoundation indev @ 0x1] [0] MacBook Pro Microphone\n\
                    [AVFoundation indev @ 0x1] [1] USB Headset\n";
        let devices = parse_avfoundation_devices(text);
        assert_eq!(
            devices,
            vec![
                InputDevice {
                    label: "MacBook Pro Microphone".into(),
                    token: ":0".into(),
                },
                InputDevice {
                    label: "USB Headset".into(),
                    token: ":1".into(),
                },
            ]
        );
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn dshow_parser_keeps_audio_devices() {
        let text = "[dshow @ 0x1] \"Microphone (Realtek)\" (audio)\n\
                    [dshow @ 0x1] \"HD Camera\" (video)\n";
        let devices = parse_dshow_devices(text);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].token, "audio=Microphone (Realtek)");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn pactl_parser_skips_monitors() {
        let text = "1\talsa_output.pro.analog-stereo\tBuilt-in Audio Analog Stereo\n\
                    2\talsa_output.pro.analog-stereo.monitor\tMonitor of Built-in Audio\n";
        let devices = parse_pactl_sources(text);
        assert_eq!(devices.len(), 1);
        assert_eq!(devices[0].token, "alsa_output.pro.analog-stereo");
    }
}
