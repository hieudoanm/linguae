//! Minimal HTTP server exposing language detection.
//!
//! `POST /api/detect` accepts `{"text": "..."}` and returns the same JSON
//! shape as `linguae --json`. `GET /health`, `/status`, `/info`, and
//! `/openapi` describe the service. When a token is configured (`--token`
//! or `LINGUAE_SERVE_TOKEN`), every request must carry
//! `Authorization: Bearer <token>`.

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use linguae_core::Artifact;
use serde::Deserialize;
use serde_json::json;

use crate::json_line;

const MAX_HEADER_BYTES: usize = 64 * 1024;
const MAX_BODY_BYTES: usize = 1024 * 1024;

#[derive(Debug, Deserialize)]
struct DetectRequest {
    text: String,
}

/// Shared server state: start time and request counter.
pub struct ServeState {
    started: Instant,
    requests: AtomicU64,
}

/// Serve detection over HTTP/1.1 on `addr` (e.g. `127.0.0.1:8080`) until the
/// process exits. One thread per connection; predictions share one artifact.
pub fn run(
    addr: &str,
    token: Option<String>,
    artifact: Arc<Artifact>,
    top_k: u16,
) -> std::io::Result<()> {
    let listener = TcpListener::bind(addr)?;
    let state = Arc::new(ServeState {
        started: Instant::now(),
        requests: AtomicU64::new(0),
    });
    eprintln!("[serve] listening on http://{addr}");
    eprintln!("[serve] endpoints: POST /api/detect, GET /health /status /info /openapi");
    for stream in listener.incoming() {
        match stream {
            Ok(mut stream) => {
                let token = token.clone();
                let artifact = Arc::clone(&artifact);
                let state = Arc::clone(&state);
                std::thread::spawn(move || {
                    let _ =
                        handle_connection(&mut stream, token.as_deref(), &artifact, top_k, &state);
                });
            }
            Err(err) => eprintln!("[serve] accept failed: {err}"),
        }
    }
    Ok(())
}

fn handle_connection(
    stream: &mut std::net::TcpStream,
    token: Option<&str>,
    artifact: &Artifact,
    top_k: u16,
    state: &ServeState,
) -> std::io::Result<()> {
    state.requests.fetch_add(1, Ordering::Relaxed);

    let mut buf = Vec::new();
    let header_end = loop {
        let mut chunk = [0u8; 8192];
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            return Ok(());
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > MAX_HEADER_BYTES {
            return respond(stream, 431, br#"{"error":"request headers too large"}"#);
        }
        if let Some(pos) = find(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).into_owned();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let path = parts.next().unwrap_or("");

    let mut content_length = 0usize;
    let mut authorized = token.is_none();
    for line in lines {
        let line = line.trim_end_matches('\r');
        if let Some((name, value)) = line.split_once(':') {
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim();
            match name.as_str() {
                "content-length" => content_length = value.parse().unwrap_or(0),
                "authorization" => {
                    if let Some(expected) = token {
                        authorized = value == format!("Bearer {expected}");
                    }
                }
                _ => {}
            }
        }
    }

    if !authorized {
        drain_body(stream, &mut buf, header_end, content_length)?;
        return respond(stream, 401, br#"{"error":"unauthorized"}"#);
    }
    if content_length > MAX_BODY_BYTES {
        return respond(stream, 413, br#"{"error":"body too large"}"#);
    }

    match (method, path) {
        ("GET", "/health") | ("GET", "/") => respond(stream, 200, health_body()),
        ("GET", "/status") => respond(stream, 200, status_body(state).as_bytes()),
        ("GET", "/info") => respond(stream, 200, info_body(artifact).as_bytes()),
        ("GET", "/openapi") | ("GET", "/openapi.json") => {
            respond(stream, 200, openapi_body().as_bytes())
        }
        ("POST", "/api/detect") | ("POST", "/detect") => {
            drain_body(stream, &mut buf, header_end, content_length)?;
            let end = (header_end + content_length).min(buf.len());
            let body = &buf[header_end..end];
            handle_detect(stream, artifact, top_k, body)
        }
        ("POST", "/api/transcribe") | ("POST", "/transcribe") => {
            drain_body(stream, &mut buf, header_end, content_length)?;
            let end = (header_end + content_length).min(buf.len());
            let body = &buf[header_end..end];
            handle_transcribe(stream, artifact, body)
        }
        _ => {
            drain_body(stream, &mut buf, header_end, content_length)?;
            respond(stream, 404, br#"{"error":"not found"}"#)
        }
    }
}

fn health_body() -> &'static [u8] {
    br#"{"status":"ok"}"#
}

fn status_body(state: &ServeState) -> String {
    json!({
        "status": "ok",
        "uptime_seconds": state.started.elapsed().as_secs(),
        "requests": state.requests.load(Ordering::Relaxed),
    })
    .to_string()
}

fn info_body(artifact: &Artifact) -> String {
    json!({
        "name": "linguae",
        "version": env!("CARGO_PKG_VERSION"),
        "artifact": artifact.directory.display().to_string(),
        "device": format!("{:?}", artifact.device).to_lowercase(),
        "languages": artifact.labels.len(),
        "vocabulary_size": artifact.vocabulary.len(),
        "max_length": artifact.config.max_length,
    })
    .to_string()
}

fn openapi_body() -> String {
    json!({
        "openapi": "3.0.3",
        "info": {
            "title": "Linguae API",
            "description": "Local-first language detection served by `linguae serve`.",
            "version": env!("CARGO_PKG_VERSION"),
        },
        "paths": {
            "/api/detect": {
                "post": {
                    "summary": "Detect the language of a text",
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["text"],
                                    "properties": {
                                        "text": {"type": "string", "description": "Text to classify."}
                                    }
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {
                            "description": "Prediction",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Prediction"}
                                }
                            }
                        },
                        "400": {"description": "Invalid JSON body or empty text"},
                        "401": {"description": "Missing or invalid bearer token"},
                        "413": {"description": "Request body too large"},
                        "500": {"description": "Prediction failed"}
                    }
                }
            },
            "/api/transcribe": {
                "post": {
                    "summary": "Transcribe a local media file or URL to text",
                    "requestBody": {
                        "required": true,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "required": ["input"],
                                    "properties": {
                                        "input": {"type": "string", "description": "Local media path or http(s) URL."},
                                        "model": {"type": "string", "description": "Whisper model name or .bin path. Default: base.en"},
                                        "language": {"type": "string", "description": "Spoken language code or 'auto'. Default: auto"},
                                        "format": {"type": "string", "description": "Output format: txt, srt, vtt, json. Default: srt"},
                                        "threads": {"type": "integer"},
                                        "start": {"type": "number", "description": "Start offset in seconds."},
                                        "duration": {"type": "number", "description": "Maximum duration in seconds."},
                                        "prompt": {"type": "string"},
                                        "translate": {"type": "boolean"},
                                        "detect": {"type": "boolean", "description": "Also run language detection on the transcript."}
                                    }
                                }
                            }
                        }
                    },
                    "responses": {
                        "200": {"description": "Rendered transcript ({\"text\": ...}, plus language/confidence when detect=true)"},
                        "400": {"description": "Invalid JSON body or missing input"},
                        "401": {"description": "Missing or invalid bearer token"},
                        "413": {"description": "Request body too large"},
                        "500": {"description": "Transcription failed"}
                    }
                }
            },
            "/health": {
                "get": {
                    "summary": "Liveness probe",
                    "responses": {"200": {"description": "Service is up"}}
                }
            },
            "/status": {
                "get": {
                    "summary": "Server status (uptime, request count)",
                    "responses": {"200": {"description": "Status object"}}
                }
            },
            "/info": {
                "get": {
                    "summary": "Model and artifact metadata",
                    "responses": {"200": {"description": "Info object"}}
                }
            }
        },
        "components": {
            "schemas": {
                "Prediction": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "language": {"type": "string", "description": "ISO 639-3 language code."},
                        "confidence": {"type": "number", "format": "float"},
                        "top_k": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "language": {"type": "string"},
                                    "score": {"type": "number", "format": "float"}
                                }
                            }
                        }
                    }
                }
            }
        }
    })
    .to_string()
}

fn handle_detect(
    stream: &mut std::net::TcpStream,
    artifact: &Artifact,
    top_k: u16,
    body: &[u8],
) -> std::io::Result<()> {
    let request: DetectRequest = match serde_json::from_slice::<DetectRequest>(body) {
        Ok(request) if !request.text.trim().is_empty() => request,
        _ => {
            return respond(
                stream,
                400,
                br#"{"error":"expected JSON body {\"text\": \"...\"}"}"#,
            );
        }
    };
    match artifact.predict_text(request.text.trim(), usize::from(top_k)) {
        Ok(prediction) => respond(stream, 200, json_line(&prediction).as_bytes()),
        Err(error) => respond(
            stream,
            500,
            format!("{{\"error\":{}}}", json_string(&error.to_string())).as_bytes(),
        ),
    }
}

/// `POST /api/transcribe` body: `{"input": "<path-or-url>", ...}` with the
/// same optional fields as `linguae transcribe` (model, language, format,
/// threads, start, duration, prompt, translate, detect). Responds with
/// `{"text": <rendered transcript>}` plus `language`/`confidence` when
/// `detect` is true.
#[derive(Debug, Deserialize)]
struct TranscribeRequest {
    input: String,
    #[serde(default = "default_transcribe_model")]
    model: String,
    #[serde(default = "default_transcribe_language")]
    language: String,
    #[serde(default)]
    format: Option<String>,
    #[serde(default)]
    threads: Option<usize>,
    #[serde(default)]
    start: Option<f64>,
    #[serde(default)]
    duration: Option<f64>,
    #[serde(default)]
    prompt: Option<String>,
    #[serde(default)]
    translate: bool,
    #[serde(default)]
    detect: bool,
}

fn default_transcribe_model() -> String {
    "base.en".to_string()
}

fn default_transcribe_language() -> String {
    "auto".to_string()
}

fn handle_transcribe(
    stream: &mut std::net::TcpStream,
    artifact: &Artifact,
    body: &[u8],
) -> std::io::Result<()> {
    let request: TranscribeRequest = match serde_json::from_slice::<TranscribeRequest>(body) {
        Ok(request) if !request.input.trim().is_empty() => request,
        _ => {
            return respond(
                stream,
                400,
                br#"{"error":"expected JSON body {\"input\": \"<path-or-url>\"}"}"#,
            );
        }
    };
    let format = match request.format.as_deref() {
        Some(f) => match whisper::Format::parse(f) {
            Ok(format) => format,
            Err(error) => {
                return respond(
                    stream,
                    400,
                    format!("{{\"error\":{}}}", json_string(&error)).as_bytes(),
                );
            }
        },
        None => whisper::Format::Srt,
    };
    let job = crate::transcribe::Job {
        model: request.model,
        language: request.language,
        format,
        threads: request
            .threads
            .unwrap_or_else(crate::transcribe::default_threads),
        start: request.start,
        duration: request.duration,
        prompt: request.prompt,
        translate: request.translate,
    };
    let work =
        std::env::temp_dir().join(format!("linguae-serve-transcribe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    if let Err(error) = std::fs::create_dir_all(&work) {
        return respond(
            stream,
            500,
            format!("{{\"error\":{}}}", json_string(&error.to_string())).as_bytes(),
        );
    }
    let input = request.input.trim().to_string();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let media = if crate::transcribe::is_url(&input) {
            crate::transcribe::download_media(&input, &work).map(|p| p.to_path_buf())
        } else {
            let path = std::path::PathBuf::from(&input);
            if path.exists() {
                Ok(path)
            } else {
                Err(format!("input file not found: {input}"))
            }
        }?;
        crate::transcribe::transcribe_text(&media, &work, &job)
    }));
    let _ = std::fs::remove_dir_all(&work);
    match result {
        Ok(Ok(out)) => {
            let mut payload = json!({"text": out.rendered});
            if request.detect && !out.plain.trim().is_empty() {
                if let Ok(prediction) = artifact.predict_text(&out.plain, 1) {
                    payload["language"] = json!(prediction.language);
                    payload["confidence"] = json!(prediction.confidence);
                }
            }
            respond(stream, 200, payload.to_string().as_bytes())
        }
        Ok(Err(error)) => respond(
            stream,
            500,
            format!("{{\"error\":{}}}", json_string(&error)).as_bytes(),
        ),
        Err(_) => respond(stream, 500, br#"{"error":"transcription panicked"}"#),
    }
}

fn json_string(value: &str) -> String {
    serde_json::to_string(value).expect("a string always serializes to JSON")
}

/// Read and discard the request body so the socket has no unread bytes when
/// it closes early — otherwise the kernel sends RST and the client can lose
/// the response.
fn drain_body(
    stream: &mut std::net::TcpStream,
    buf: &mut Vec<u8>,
    header_end: usize,
    content_length: usize,
) -> std::io::Result<()> {
    let want = header_end + content_length.min(MAX_BODY_BYTES);
    while buf.len() < want {
        let mut chunk = [0u8; 8192];
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n]);
    }
    Ok(())
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

fn respond(stream: &mut std::net::TcpStream, status: u16, body: &[u8]) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        401 => "Unauthorized",
        404 => "Not Found",
        405 => "Method Not Allowed",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    };
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    stream.write_all(body)?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn openapi_is_valid_json() {
        let spec: serde_json::Value = serde_json::from_str(&openapi_body()).unwrap();
        assert_eq!(spec["openapi"], "3.0.3");
        assert!(spec["paths"]["/api/detect"]["post"].is_object());
        assert!(spec["paths"]["/openapi"].is_null());
    }

    #[test]
    fn status_body_counts_requests() {
        let state = ServeState {
            started: Instant::now(),
            requests: AtomicU64::new(7),
        };
        let body: serde_json::Value = serde_json::from_str(&status_body(&state)).unwrap();
        assert_eq!(body["status"], "ok");
        assert_eq!(body["requests"], 7);
    }
}
