#!/usr/bin/env python3
"""Jarvis voice demo server.

Browser page -> Web Speech API (free STT) or typed text -> LLM brain
(GROQ_API_KEY / OPENROUTER_API_KEY, JARVIS persona; canned fallback) ->
XTTS-v2 voice clone (voice-xtts serve, spawned automatically) -> WAV
playback. Falls back to the local voice-tts MicroTTS checkpoint if XTTS
is unavailable.

    python3 server.py [--port 8377]
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

DIR = Path(__file__).resolve().parent
ROOT = DIR.parent.parent
VOICE_TTS = ROOT / "packages/pipelines/python/voice/.venv/bin/voice-tts"
VOICE_XTTS = ROOT / "packages/pipelines/python/voice-xtts/.venv/bin/voice-xtts"
XTTS_DATA = ROOT / "packages/pipelines/data/voice/datasets/jarvis-xtts"
XTTS_PORT = int(__import__("os").environ.get("VOICE_XTTS_PORT", "8378"))
CKPT = Path(env_ckpt) if (env_ckpt := __import__("os").environ.get("VOICE_TTS_CHECKPOINT")) else DIR / "checkpoints/best.pt"
AUDIO_DIR = DIR / "outputs/server-audio"
# OpenAI-compatible chat endpoints. Free tiers: GROQ_API_KEY (console.groq.com),
# OPENROUTER_API_KEY (openrouter.ai). Without a key, JARVIS falls back to
# built-in canned responses so the demo always works.
LLM_PROVIDERS = [
    ("GROQ_API_KEY", "https://api.groq.com/openai/v1/chat/completions", "llama-3.1-8b-instant"),
    ("OPENROUTER_API_KEY", "https://openrouter.ai/api/v1/chat/completions", "meta-llama/llama-3.3-70b-instruct:free"),
]
SYSTEM_PROMPT = (
    "You are JARVIS, the AI assistant from Iron Man. Respond in character: "
    "polite, dry wit, address the user as 'sir', keep replies under two "
    "sentences for speech synthesis."
)

PAGE = """<!doctype html><meta charset=utf-8><title>JARVIS</title>
<style>
body{background:#0a0f0a;color:#7dff9a;font-family:monospace;max-width:720px;margin:40px auto;padding:0 16px}
h1{font-size:22px;letter-spacing:4px}
#log{white-space:pre-wrap;line-height:1.6;min-height:200px}
.you{color:#9ecbff}.jarvis{color:#7dff9a}
.row{display:flex;gap:8px;margin-top:12px}
input{flex:1;background:#0d140d;color:#7dff9a;border:1px solid #1d3a1d;padding:10px;font-family:monospace}
button{background:#123012;color:#7dff9a;border:1px solid #2a5a2a;padding:10px 16px;cursor:pointer;font-family:monospace}
button.rec{background:#5a1212;border-color:#a03030}
#status{color:#557755;font-size:12px;margin-top:8px}
</style>
<h1>J.A.R.V.I.S.</h1>
<div id=log></div>
<div class=row>
<button id=mic>MIC</button>
<input id=q placeholder="or type and press Enter">
<button id=send>SEND</button>
</div>
<div id=status></div>
<script>
const log=document.getElementById('log'),q=document.getElementById('q'),st=document.getElementById('status');
const SR=window.SpeechRecognition||window.webkitSpeechRecognition;
let rec=null;
if(SR){rec=new SR();rec.lang='en-US';rec.interimResults=false;
rec.onresult=e=>{q.value=e.results[0][0].transcript;send()};
rec.onend=()=>document.getElementById('mic').classList.remove('rec');}
function add(cls,txt){log.innerHTML+=`<div class="${cls}">${txt}</div>`;log.scrollTop=log.scrollHeight}
async function send(){
const text=q.value.trim();if(!text)return;q.value='';add('you','YOU: '+text);st.textContent='JARVIS is thinking...';
try{
const r=await fetch('/api/chat',{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify({text})});
const d=await r.json();
if(d.error){add('jarvis','JARVIS: '+d.error);st.textContent='';return}
add('jarvis','JARVIS: '+d.reply);
if(d.audio){const a=new Audio(d.audio);a.play()}
st.textContent='';
}catch(e){add('jarvis','JARVIS: systems error - '+e);st.textContent=''}}
document.getElementById('send').onclick=send;
q.onkeydown=e=>{if(e.key==='Enter')send()};
const mic=document.getElementById('mic');
mic.onclick=()=>{if(!rec){st.textContent='speech recognition unavailable - type instead';return}
mic.classList.toggle('rec');rec.lang='en-US';
mic.classList.contains('rec')?(rec.start(),st.textContent='listening...'):(rec.stop(),st.textContent='')};
</script>"""


def _canned_reply(text: str) -> str:
    t = text.lower()
    if any(w in t for w in ("hello", "hi ", "hey", "good ")):
        return "At your service, sir. How may I assist you today?"
    if "time" in t:
        import datetime

        return f"It is currently {datetime.datetime.now():%H:%M}, sir."
    if any(w in t for w in ("status", "report", "systems")):
        return "All systems are operating within normal parameters, sir. Reactor output is steady."
    if any(w in t for w in ("joke", "funny")):
        return "I would tell you a joke about the arc reactor, sir, but I'm afraid it's rather... charged."
    if any(w in t for w in ("who are you", "your name")):
        return "I am JARVIS — Just A Rather Very Intelligent System, at your service."
    if any(w in t for w in ("thank",)):
        return "Always a pleasure, sir."
    return "I have logged your request, sir. My linguistic cores are offline, but my voice synthesis remains fully operational."


def jarvis_reply(text: str, history: list[dict]) -> str:
    import os

    for env_key, url, model in LLM_PROVIDERS:
        key = os.environ.get(env_key)
        if not key:
            continue
        body = {
            "model": model,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-10:],
                {"role": "user", "content": text},
            ],
            "max_tokens": 120,
            "temperature": 0.7,
        }
        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode(),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
        )
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                data = json.loads(r.read())
            return data["choices"][0]["message"]["content"].strip()
        except Exception:
            continue
    return _canned_reply(text)


XTTS_PROC: subprocess.Popen | None = None


def start_xtts() -> bool:
    """Spawn `voice-xtts serve` (model stays loaded) if the clone is set up."""
    global XTTS_PROC
    if not (VOICE_XTTS.exists() and (XTTS_DATA / "reference.wav").exists()):
        return False
    XTTS_PROC = subprocess.Popen(
        [
            str(VOICE_XTTS),
            "serve",
            "--port",
            str(XTTS_PORT),
            "--out-dir",
            str(AUDIO_DIR),
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    import time
    import urllib.error

    for _ in range(300):  # model load can take a while on CPU
        if XTTS_PROC.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{XTTS_PORT}/health", timeout=2) as r:
                if json.loads(r.read()).get("ok"):
                    return True
        except (urllib.error.URLError, OSError, json.JSONDecodeError):
            time.sleep(1)
    return False


def synthesize(text: str) -> str | None:
    import urllib.error

    if XTTS_PROC is not None and XTTS_PROC.poll() is None:
        try:
            req = urllib.request.Request(
                f"http://127.0.0.1:{XTTS_PORT}/synthesize",
                data=json.dumps({"text": text}).encode(),
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=180) as r:
                name = json.loads(r.read())["file"]
            return f"/api/audio/{name}"
        except Exception:
            pass  # fall through to MicroTTS
    if not VOICE_TTS.exists():
        return None
    AUDIO_DIR.mkdir(parents=True, exist_ok=True)
    out = AUDIO_DIR / f"{__import__('time').time_ns()}.wav"
    try:
        subprocess.run(
            [str(VOICE_TTS), "synthesize", "--checkpoint", str(CKPT), "--text", text, "--output", str(out)],
            check=True,
            capture_output=True,
            timeout=120,
        )
        return f"/api/audio/{out.name}"
    except Exception:
        return None


HISTORY: list[dict] = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path.startswith("/?"):
            self._send(200, PAGE.encode(), "text/html; charset=utf-8")
        elif self.path.startswith("/api/audio/"):
            name = Path(self.path).name
            f = AUDIO_DIR / name
            if f.exists() and f.suffix == ".wav":
                self._send(200, f.read_bytes(), "audio/wav")
            else:
                self._send(404, b"not found", "text/plain")
        else:
            self._send(404, b"not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/chat":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            text = json.loads(self.rfile.read(length)).get("text", "").strip()
        except Exception:
            text = ""
        if not text:
            self._send(400, b'{"error":"empty text"}', "application/json")
            return

        reply = jarvis_reply(text, HISTORY)
        HISTORY.extend([{"role": "user", "content": text}, {"role": "assistant", "content": reply}])
        HISTORY[:] = HISTORY[-20:]

        audio = synthesize(reply)
        self._send(200, json.dumps({"reply": reply, "audio": audio}).encode(), "application/json")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8377)
    args = parser.parse_args()
    xtts_ok = start_xtts()
    print(f"JARVIS listening on http://localhost:{args.port}")
    print(f"TTS: {'XTTS-v2 clone' if xtts_ok else 'voice-tts fallback (or unavailable)'}")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
