#!/usr/bin/env python3
"""
Local 16.8 MB Predictive Streaming Speech-to-Text Bridge using Earlybird-29M
(https://huggingface.co/sahilmahendrakar/Earlybird-29M, MIT license).

Reads 16 kHz mono s16le PCM from PipeWire (pw-record) or PulseAudio (parec) in
80 ms chunks, feeds Earlybird-29M on CPU (~2x faster than real time on 1 thread),
and emits NDJSON word events on stdout for Open Skydive's Rust engine:

  {"type": "ready", "model": "sahilmahendrakar/Earlybird-29M"}
  {"type": "level", "rms": 0.34}
  {"type": "word", "word": "spotify", "text": "open spotify", "conf": 0.94}
  {"type": "end", "text": "open spotify and play jazz"}

Setup (one time):
  python3 -m venv ~/.local/share/open-skydive/earlybird-venv
  ~/.local/share/open-skydive/earlybird-venv/bin/pip install torch "transformers>=5" soundfile huggingface_hub numpy
"""

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

MODEL_REPO = os.environ.get("OPEN_SKYDIVE_EARLYBIRD_REPO", "sahilmahendrakar/Earlybird-29M")
CACHE_DIR = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local/share")) / "open-skydive" / "earlybird"
SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1280  # 80 ms at 16 kHz (Earlybird's native streaming stride)
CHUNK_BYTES = CHUNK_SAMPLES * 2  # s16le
SILENCE_RMS = 0.012
EOS_SILENCE_SECS = 0.75
COMMIT_CONF = 0.75


def emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def load_earlybird():
    from huggingface_hub import hf_hub_download

    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    eb_py = hf_hub_download(MODEL_REPO, filename="earlybird.py", local_dir=str(CACHE_DIR))
    spec = importlib.util.spec_from_file_location("earlybird_mod", eb_py)
    mod = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(mod)
    return mod.Earlybird.from_pretrained(MODEL_REPO)


def spawn_mic():
    if shutil.which("pw-record"):
        cmd = ["pw-record", "--rate", "16000", "--channels", "1", "--format", "s16", "-"]
    elif shutil.which("parec"):
        cmd = ["parec", "--rate=16000", "--channels=1", "--format=s16le", "--latency-msec=40"]
    else:
        raise RuntimeError("Neither pw-record nor parec found on PATH")
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)


def main() -> int:
    try:
        import numpy as np
    except ImportError as e:
        emit({"type": "error", "message": f"Missing Python dependency ({e}). Install torch, transformers>=5, huggingface_hub, soundfile, numpy."})
        return 1

    try:
        emit({"type": "status", "message": f"Loading {MODEL_REPO} (16.8 MB local CPU STT)..."})
        eb = load_earlybird()
        emit({"type": "ready", "model": MODEL_REPO})
    except Exception as e:
        emit({"type": "error", "message": f"Failed loading {MODEL_REPO}: {e}"})
        return 1

    mic = spawn_mic()
    assert mic.stdout is not None

    stream = eb.stream()
    in_speech = False
    last_voice_at = time.monotonic()
    committed_count = 0
    latest_text = ""

    try:
        while True:
            raw = mic.stdout.read(CHUNK_BYTES)
            if not raw or len(raw) < CHUNK_BYTES:
                break

            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
            rms = float(math.sqrt(float(np.mean(arr * arr))))
            emit({"type": "level", "rms": min(1.0, rms * 8.0)})

            now = time.monotonic()
            if rms >= SILENCE_RMS:
                in_speech = True
                last_voice_at = now

            if not in_speech:
                continue

            for u in stream.feed(arr):
                text = (getattr(u, "text", "") or "").strip()
                words = getattr(u, "words", None) or []
                if text:
                    latest_text = text

                # Emit newly confident words immediately while the user is still speaking
                while committed_count < len(words):
                    w_text, conf = words[committed_count]
                    # Commit when Earlybird's calibrated confidence >= COMMIT_CONF or another word already followed
                    if conf >= COMMIT_CONF or committed_count + 1 < len(words):
                        w_clean = str(w_text).strip()
                        committed_count += 1
                        if w_clean:
                            emit({
                                "type": "word",
                                "word": w_clean,
                                "text": latest_text,
                                "conf": round(float(conf), 3),
                            })
                    else:
                        break

            # End-of-utterance silence boundary
            if in_speech and (now - last_voice_at) >= EOS_SILENCE_SECS:
                fin = stream.finish()
                final_text = (getattr(fin, "text", "") or latest_text).strip()
                if final_text:
                    emit({"type": "end", "text": final_text})
                stream = eb.stream()
                in_speech = False
                committed_count = 0
                latest_text = ""
    except KeyboardInterrupt:
        pass
    finally:
        mic.terminate()
        try:
            mic.wait(timeout=2)
        except Exception:
            mic.kill()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
