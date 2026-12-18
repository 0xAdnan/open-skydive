# Open Skydive

**Talk to your Linux desktop. It sees your screen and acts in real time.**  
Open-source, local-first voice + live-video AI co-pilot for Linux (Wayland & X11).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux%20Wayland%20%7C%20X11-111827.svg)](#install)
[![Rust + Electron](https://img.shields.io/badge/Built%20with-Rust%20%2B%20Electron-0a7aff.svg)](#how-it-works)

- Runs on **any laptop CPU** with embedded **Sherpa-ONNX** streaming speech recognition (~42 MB, zero Python, zero GPU required), or **100% offline on a GPU machine** with Ollama / vLLM (`qwen3-vl:8b`), or at cloud speed with **Gemini Live**.

---

## Things you can say

| Say | What happens |
| --- | --- |
| *"Open Teams"* · *"Open Files"* · *"Open Settings"* | Launches any installed APT, Snap, Flatpak, or user `.desktop` app directly (indexed once at startup) |
| *"Open Desktop"* · *"Open Downloads"* | Opens your folder straight in the file manager |
| *"Turn the volume down"* · *"Mute"* | Adjusts PipeWire system audio immediately (<20 ms local fast-path, no window needed) |
| *"Close the other Brave window, keep my lectures"* | Uses the GNOME Window Bridge (`list_windows` → `close_window`) so only the target window closes |
| *"Open my camera so I can show you this paper"* | Opens your webcam app and reads what you hold up through the live desktop stream |
| *"Circle the search bar and add a note"* | Draws click-through highlights, arrows, boxes, and notes directly over any app |
| *"When I snap my finger, close the tab"* | Registers an on-device <40 ms acoustic trigger (supports finger snap, double-snap, clap, and custom phrases) |

---

## How it works

```text
your voice ──► Sherpa-ONNX (42 MB CPU) ──► Fast-Path (<20 ms local) ──► your Linux desktop
               or Direct Mic / Earlybird   + Live PipeWire Video        XDG RemoteDesktop Portal
                                           + Gemini Live / Ollama VLM   GNOME Window Bridge
                                                                        Frosted 60 FPS Overlay
```

1. **Streaming & GPU Voice (Zero Python needed):**
   - **Whisper.cpp GPU/HTTP (`--voice whisper`):** Local adaptive energy VAD + in-memory WAV sent to any local or SSH-tunneled `whisper-server` (e.g. `ggml-large-v3-turbo-q8_0`, ~175 ms on GPU, default `http://127.0.0.1:11436/inference`).
   - **Embedded Sherpa-ONNX (`--voice sherpa`):** Statically linked `sherpa-onnx` + quantized `Zipformer-EN-20M` (~42 MB int8, auto-downloaded on first run). Runs ~10× faster than real time on a normal laptop CPU — no Python, no external daemon, no GPU.
   - **Direct Mic (`--voice directmic`):** Streams 16 kHz PipeWire audio straight to Gemini Live's native server-side VAD.
   - **Earlybird-29M (`--voice earlybird`)** and **Hex (`--voice hex`)** are also supported out of the box.
2. **Speculative Fast-Path (<20 ms local) & On-the-Fly Triggers:** Obvious commands (*open app*, *open folder*, *volume up/down*, *mute*, *clear drawings*) and custom acoustic/phrase triggers (*"when I snap my finger, close the tab"*, *"when I clap, mute"*, *"when I say focus mode, close Discord"*) fire locally without waiting on any LLM.
3. **Live Desktop Video + AT-SPI2 UI Controls + Coordinate Ruler:** Streams downscaled PipeWire video frames (`gst-launch-1.0 pipewiresrc`), skips unchanged static frames via a 64-bit dHash (cutting visual tokens 50–80%), reads exact visible button/tab/field coordinates (`@x,y`) from Linux AT-SPI2 Accessibility, and stamps a non-obscuring 50-unit 0–1000 coordinate ruler onto outgoing model frames (never visible on your monitor).
4. **Pluggable Brain (100% Local/Remote GPU or Cloud):**
   - **100% Local / Self-Hosted GPU (`--provider local`):** Plug in any OpenAI-compatible vision+tool-calling endpoint (`llama-server`, `Ollama`, `vLLM`, e.g. `qwen3-vl:8b-instruct` or `qwen3-vl:30b-a3b-instruct` locally or over an encrypted `ssh -L` tunnel) — zero API keys, zero cloud uploads.
   - **Cloud Live (`--provider gemini`):** Persistent TLS WebSocket to Gemini Live (`gemini-4-live`, `gemini-3.8-live`, `gemini-3.1-flash-live-preview`). Works smoothly on any non-GPU laptop.
5. **Frosted Capsule HUD & Click-Through Canvas:** Minimal `464×52` frosted glass capsule with a 4-bar live mic level meter, crisp single-line status/caption, circular Stop button, and a click-through annotation layer that stays completely unmapped whenever empty.

---

## Runs on CPU-only laptops *and* GPU machines

| Setup | Hardware needed | What runs locally | Cloud needed? |
| --- | --- | --- | --- |
| **Voice + Fast-Path + Gemini Live** | Any Linux laptop (CPU only) | Sherpa-ONNX STT + Snap/Clap triggers + Fast-Path + Overlay | Gemini API key |
| **100% Offline Local** | Linux machine with GPU (8+ GB VRAM) | Sherpa-ONNX STT + Fast-Path + Ollama/vLLM `qwen3-vl:8b` | **None ($0, fully offline)** |

---

## Install

### Debian / Ubuntu (`apt.0x-adnan.com`)

```bash
curl -fsSL https://apt.0x-adnan.com/open-skydive.gpg | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/open-skydive.gpg &&
echo "deb [signed-by=/usr/share/keyrings/open-skydive.gpg] https://apt.0x-adnan.com stable main" | sudo tee /etc/apt/sources.list.d/open-skydive.list &&
sudo apt update && sudo apt install open-skydive
```

Or download the `.deb` / `.AppImage` directly from [GitHub Releases](https://github.com/0xAdnan/open-skydive/releases/latest).

### Build from source (zero C `-dev` headers needed)

```bash
git clone https://github.com/0xAdnan/open-skydive.git
cd open-skydive
cargo build --release
./target/release/open-skydive setup
```

*(Optional: build the Electron desktop app & `.deb` installer: `cd desktop && npm install && npm run build:deb`.)*

---

## Quick start

### Option A: Embedded CPU Sherpa-ONNX + Gemini Live (any laptop, no GPU needed)

```bash
open-skydive download-stt
export GEMINI_API_KEY="your-key"
open-skydive run --voice sherpa
```

### Option B: 100% Local / Self-Hosted GPU (zero API keys)

Plug in any OpenAI-compatible vision+tool-calling server (`llama-server`, Ollama, or vLLM) — locally or over an encrypted SSH tunnel (`ssh -N -L 11435:127.0.0.1:11434 -L 11436:127.0.0.1:11436 user@your-gpu-host`):

```bash
# With Ollama + embedded CPU Sherpa STT
ollama pull qwen3-vl:8b-instruct
open-skydive download-stt
open-skydive run --provider local --model qwen3-vl:8b-instruct --voice sherpa

# Or with llama-server (CUDA) + whisper-server (Whisper Large-v3-Turbo)
open-skydive run --provider local --base-url http://127.0.0.1:11435/v1 --model qwen3-vl:30b-a3b-instruct --voice whisper --whisper-url http://127.0.0.1:11436/inference
```

### Option C: Direct Mic to Gemini Live (zero model downloads)

```bash
export GEMINI_API_KEY="your-key"
open-skydive run --voice directmic
```

*(Add `--speak` if you want spoken voice replies out loud; by default Open Skydive acts silently and shows concise text in the frosted capsule.)*

---

## Controls

| Control | Action |
| --- | --- |
| **Click capsule** | Type a command directly (`Enter` submits) |
| **Drag left meter** | Move the frosted capsule anywhere on screen |
| **Click `■` or press `Esc` twice** | Stop immediately |
| **Move your mouse** | Automatically yields pointer control back to you |

---

## Security & privacy

- **Zero root privileges:** Uses unprivileged XDG Desktop Portals (`RemoteDesktop` + `ScreenCast`) with a one-time owner-only (`0600`) restore token.
- **No stored media:** Screen frames and mic audio stay strictly in bounded in-memory channels and are never written to disk.
- **Strict secret hygiene:** API keys travel in TLS `x-goog-api-key` headers (never URLs), are redacted from all logs/errors, and `~/.config/open-skydive/config.toml` is created mode `0600`. See [SECURITY.md](SECURITY.md).

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
