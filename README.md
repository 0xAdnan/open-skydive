# Open Skydive

**Talk to your Linux desktop. It sees your screen and acts in real time.**  
Open-source, local-first voice + live-video AI co-pilot for Linux (Wayland & X11).

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Platform: Linux](https://img.shields.io/badge/Platform-Linux%20Wayland%20%7C%20X11-111827.svg)](#install)
[![Rust + Tauri v2](https://img.shields.io/badge/Built%20with-Rust%20%2B%20Tauri%20v2-0a7aff.svg)](#architecture)

- **Plug in any Vision-Language Model:** Runs 100% locally or over an encrypted SSH tunnel with any chat-completions VLM (`llama-server`, Ollama, vLLM — e.g. `qwen3-vl:8b-instruct` or `qwen3-vl:30b-a3b-instruct`), or with a realtime multimodal WebSocket backend.
- **Pixel-accurate clicking on any app:** Combines a non-obscuring 50-unit coordinate ruler, Linux AT-SPI2 UI control grounding, and **2-pass zoomed crop-and-refine** (`1.3 px` average error on 14–18 px icons, with `{"found": false}` wider-crop fallback and magenta `+` follow-up click feedback).
- **On-the-fly acoustic & phrase triggers:** Teach finger snap, double-snap, clap, or spoken phrase macros by voice — executed locally in **<40 ms** without waiting on any LLM.

---

## Things you can say

| Say | What happens |
| --- | --- |
| *"Open Brave"* · *"Open Files"* · *"Open Settings"* | Launches any installed APT, Snap, Flatpak, or user `.desktop` app directly (indexed once at startup) |
| *"Open Desktop"* · *"Show desktop"* | Opens your folder directly or hides open windows cleanly (`super+d`) |
| *"Play demo.mp4 on my desktop"* | Opens videos, audio, PDFs, or images under `~` via `open_file` (or `double_click`) |
| *"Close this tab"* · *"Turn the volume down"* · *"Mute"* | Uses zero-error shortcuts (`ctrl+w`) and PipeWire audio fast-path (<20 ms local) |
| *"Close the other Brave window, keep my lectures"* | Uses the GNOME Window Bridge (`list_windows` → `close_window`) so only the target window closes |
| *"Circle the search bar and add a note"* | Draws click-through highlights, arrows, boxes, and notes directly over any app |
| *"When I snap my finger, close the tab"* | Saves an on-device <40 ms acoustic trigger (`snap`, `double_snap`, `clap`, or `phrase`) to `triggers.json` |
| *"When I clap, mute"* · *"When I snap, pause"* | Triggers PipeWire mute, volume, media play/pause (`space`), hotkeys, apps, URLs, or files instantly |

---

## Architecture

```text
your voice ──► Whisper HTTP GPU (--voice whisper)      ──► On-the-Fly Triggers (<40 ms DSP)
               or Embedded Sherpa CPU (--voice sherpa) ──► Speculative Fast-Path (<20 ms)
               or Direct Mic / Hex / Earlybird         ──► HTTP VLM (llama-server / Ollama / vLLM)
                                                           + 2-Pass Zoom-Crop Click Grounding
live desktop ─► PipeWire + dHash + 50-unit Ruler       ──► + Linux AT-SPI2 Active Window Controls
                + Clean RGB Frame Buffer               ──► XDG RemoteDesktop Portal + 60 FPS HUD
```

### Codebase modules

| Module | Responsibility |
| --- | --- |
| `src/main.rs` | CLI (`run`, `doctor`, `setup`, `download-stt`, `overlay-demo`, `config`) |
| `src/engine.rs` | Main async session loop, action executor, GNOME Window Bridge, safe `open_file` / `open_folder` |
| `src/brain/http_vlm.rs` | Generic HTTP chat-completions Vision-Language brain (`llama-server`, Ollama, vLLM, HTTPS APIs) |
| `src/brain/grounding.rs` | 2-pass zoomed crop-and-refine (`16%×20% @ 2×` + `42%×48%` fallback) and magenta `+` follow-up marker |
| `src/brain/realtime_ws.rs` | Bidirectional TLS WebSocket multimodal streaming brain |
| `src/brain/tools.rs` | Unified tool declarations (JSON Schema & realtime) and typed action parser |
| `src/capture.rs` | PipeWire GStreamer capture, 64-bit dHash frame diffing, non-obscuring 50-unit coordinate ruler |
| `src/a11y.rs` | Linux AT-SPI2 active window & visible clickable UI control inspector (`@x,y` centers) |
| `src/voice.rs` | Unified voice pipeline router, PipeWire/PulseAudio 16 kHz mic capture, RMS meter |
| `src/stt_http.rs` | HTTP Whisper (`whisper-server`) client with adaptive noise-floor VAD & hallucination filtering |
| `src/stt_local.rs` | Embedded CPU streaming STT (Sherpa-ONNX `Zipformer-EN-20M` int8, zero Python/GPU) |
| `src/triggers.rs` | Pure-Rust <50 µs acoustic DSP detector (`snap`, `double_snap`, `clap`) & spoken `phrase` store |
| `src/fastpath.rs` | <20 ms speculative local router for obvious app/folder/volume/clear commands |
| `src/portal.rs` | Unprivileged XDG `RemoteDesktop` + `ScreenCast` portal (evdev + X11 keysym input) |
| `src/overlay.rs` | Pure-Rust 60 FPS frosted command capsule & click-through annotation layer |
| `src/safety.rs` | Secret redaction, destructive command guardrails, human mouse-takeover yield, frame budget |

---

## Measured Performance & Click Accuracy

Benchmarked on `1920×1080` Linux desktop frames with a self-hosted GPU (`qwen3-vl:30b-a3b-instruct` via CUDA `llama-server --parallel 2` + `whisper-server` `large-v3-turbo-q8_0`, tunneled over SSH):

| Stage | Measured latency | Notes |
| --- | --- | --- |
| Acoustic snap / clap trigger (`src/triggers.rs`) | **<40 ms** | Pure-Rust DSP on local CPU, zero network/model call |
| Local fast-path (`src/fastpath.rs`) | **<20 ms** | App launch, folders, PipeWire volume/mute |
| Whisper Large-v3-Turbo (`--voice whisper`) | **~175 ms** | Over encrypted SSH tunnel, GPU `q8_0` |
| Vision + tool call (`--provider local`, CUDA) | **~0.72 s** | `1024–1280px` desktop frame + native tool call |
| 2-pass zoomed click refine (`src/brain/grounding.rs`) | **+250–290 ms** | Only runs on visual `click` / `double_click` / `right_click` |

### Visual Click Precision (6 tiny 14–18 px UI icons on `1920×1080`)

| Grounding method | Hit rate | Avg pixel error |
| --- | --- | --- |
| 1-pass full frame (`1280×720`) | 4 / 6 (67%) | 10.3 px |
| 2-pass crop (`320×240` @ 1×) | 5 / 6 (83%) | 4.1 px |
| **2-pass zoomed crop (`256×192` @ 2×)** | **6 / 6 (100%)** | **1.3 px** |
| Wider-crop recovery (Pass 1 deliberately 220 px off) | Recovered via `{"found":false}` → `42%×48%` | **2.2 px** |

---

## Install

### Build from source (zero C `-dev` headers needed)

```bash
git clone https://github.com/0xAdnan/open-skydive.git
cd open-skydive
cargo build --release
./target/release/open-skydive setup
```

*(Optional: build the lightweight **Tauri v2** desktop control center — ~10 MB native WebKitGTK binary instead of Electron: `sudo apt install libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev && cd desktop && npm install && npm run build`.)*

### Debian / Ubuntu

```bash
curl -fsSL https://apt.0x-adnan.com/open-skydive.gpg | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/open-skydive.gpg &&
echo "deb [signed-by=/usr/share/keyrings/open-skydive.gpg] https://apt.0x-adnan.com stable main" | sudo tee /etc/apt/sources.list.d/open-skydive.list &&
sudo apt update && sudo apt install open-skydive
```

Or download a `.deb` / `.AppImage` from [GitHub Releases](https://github.com/0xAdnan/open-skydive/releases/latest).

---

## Quick start (plug in your own model)

### Option A: Self-hosted GPU VLM + Whisper (100% private, $0 API cost)

Run any OpenAI-compatible vision+tool-calling server (`llama-server`, Ollama, or vLLM) and optional `whisper-server` locally or on a remote GPU server behind an encrypted loopback SSH tunnel:

```bash
# Optional: forward a remote GPU host securely over SSH (both sides bound to 127.0.0.1 only)
ssh -f -N -o ServerAliveInterval=30 \
  -L 127.0.0.1:11435:127.0.0.1:11434 \
  -L 127.0.0.1:11436:127.0.0.1:11436 \
  user@your-gpu-host

# Launch Open Skydive against your VLM + Whisper endpoints
open-skydive run \
  --provider local \
  --base-url http://127.0.0.1:11435/v1 \
  --model qwen3-vl:30b-a3b-instruct \
  --voice whisper \
  --whisper-url http://127.0.0.1:11436/inference
```

*(Tip: when using `llama-server`, pass `--parallel 2 --flash-attn on --jinja --cache-reuse 256` so the main conversation and 2-pass zoom-refine calls keep separate KV cache slots.)*

### Option B: Local Ollama + Embedded CPU Sherpa STT (no Whisper server needed)

```bash
ollama pull qwen3-vl:8b-instruct
open-skydive download-stt
open-skydive run --provider local --model qwen3-vl:8b-instruct --voice sherpa
```

### Option C: Realtime Cloud WebSocket (zero local GPU needed)

```bash
export GEMINI_API_KEY="your-key"
open-skydive run --provider gemini --voice directmic
```

*(Add `--speak` if you want spoken voice replies out loud; by default Open Skydive acts silently and shows concise status in the frosted capsule.)*

---

## Configuration (`~/.config/open-skydive/config.toml`)

Generate a documented `0600` config file with:

```bash
open-skydive config init
```

Key options:
- `provider = "local"` (`"local"` or `"gemini"`)
- `voice_source = "whisper"` (`"whisper"`, `"sherpa"`, `"directmic"`, `"auto"`, `"hex"`, `"earlybird"`, `"disabled"`)
- `whisper_url = "http://127.0.0.1:11436/inference"`
- `[local_brain]`: `base_url`, `model`, `zoom_refine = true`

---

## Controls & Testing

| Control | Action |
| --- | --- |
| **Click capsule** | Type a command directly (`Enter` submits) |
| **Drag left meter** | Move the frosted capsule anywhere on screen |
| **Click `■` or press `Esc` twice** | Stop immediately |
| **Move your mouse** | Automatically yields pointer control back to you |

Run the unit & performance test suite and system check:

```bash
cargo test
./target/release/open-skydive doctor
./target/release/open-skydive overlay-demo --seconds 5
```

---

## Security & privacy

- **Zero root privileges:** Uses unprivileged XDG Desktop Portals (`RemoteDesktop` + `ScreenCast`) with a one-time owner-only (`0600`) restore token.
- **Loopback / TLS enforcement:** Refuses plaintext `http://` or `ws://` for any non-loopback endpoint; remote GPU servers stay private over encrypted SSH tunnels.
- **No stored media:** Screen frames and mic audio stay strictly in bounded in-memory buffers and are never written to disk.
- **Strict secret hygiene:** API keys travel in TLS headers (never URLs), are redacted from logs/errors, typing secrets/private keys is blocked, and `~/.config/open-skydive/config.toml` + `triggers.json` are written mode `0600`. See [SECURITY.md](SECURITY.md).

---

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
