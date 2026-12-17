# Open Skydive

**An open-source, real-time voice + live-video AI computer-use assistant for Linux**, built in pure Rust with native Wayland XDG Portals, click-through desktop annotations, and first-class integration with [Hex by OpenCode](https://github.com/anomalyco/hex).

Zero hosted backend. Zero root daemons. Runs on any normal Linux laptop with Bring-Your-Own-Key (BYOK) Gemini Live API (and pluggable brain architecture for future OpenAI/Anthropic/Ollama backends).

---

## Features

- **Live Desktop Video Stream (Not a Slow Screenshot Loop):** Uses a single combined XDG Desktop Portal session (`RemoteDesktop` + `ScreenCast` via pure-Rust `ashpd`) and PipeWire (`gst-launch-1.0 pipewiresrc`) to stream downscaled frames continuously into the Gemini Live WebSocket.
- **Perceptual Frame Diffing (50–80% Lower Token Burn):** Computes a 64-bit dHash on raw RGB frames in <50 µs and skips JPEG encoding & upload whenever the screen hasn't changed.
- **Hex Local Streaming Voice + Direct Mic Fallback:**
  - Automatically discovers a running [Hex](https://github.com/anomalyco/hex) desktop app (`~/.local/share/hex/local-api.json`) and streams microphone audio through Hex's `/streams` SSE API for **live local partial transcripts** (speculative start while you're still speaking).
  - If Hex isn't running, seamlessly falls back to streaming 16 kHz mono PCM from PipeWire (`pw-record` / `parec`) directly to Gemini Live's native audio input.
- **"Show Me" Click-Through Annotations + "Do It" Actuation:**
  - Pure-Rust transparent ARGB32 click-through overlay (`x11rb` + `tiny-skia` + `fontdue`) draws glowing circles, arrows, highlight boxes, and floating text notes directly over any app without intercepting your clicks.
  - Top-center floating **Skydive Command Pill** (draggable, click to type, `MIC` mute toggle, `CLR` annotations, red `STOP` button, and inline `ALLOW`/`DENY` safety confirmation bar).
- **Zero-Root Wayland Security & Guardrails:**
  - Persists an owner-only (`0600`) XDG Portal restore token so GNOME/KDE only prompts for permission once — no `sudo`, no `/dev/uinput`, no `input` group required.
  - **Human always wins:** Moving your mouse immediately yields control; pressing **`Esc` twice within 1 second** or clicking **STOP** aborts immediately.
  - **Synchronous safety gate:** Pauses and requires explicit `ALLOW`/`DENY` before sensitive clicks (send, delete, pay, submit), destructive terminal commands, or runaway action loops.
  - **Session budget guardrails:** Non-blocking notices at 10–40% and automatic pause-and-confirm at 50% of your configured session frame cap.
  - **Ephemeral media:** Desktop frames and mic audio are never written to disk.

---

## Architecture (Laptop-First, Zero Central Server)

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                    YOUR LINUX LAPTOP (Single Rust Binary)               │
│                                                                         │
│  Hex /streams SSE (local STT)   XDG Portal (RemoteDesktop + ScreenCast) │
│   OR pw-record / parec 16kHz     └─► PipeWire -> GStreamer -> RGB dHash │
│              │                                         │                │
│              └──────────────► Engine Core ◄────────────┘                │
│                               │    │    │                               │
│     ┌─────────────────────────┘    │    └───────────────────────┐       │
│     ▼                              ▼                            ▼       │
│  Gemini Live API           Synchronous Safety Gate       Pure-Rust HUD  │
│  (TLS WSS + x-goog-api-key) - Sensitive confirm gate     & Click-Through│
│  - Live video + audio       - Human mouse takeover       Annotation     │
│  - Tool calls               - Esc×2 kill switch          Canvas (x11rb  │
│  - Sliding window + resume  - 50% budget pause           + tiny-skia)   │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## Install

### Debian / Ubuntu (`apt.0x-adnan.com`)
```bash
curl -fsSL https://apt.0x-adnan.com/open-skydive.gpg | sudo gpg --batch --yes --dearmor -o /usr/share/keyrings/open-skydive.gpg &&
echo "deb [signed-by=/usr/share/keyrings/open-skydive.gpg] https://apt.0x-adnan.com stable main" | sudo tee /etc/apt/sources.list.d/open-skydive.list &&
sudo apt update && sudo apt install open-skydive
```

Or download the `.deb` or `.AppImage` directly from [GitHub Releases](https://github.com/0x-adnan/open-skydive/releases/latest).

### Build from source (zero C `-dev` headers needed!)
```bash
git clone https://github.com/0x-adnan/open-skydive.git
cd open-skydive
cargo build --release
cd desktop && npm install && npm run build:deb
```

### 100% Local & Offline on a GPU Linux Machine (Zero API Keys!)
Pair **Earlybird-29M** (16.8 MB streaming CPU STT that predicts words ~90 ms before you finish saying them) + our **<20 ms local fast-path** + **Ollama (`qwen3-vl:8b`)** or **vLLM**:

```bash
# 1. Pull a fast local vision model on your GPU machine
ollama pull qwen3-vl:8b

# 2. One-time Earlybird-29M local streaming STT setup (16.8 MB, MIT)
python3 -m venv ~/.local/share/open-skydive/earlybird-venv
~/.local/share/open-skydive/earlybird-venv/bin/pip install torch "transformers>=5" soundfile huggingface_hub numpy

# 3. Run 100% locally (zero bytes leave your laptop!)
open-skydive run --provider local --model qwen3-vl:8b --voice earlybird
```

### First Run & Optional Hex Local Voice
1. Launch **Open Skydive** from your Applications menu (or run `open-skydive setup` then `open-skydive run --speak`).
2. Paste your Gemini API key in **Settings & Keys** (saved `0600` owner-only).
3. *(Optional)* Install [Hex by OpenCode](https://anoma.ly/hex) (`curl -fsSL https://anoma.ly/hex/install-linux.sh | sh && hex model install && hex start`) for 100% local on-device speech-to-text.
4. Say things like **"Open Teams"**, **"Close Docker"**, **"Open Desktop"**, **"Circle the search bar"**, or **"When I snap my finger, close the tab"**.

---

## License

MIT — see [LICENSE](LICENSE).
