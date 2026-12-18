<p align="center"><img src="docs/logo.png" width="128" alt="Open Skydive logo"></p>

<h1 align="center">Open Skydive</h1>

<p align="center"><b>Talk to your Linux desktop. It sees your screen and acts in real time.</b></p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="MIT License"></a>
  <img src="https://img.shields.io/badge/Linux-Wayland%20%7C%20X11-111827.svg" alt="Linux Wayland and X11">
  <img src="https://img.shields.io/badge/Built%20with-Rust%20%2B%20Tauri%20v2-0a7aff.svg" alt="Rust + Tauri v2">
</p>

100% open-source, local-first voice + live-screen AI co-pilot for Linux. Plug in your own local or remote GPU Vision-Language Model (`llama-server`, Ollama, or vLLM) and speech backend (GPU Whisper or embedded CPU Sherpa) — no cloud lock-in, no subscriptions.

- **Instant local fast-path (<20 ms):** Filters filler words (*"um"*, *"uh"*, *"hmm"*) and executes common commands (*open app/folder*, *close/new tab*, *show desktop*, *pause*, *volume/mute*) locally without waiting on any LLM.
- **Pixel-accurate clicking (~1.3 px avg error):** Combines a non-obscuring 50-unit coordinate ruler, Linux AT-SPI2 UI inspection, and **2-pass zoomed crop-and-refine** with wider-crop fallback and follow-up click feedback.
- **On-the-fly acoustic & phrase triggers (<40 ms):** Say *"When I snap my finger, close the tab"* or *"When I clap, mute"* — detected purely on your CPU via DSP and saved to `triggers.json`.
- **Unprivileged & private:** Uses Linux XDG Desktop Portals (`RemoteDesktop` + `ScreenCast`), keeps all screen frames and mic audio strictly in memory, and refuses plaintext HTTP to non-loopback hosts.

---

## Step-by-Step Setup

### Step 1 — Install Linux requirements & build Open Skydive

Requires Rust `1.89+`, PipeWire (`pw-record` or `parec`), and GStreamer PipeWire capture:

```bash
# Ubuntu / Debian
sudo apt update && sudo apt install -y \
  gstreamer1.0-tools gstreamer1.0-pipewire pipewire-audio-client-libraries xdg-desktop-portal

git clone https://github.com/0xAdnan/open-skydive.git
cd open-skydive
cargo build --release
./target/release/open-skydive doctor
```

*(Optional GNOME integration — enables accessibility & window bridge: `./target/release/open-skydive setup`.)*

---

### Step 2 — Start your Vision-Language Model (pick one)

Open Skydive works with any chat-completions vision+tool-calling server.

#### Option A: Ollama (easiest — 2 commands)

```bash
# 8B (~6.2 GB disk, ~10 GB VRAM — great for 12–16 GB GPUs)
ollama pull qwen3-vl:8b-instruct

# OR 30B MoE (~20 GB disk, ~24 GB VRAM — 3B active params, fast & sharp on 24–48 GB GPUs)
ollama pull qwen3-vl:30b-a3b-instruct

# OR 32B dense (~21 GB disk, ~26 GB VRAM)
ollama pull qwen3-vl:32b-instruct
```

Ollama serves at `http://127.0.0.1:11434/v1` automatically.

#### Option B: `llama-server` with CUDA (fastest on NVIDIA GPUs)

```bash
# 1. Build llama-server with CUDA (set architecture for your GPU, e.g. 86 for RTX 30xx/A40, 89 for RTX 40xx)
git clone --depth 1 https://github.com/ggml-org/llama.cpp.git
cd llama.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target llama-server -j

# 2. Download a Qwen3-VL GGUF + matching mmproj vision projector (example: 30B-A3B Q4_K_M, ~19.6 GB total)
huggingface-cli download unsloth/Qwen3-VL-30B-A3B-Instruct-GGUF \
  Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf mmproj-F16.gguf --local-dir ~/models/qwen3-vl

# 3. Serve on loopback (use --parallel 2 so 2-pass zoom-refine keeps a separate KV cache slot)
./build/bin/llama-server \
  --model ~/models/qwen3-vl/Qwen3-VL-30B-A3B-Instruct-Q4_K_M.gguf \
  --mmproj ~/models/qwen3-vl/mmproj-F16.gguf \
  --alias qwen3-vl:30b-a3b-instruct \
  --host 127.0.0.1 --port 11434 \
  --ctx-size 32768 --parallel 2 --n-gpu-layers 99 \
  --flash-attn on --jinja --cache-reuse 256 --image-max-tokens 1280
```

---

### Step 3 — Choose your Voice Engine (pick one)

#### Option A: Embedded CPU Sherpa-ONNX (zero GPU, 1 command)

```bash
./target/release/open-skydive download-stt
```

#### Option B: GPU Whisper Large-v3-Turbo (`~834 MB`, ~175 ms, highest accuracy)

```bash
# 1. Build whisper-server (add -DGGML_CUDA=ON for NVIDIA GPU)
git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git
cd whisper.cpp
cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build --target whisper-server -j

# 2. Download Large-v3-Turbo quantized weights (~834 MB)
huggingface-cli download ggerganov/whisper.cpp ggml-large-v3-turbo-q8_0.bin --local-dir ~/models

# 3. Serve on loopback
./build/bin/whisper-server \
  --model ~/models/ggml-large-v3-turbo-q8_0.bin \
  --host 127.0.0.1 --port 11436 --language en --flash-attn
```

*(You can also skip voice completely with `--voice disabled` and type in the floating top capsule.)*

---

### Step 4 — Run Open Skydive

**If your GPU is on a remote server**, forward its loopback ports securely over SSH first (nothing exposed to LAN/internet):

```bash
ssh -f -N -o ServerAliveInterval=30 \
  -L 127.0.0.1:11435:127.0.0.1:11434 \
  -L 127.0.0.1:11436:127.0.0.1:11436 \
  user@your-gpu-host
```

**Run via CLI:**

```bash
# With local Ollama + embedded CPU Sherpa
./target/release/open-skydive run \
  --base-url http://127.0.0.1:11434/v1 \
  --model qwen3-vl:8b-instruct \
  --voice sherpa

# Or with CUDA llama-server + GPU Whisper (local or SSH-tunneled)
./target/release/open-skydive run \
  --base-url http://127.0.0.1:11435/v1 \
  --model qwen3-vl:30b-a3b-instruct \
  --voice whisper \
  --whisper-url http://127.0.0.1:11436/inference
```

To avoid passing flags every time, run `./target/release/open-skydive config init` and edit `~/.config/open-skydive/config.toml` (`0600`), then simply run `./target/release/open-skydive run`.

**Or run the Tauri v2 Desktop App (~10 MB native WebKitGTK UI):**

```bash
sudo apt install -y libwebkit2gtk-4.1-dev libgtk-3-dev libayatana-appindicator3-dev librsvg2-dev
cd desktop
npm install
npm run dev        # or `npm run build:deb` for a .deb installer
```

---

## Things you can say

| Command | Action |
| --- | --- |
| *"Open Brave"* · *"Open Files"* · *"Open Settings"* | Instant app launch (<20 ms local fast-path) |
| *"Go to my desktop"* · *"Open Downloads"* | Shows desktop (`super+d`) or opens folder directly |
| *"Play demo.mp4 on my desktop"* | Opens videos, audio, PDFs, or images under `~` via `open_file` |
| *"Close this tab"* · *"New tab"* · *"Pause video"* | Zero-error keyboard shortcuts (`ctrl+w`, `ctrl+t`, `space`) |
| *"Volume down"* · *"Mute"* | PipeWire system audio control (<20 ms local) |
| *"Circle the search bar"* · *"Clear drawings"* | Click-through 60 FPS overlay highlights & notes |
| *"When I snap my finger, close the tab"* | Saves a persistent `<40 ms` acoustic/phrase trigger (`snap`, `double_snap`, `clap`, `phrase`) |

## Controls

- **Click top capsule** — Type a command directly (`Enter` submits)
- **Drag left equalizer** — Move the dark-glass capsule anywhere
- **Click `⏸` / `▶`** — Pause or resume voice listening & screen capture
- **Click `×` or press `Esc` twice** — Quit cleanly immediately
- **Move your mouse** — Automatically yields pointer control back to you

---

## Measured Performance

Benchmarked on `1920×1080` Linux desktop frames (`qwen3-vl:30b-a3b-instruct` via CUDA `llama-server --parallel 2` + `whisper-server` `large-v3-turbo-q8_0` over SSH tunnel):

| Stage | Latency / Accuracy |
| --- | --- |
| On-the-fly snap / clap trigger (`src/triggers.rs`) | **<40 ms** (local CPU DSP) |
| Filler stripping & fast-path (`src/fastpath.rs`) | **<20 ms** |
| Whisper Large-v3-Turbo (`src/stt_http.rs`) | **~175 ms** |
| VLM screen + tool call (`src/brain/http_vlm.rs`) | **~0.72 s** |
| 2-pass zoomed click refine (`src/brain/grounding.rs`) | **+250–290 ms** · **6/6 hits, 1.3 px avg error** on 14–18 px icons (vs 4/6, 10.3 px 1-pass) |

---

## Tests

```bash
cargo test                  # Rust unit, performance & mock-server E2E suite
cd desktop && npm test      # Tauri v2 IPC, security & engine E2E suite
```

## License

MIT — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
