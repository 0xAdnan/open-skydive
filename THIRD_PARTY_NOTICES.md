# Third-Party Notices

Open Skydive is MIT licensed (see `LICENSE`) and integrates optionally with open-source components:

- **Earlybird-29M** (`sahilmahendrakar/Earlybird-29M`, MIT License) — fine-tuned from Moonshine Tiny (Useful Sensors, Inc., MIT License). Downloaded on demand by `scripts/earlybird_bridge.py` when `--voice earlybird` is enabled.
- **Hex** (`anomalyco/hex`, MIT License) — optional local voice dictation daemon integrated over its documented local loopback `/streams` HTTP/SSE API.
- Rust crates and Electron dependencies are governed by their respective MIT / Apache-2.0 / BSD licenses listed in `Cargo.toml` and `desktop/package.json`.
