# Third-Party Notices

Open Skydive is MIT licensed (see `LICENSE`) and integrates with the following open-source projects:

- **sherpa-onnx** (`k2-fsa/sherpa-onnx`, Apache-2.0 License) — embedded streaming CPU speech recognition (`Streaming Zipformer-EN-20M`, int8 quantized).
- **Earlybird-29M** (`sahilmahendrakar/Earlybird-29M`, MIT License) — optional predictive streaming speech recognizer fine-tuned from Moonshine Tiny (Useful Sensors, Inc., MIT License), downloaded on demand when `--voice earlybird` is selected.
- **Hex** (`anomalyco/hex`, MIT License) — optional local voice dictation daemon integrated over its local loopback `/streams` HTTP/SSE API.
- Rust crates and Electron dependencies are governed by their respective MIT / Apache-2.0 / BSD licenses listed in `Cargo.toml` and `desktop/package.json`.
