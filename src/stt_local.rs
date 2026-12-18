use crate::config::Config;
use crate::voice::{VoiceControl, VoiceEvent, compute_pcm16_rms_norm_pub, spawn_mic_pcm_process_pub};
use anyhow::{Context, Result, anyhow};
use reqwest::Client;
use sherpa_onnx::{OnlineRecognizer, OnlineRecognizerConfig};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::sync::mpsc;
use tracing::{info, warn};

const MODEL_DIR_NAME: &str = "sherpa-zipformer-en-20m";
const HF_BASE_URL: &str =
    "https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17/resolve/main";

const MODEL_FILES: &[&str] = &[
    "encoder-epoch-99-avg-1.int8.onnx",
    "decoder-epoch-99-avg-1.int8.onnx",
    "joiner-epoch-99-avg-1.int8.onnx",
    "tokens.txt",
];

pub struct SherpaModelPaths {
    pub dir: PathBuf,
    pub encoder: PathBuf,
    pub decoder: PathBuf,
    pub joiner: PathBuf,
    pub tokens: PathBuf,
}

impl SherpaModelPaths {
    pub fn resolve() -> Result<Self> {
        let dir = Config::data_dir()?.join("models").join(MODEL_DIR_NAME);
        Ok(Self {
            encoder: dir.join(MODEL_FILES[0]),
            decoder: dir.join(MODEL_FILES[1]),
            joiner: dir.join(MODEL_FILES[2]),
            tokens: dir.join(MODEL_FILES[3]),
            dir,
        })
    }

    pub fn is_installed(&self) -> bool {
        self.encoder.is_file()
            && self.decoder.is_file()
            && self.joiner.is_file()
            && self.tokens.is_file()
    }
}

/// Download the quantized int8 Streaming Zipformer-EN-20M model (~25 MB total, CPU-native,
/// runs ~10x faster than real time on standard laptop CPUs with zero GPU required).
pub async fn ensure_model_downloaded() -> Result<SherpaModelPaths> {
    let paths = SherpaModelPaths::resolve()?;
    if paths.is_installed() {
        return Ok(paths);
    }

    fs::create_dir_all(&paths.dir)?;
    let client = Client::builder()
        .timeout(Duration::from_secs(180))
        .build()?;

    println!(
        "Downloading embedded Sherpa-ONNX streaming model (Zipformer-EN-20M int8, ~25 MB, CPU-native)..."
    );

    for filename in MODEL_FILES {
        let dest = paths.dir.join(filename);
        if dest.is_file() {
            continue;
        }
        let url = format!("{HF_BASE_URL}/{filename}");
        info!(file = filename, "Fetching Sherpa-ONNX model file");
        let resp = client
            .get(&url)
            .send()
            .await
            .with_context(|| format!("Failed downloading {filename}"))?
            .error_for_status()
            .with_context(|| format!("HTTP error downloading {filename}"))?;
        let bytes = resp.bytes().await?;
        if bytes.is_empty() {
            return Err(anyhow!("Downloaded empty file for {filename}"));
        }
        // Atomic write via temporary .part file
        let tmp = paths.dir.join(format!("{filename}.part"));
        fs::write(&tmp, &bytes)?;
        fs::rename(&tmp, &dest)?;
        println!("  ✓ {filename} ({:.1} MB)", (bytes.len() as f64) / (1024.0 * 1024.0));
    }

    info!(dir = %paths.dir.display(), "Sherpa-ONNX local streaming model ready");
    Ok(paths)
}

/// Create the embedded CPU `OnlineRecognizer` with fast ~650ms endpointing.
pub fn build_recognizer(paths: &SherpaModelPaths) -> Result<OnlineRecognizer> {
    let mut cfg = OnlineRecognizerConfig::default();
    cfg.feat_config.sample_rate = 16000;
    cfg.feat_config.feature_dim = 80;
    cfg.model_config.transducer.encoder = Some(paths.encoder.to_string_lossy().to_string());
    cfg.model_config.transducer.decoder = Some(paths.decoder.to_string_lossy().to_string());
    cfg.model_config.transducer.joiner = Some(paths.joiner.to_string_lossy().to_string());
    cfg.model_config.tokens = Some(paths.tokens.to_string_lossy().to_string());
    cfg.model_config.num_threads = 2;
    cfg.model_config.provider = Some("cpu".to_string());
    cfg.decoding_method = Some("greedy_search".to_string());
    cfg.enable_endpoint = true;
    cfg.rule1_min_trailing_silence = 2.0;
    cfg.rule2_min_trailing_silence = 0.65;
    cfg.rule3_min_utterance_length = 20.0;

    OnlineRecognizer::create(&cfg)
        .ok_or_else(|| anyhow!("Failed to initialize embedded Sherpa-ONNX OnlineRecognizer"))
}

/// Spawn fully embedded local streaming speech-to-text on CPU (zero Python, zero Hex, zero GPU).
/// Streams 40ms PCM chunks from PipeWire/PulseAudio, emits live partial text word-by-word,
/// forwards local PCM to our acoustic snap/clap detector, and emits finalized utterances on pause.
pub async fn spawn_sherpa_worker(
    control: VoiceControl,
    tx: mpsc::Sender<VoiceEvent>,
) -> Result<()> {
    let paths = ensure_model_downloaded().await?;
    let recognizer = build_recognizer(&paths)?;
    let mut mic_child = spawn_mic_pcm_process_pub()?;
    let mut stdout = mic_child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Mic capture stdout unavailable"))?;

    let _ = tx
        .send(VoiceEvent::BackendChanged(
            "Sherpa-ONNX Local CPU STT (Zipformer-20M)".to_string(),
        ))
        .await;

    // Dedicated OS thread for zero-blocking ONNX decoding + channel bridge
    let (pcm_tx, mut pcm_rx) = mpsc::channel::<Vec<u8>>(32);

    // Async PipeWire mic reader task
    let tx_audio = tx.clone();
    let ctrl_reader = control.clone();
    tokio::spawn(async move {
        // 40 ms chunks at 16 kHz mono s16le = 1280 bytes
        let mut buf = vec![0u8; 1280];
        loop {
            match stdout.read_exact(&mut buf).await {
                Ok(_) => {
                    if ctrl_reader.is_muted() {
                        let _ = tx_audio.try_send(VoiceEvent::MicLevel(0.0));
                        continue;
                    }
                    let rms_norm = compute_pcm16_rms_norm_pub(&buf);
                    // Feed local snap/clap acoustic detector + HUD meter (never uploaded!)
                    let _ = tx_audio.try_send(VoiceEvent::LocalAcousticPcm {
                        pcm: buf.clone(),
                        rms_norm,
                    });
                    if pcm_tx.send(buf.clone()).await.is_err() {
                        break;
                    }
                }
                Err(err) => {
                    warn!("Sherpa mic reader ended: {err}");
                    break;
                }
            }
        }
        let _ = mic_child.kill().await;
    });

    // Blocking CPU inference worker thread (runs ~10x faster than real time on 2 CPU threads)
    tokio::task::spawn_blocking(move || {
        let stream = recognizer.create_stream();
        let mut last_partial = String::new();
        let mut f32_buf = Vec::with_capacity(640);

        while let Some(pcm) = pcm_rx.blocking_recv() {
            f32_buf.clear();
            for chunk in pcm.chunks_exact(2) {
                let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f32 / 32768.0;
                f32_buf.push(s);
            }

            stream.accept_waveform(16000, &f32_buf);
            while recognizer.is_ready(&stream) {
                recognizer.decode(&stream);
            }

            if let Some(res) = recognizer.get_result(&stream) {
                let clean = res.text.trim().to_string();
                if !clean.is_empty() && clean != last_partial {
                    last_partial = clean.clone();
                    let _ = tx.blocking_send(VoiceEvent::Partial {
                        stable: clean,
                        tentative: String::new(),
                    });
                }
            }

            if recognizer.is_endpoint(&stream) {
                let final_text = recognizer
                    .get_result(&stream)
                    .map(|r| r.text.trim().to_string())
                    .unwrap_or_else(|| last_partial.clone());
                recognizer.reset(&stream);
                last_partial.clear();
                if !final_text.is_empty() {
                    if tx
                        .blocking_send(VoiceEvent::Segment { text: final_text })
                        .is_err()
                    {
                        break;
                    }
                }
            }
        }
    });

    Ok(())
}
