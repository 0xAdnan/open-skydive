use crate::config::VoiceSource;
use anyhow::{Context, Result, anyhow};
use futures_util::StreamExt;
use reqwest::Client;
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// Discovery file written by the running Anomaly/OpenCode Hex desktop app.
#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HexDiscovery {
    pub port: u16,
    pub token: String,
    #[serde(default)]
    pub api_version: Option<serde_json::Value>,
}

#[allow(dead_code)]
#[derive(Debug, Clone, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct HexCapabilities {
    #[serde(default)]
    pub streams: bool,
    #[serde(default)]
    pub output_processing: bool,
    #[serde(default)]
    pub service_capture: bool,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct HexStatus {
    pub discovery_path: PathBuf,
    pub running: bool,
    pub port: Option<u16>,
    pub streams_supported: bool,
    pub detail: String,
}

#[derive(Debug, Clone)]
pub enum VoiceEvent {
    /// Live local transcription update from Hex (/streams SSE) while the user is still speaking.
    Partial { stable: String, tentative: String },
    /// Completed spoken phrase from Hex local STT.
    Segment { text: String },
    /// Final transcript when a Hex stream finishes.
    Final { text: String },
    /// Raw 16 kHz mono signed 16-bit LE PCM audio chunk (used in DirectMic fallback to Gemini Live).
    RawAudioPcm16k { pcm: Vec<u8>, rms_norm: f32 },
    /// Local-only 16 kHz PCM chunk used for on-device snap/clap detection when Hex handles STT
    /// (never uploaded to the cloud).
    LocalAcousticPcm { pcm: Vec<u8>, rms_norm: f32 },
    /// Live microphone level (0.0..=1.0) for the HUD waveform meter.
    MicLevel(f32),
    /// Non-transcript HUD status hint (e.g. "Listening...", "Transcribing...") that never triggers commands.
    StatusHint(String),
    /// Active backend notification for the HUD.
    BackendChanged(String),
}

#[derive(Clone)]
pub struct VoiceControl {
    muted: Arc<AtomicBool>,
}

impl VoiceControl {
    pub fn new(initially_muted: bool) -> Self {
        Self {
            muted: Arc::new(AtomicBool::new(initially_muted)),
        }
    }

    pub fn is_muted(&self) -> bool {
        self.muted.load(Ordering::SeqCst)
    }

    pub fn set_muted(&self, muted: bool) {
        self.muted.store(muted, Ordering::SeqCst);
    }

    pub fn toggle_mute(&self) -> bool {
        let prev = self.muted.fetch_xor(true, Ordering::SeqCst);
        !prev
    }
}

/// Locate Hex's local-api.json following anomalyco/hex's Linux XDG discovery contract.
pub fn hex_discovery_path() -> PathBuf {
    if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
        if !xdg.trim().is_empty() {
            return PathBuf::from(xdg).join("hex").join("local-api.json");
        }
    }
    dirs::data_local_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("hex")
        .join("local-api.json")
}

pub fn read_hex_discovery() -> Result<HexDiscovery> {
    use std::os::unix::fs::MetadataExt;
    let path = hex_discovery_path();
    // Security check matching Hex's own contract: must be a regular file (not symlink),
    // owned by current UID, with no group/other write permissions, and bounded in size.
    let meta = fs::symlink_metadata(&path)
        .with_context(|| format!("Hex local API discovery not found at {}", path.display()))?;
    if !meta.file_type().is_file() {
        return Err(anyhow!(
            "Refusing to read non-regular Hex discovery file at {}",
            path.display()
        ));
    }
    let my_uid = unsafe { libc::geteuid() };
    if meta.uid() != my_uid {
        return Err(anyhow!(
            "Refusing to read Hex discovery file not owned by current user"
        ));
    }
    if meta.mode() & 0o022 != 0 {
        return Err(anyhow!(
            "Refusing to read group/world-writable Hex discovery file at {}",
            path.display()
        ));
    }
    if meta.len() > 16 * 1024 {
        return Err(anyhow!("Hex discovery file unexpectedly large"));
    }
    let raw = fs::read_to_string(&path)?;
    let disc: HexDiscovery = serde_json::from_str(&raw)?;
    if disc.port == 0 || disc.token.trim().is_empty() {
        return Err(anyhow!("Invalid Hex discovery payload"));
    }
    Ok(disc)
}

pub async fn detect_hex_status() -> HexStatus {
    let path = hex_discovery_path();
    let Ok(disc) = read_hex_discovery() else {
        return HexStatus {
            discovery_path: path,
            running: false,
            port: None,
            streams_supported: false,
            detail: "Hex not detected (install from https://anoma.ly/hex or use DirectMic fallback)"
                .to_string(),
        };
    };

    let client = match Client::builder().timeout(Duration::from_secs(2)).build() {
        Ok(c) => c,
        Err(err) => {
            return HexStatus {
                discovery_path: path,
                running: false,
                port: Some(disc.port),
                streams_supported: false,
                detail: format!("HTTP client error: {err}"),
            };
        }
    };

    let url = format!("http://127.0.0.1:{}/capabilities", disc.port);
    match client
        .get(&url)
        .bearer_auth(&disc.token)
        .send()
        .await
    {
        Ok(resp) if resp.status().is_success() => match resp.json::<HexCapabilities>().await {
            Ok(caps) => HexStatus {
                discovery_path: path,
                running: true,
                port: Some(disc.port),
                streams_supported: caps.streams,
                detail: if caps.streams {
                    format!("Hex running on 127.0.0.1:{} with live /streams STT", disc.port)
                } else {
                    format!(
                        "Hex running on 127.0.0.1:{}, but /streams disabled (load a local GGUF dictation model in Hex)",
                        disc.port
                    )
                },
            },
            Err(err) => HexStatus {
                discovery_path: path,
                running: true,
                port: Some(disc.port),
                streams_supported: false,
                detail: format!("Hex responded but capabilities JSON failed: {err}"),
            },
        },
        Ok(resp) => HexStatus {
            discovery_path: path,
            running: false,
            port: Some(disc.port),
            streams_supported: false,
            detail: format!("Hex returned HTTP {}", resp.status()),
        },
        Err(_) => HexStatus {
            discovery_path: path,
            running: false,
            port: Some(disc.port),
            streams_supported: false,
            detail: "Hex local-api.json exists, but Hex is not currently running".to_string(),
        },
    }
}

/// Start the voice pipeline according to `VoiceSource`:
/// - `Auto`: uses Hex `/streams` live local STT when Hex is running with a loaded model; otherwise falls back to direct PipeWire mic -> Gemini Live audio tokens.
/// - `Hex`: requires Hex `/streams`.
/// - `DirectMic`: streams 16 kHz PCM from `pw-record` / `parec` directly to Gemini Live.
/// - `Disabled`: no microphone capture (keyboard pill / terminal input only).
pub async fn spawn_voice_pipeline(
    source: VoiceSource,
    whisper_url: &str,
    control: VoiceControl,
) -> Result<mpsc::Receiver<VoiceEvent>> {
    let (tx, rx) = mpsc::channel::<VoiceEvent>(32);

    if source == VoiceSource::Disabled {
        let _ = tx
            .send(VoiceEvent::BackendChanged("Text-only mode".to_string()))
            .await;
        return Ok(rx);
    }

    let hex_status = detect_hex_status().await;

    match source {
        VoiceSource::Whisper => {
            crate::stt_http::spawn_whisper_worker(whisper_url.to_string(), control, tx).await?;
        }
        VoiceSource::Sherpa => {
            crate::stt_local::spawn_sherpa_worker(control, tx).await?;
        }
        VoiceSource::Earlybird => {
            spawn_earlybird_worker(control, tx)?;
        }
        VoiceSource::Hex => {
            if !hex_status.streams_supported {
                return Err(anyhow!(
                    "Voice source set to 'hex', but Hex live /streams is unavailable: {}",
                    hex_status.detail
                ));
            }
            let disc = read_hex_discovery()?;
            spawn_hex_stream_worker(disc, control, tx).await?;
        }
        VoiceSource::Auto => {
            if hex_status.streams_supported {
                info!("Using Hex local /streams for real-time voice transcription");
                let disc = read_hex_discovery()?;
                spawn_hex_stream_worker(disc, control, tx).await?;
            } else {
                info!(
                    "Hex /streams unavailable ({}); falling back to direct 16 kHz mic streaming -> Gemini Live",
                    hex_status.detail
                );
                spawn_direct_mic_worker(control, tx)?;
            }
        }
        VoiceSource::DirectMic => {
            spawn_direct_mic_worker(control, tx)?;
        }
        VoiceSource::Disabled => unreachable!(),
    }

    Ok(rx)
}

fn spawn_earlybird_worker(control: VoiceControl, tx: mpsc::Sender<VoiceEvent>) -> Result<()> {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let python = dirs::data_local_dir()
        .map(|d| d.join("open-skydive").join("earlybird-venv").join("bin").join("python3"))
        .filter(|p| p.is_file())
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_else(|| "python3".to_string());

    // Locate scripts/earlybird_bridge.py next to binary, repo root, or installed data dir
    let mut candidates = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("earlybird_bridge.py"));
            candidates.push(dir.join("../../scripts/earlybird_bridge.py"));
            candidates.push(dir.join("../scripts/earlybird_bridge.py"));
        }
    }
    candidates.push(PathBuf::from("scripts/earlybird_bridge.py"));
    if let Some(data) = dirs::data_local_dir() {
        candidates.push(data.join("open-skydive").join("earlybird_bridge.py"));
    }

    let script = candidates
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            anyhow!(
                "Could not locate earlybird_bridge.py (run from repo root or copy scripts/earlybird_bridge.py to ~/.local/share/open-skydive/)"
            )
        })?;

    info!(python = %python, script = %script.display(), "Starting Earlybird-29M local streaming STT bridge");

    let mut child = Command::new(&python)
        .arg(&script)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("Failed to spawn Earlybird bridge ({python})"))?;

    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Earlybird stdout unavailable"))?;

    tokio::spawn(async move {
        let mut lines = BufReader::new(stdout).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let Ok(v) = serde_json::from_str::<serde_json::Value>(&line) else {
                continue;
            };
            let kind = v.get("type").and_then(|s| s.as_str()).unwrap_or("");
            match kind {
                "ready" => {
                    let model = v.get("model").and_then(|s| s.as_str()).unwrap_or("Earlybird-29M");
                    let _ = tx
                        .send(VoiceEvent::BackendChanged(format!("Earlybird Local STT ({model})")))
                        .await;
                }
                "status" => {
                    if let Some(m) = v.get("message").and_then(|s| s.as_str()) {
                        info!("{m}");
                    }
                }
                "level" => {
                    if !control.is_muted() {
                        let rms = v.get("rms").and_then(|f| f.as_f64()).unwrap_or(0.0) as f32;
                        let _ = tx.try_send(VoiceEvent::MicLevel(rms));
                    }
                }
                "word" => {
                    if control.is_muted() {
                        continue;
                    }
                    let text = v.get("text").and_then(|s| s.as_str()).unwrap_or("").to_string();
                    let _ = tx
                        .send(VoiceEvent::Partial {
                            stable: text,
                            tentative: String::new(),
                        })
                        .await;
                }
                "end" => {
                    if control.is_muted() {
                        continue;
                    }
                    let text = v.get("text").and_then(|s| s.as_str()).unwrap_or("").to_string();
                    if !text.trim().is_empty() {
                        let _ = tx.send(VoiceEvent::Segment { text }).await;
                    }
                }
                "error" => {
                    let msg = v.get("message").and_then(|s| s.as_str()).unwrap_or("unknown error");
                    warn!("Earlybird-29M error: {msg}");
                    break;
                }
                _ => {}
            }
        }
        let _ = child.kill().await;
    });

    Ok(())
}

/// Spawns `pw-record` (PipeWire native) or `parec` (PulseAudio compat) producing 16 kHz mono s16le PCM.
pub fn spawn_mic_pcm_process_pub() -> Result<tokio::process::Child> {
    spawn_mic_pcm_process()
}

pub fn compute_pcm16_rms_norm_pub(pcm: &[u8]) -> f32 {
    compute_pcm16_rms_norm(pcm)
}

fn spawn_mic_pcm_process() -> Result<tokio::process::Child> {
    if which_exists("pw-record") {
        let mut cmd = Command::new("pw-record");
        cmd.args([
            "--rate",
            "16000",
            "--channels",
            "1",
            "--format",
            "s16",
            "-",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
        return cmd.spawn().context("Failed to spawn pw-record");
    }

    if which_exists("parec") {
        let mut cmd = Command::new("parec");
        cmd.args([
            "--rate=16000",
            "--channels=1",
            "--format=s16le",
            "--latency-msec=40",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
        return cmd.spawn().context("Failed to spawn parec");
    }

    Err(anyhow!(
        "Neither pw-record nor parec found on PATH for microphone capture"
    ))
}

fn spawn_direct_mic_worker(control: VoiceControl, tx: mpsc::Sender<VoiceEvent>) -> Result<()> {
    let mut child = spawn_mic_pcm_process()?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Mic capture stdout unavailable"))?;

    tokio::spawn(async move {
        let _ = tx
            .send(VoiceEvent::BackendChanged(
                "Direct Mic → Gemini Live Audio".to_string(),
            ))
            .await;

        // 40ms chunks at 16 kHz, 16-bit mono = 1280 bytes (Google Gemini Live best practice: 20-40ms)
        let mut buf = vec![0u8; 1280];
        loop {
            match stdout.read_exact(&mut buf).await {
                Ok(_) => {
                    if control.is_muted() {
                        let _ = tx.try_send(VoiceEvent::MicLevel(0.0));
                        continue;
                    }
                    let rms_norm = compute_pcm16_rms_norm(&buf);
                    if tx
                        .send(VoiceEvent::RawAudioPcm16k {
                            pcm: buf.clone(),
                            rms_norm,
                        })
                        .await
                        .is_err()
                    {
                        break;
                    }
                }
                Err(err) => {
                    warn!("Direct microphone stream ended: {err}");
                    break;
                }
            }
        }
        let _ = child.kill().await;
    });

    Ok(())
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
struct CreateStreamBody {
    sample_format: &'static str,
    sample_rate: u32,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct CreateStreamResponse {
    id: u64,
    owner_token: String,
    model: String,
    partials: bool,
}

#[derive(Deserialize)]
#[serde(tag = "type", rename_all = "lowercase")]
enum HexStreamSseEvent {
    Ready {
        model: String,
    },
    Partial {
        stable: String,
        tentative: String,
    },
    Segment {
        text: String,
    },
    Final {
        text: String,
    },
    Error {
        code: String,
        #[serde(default)]
        message: String,
    },
    Cancelled,
}

async fn spawn_hex_stream_worker(
    disc: HexDiscovery,
    control: VoiceControl,
    tx: mpsc::Sender<VoiceEvent>,
) -> Result<()> {
    let client = Client::new();
    let base = format!("http://127.0.0.1:{}", disc.port);

    let create_body = serde_json::to_vec(&CreateStreamBody {
        sample_format: "s16le",
        sample_rate: 16000,
    })?;

    let created: CreateStreamResponse = client
        .post(format!("{base}/streams"))
        .bearer_auth(&disc.token)
        .header("Content-Type", "application/json")
        .header("Content-Length", create_body.len())
        .body(create_body)
        .send()
        .await
        .context("Failed to create Hex /streams session")?
        .error_for_status()
        .context("Hex rejected /streams creation")?
        .json()
        .await?;

    info!(
        stream_id = created.id,
        model = created.model,
        partials = created.partials,
        "Connected to Hex live transcription stream"
    );

    let _ = tx
        .send(VoiceEvent::BackendChanged(format!(
            "Hex Local STT ({})",
            created.model
        )))
        .await;

    // 1. Spawn SSE event reader task
    let sse_client = client.clone();
    let sse_url = format!("{base}/streams/{}/events", created.id);
    let sse_bearer = disc.token.clone();
    let sse_owner = created.owner_token.clone();
    let sse_tx = tx.clone();

    tokio::spawn(async move {
        let resp = match sse_client
            .get(&sse_url)
            .bearer_auth(&sse_bearer)
            .header("X-Hex-Stream-Token", &sse_owner)
            .send()
            .await
        {
            Ok(r) => r,
            Err(err) => {
                warn!("Hex SSE connection failed: {err}");
                return;
            }
        };

        let mut bytes_stream = resp.bytes_stream();
        let mut line_buf = String::new();

        while let Some(chunk_res) = bytes_stream.next().await {
            let Ok(chunk) = chunk_res else {
                break;
            };
            let text = String::from_utf8_lossy(&chunk);
            if line_buf.len() + text.len() > 256 * 1024 {
                warn!("Hex SSE line buffer exceeded 256 KiB; resetting stream buffer");
                line_buf.clear();
                continue;
            }
            line_buf.push_str(&text);

            while let Some(nl) = line_buf.find('\n') {
                let line = line_buf[..nl].trim().to_string();
                line_buf.drain(..=nl);
                if let Some(payload) = line.strip_prefix("data:") {
                    let payload = payload.trim();
                    match serde_json::from_str::<HexStreamSseEvent>(payload) {
                        Ok(HexStreamSseEvent::Ready { model }) => {
                            debug!(model, "Hex stream ready");
                        }
                        Ok(HexStreamSseEvent::Partial { stable, tentative }) => {
                            let _ = sse_tx
                                .send(VoiceEvent::Partial { stable, tentative })
                                .await;
                        }
                        Ok(HexStreamSseEvent::Segment { text }) => {
                            if !text.trim().is_empty() {
                                let _ = sse_tx.send(VoiceEvent::Segment { text }).await;
                            }
                        }
                        Ok(HexStreamSseEvent::Final { text }) => {
                            if !text.trim().is_empty() {
                                let _ = sse_tx.send(VoiceEvent::Final { text }).await;
                            }
                            return;
                        }
                        Ok(HexStreamSseEvent::Error { code, message }) => {
                            warn!("Hex stream error ({code}): {message}");
                            return;
                        }
                        Ok(HexStreamSseEvent::Cancelled) => return,
                        Err(err) => debug!("Unparsed Hex SSE payload: {err} ({payload})"),
                    }
                }
            }
        }
    });

    // 2. Spawn mic PCM pusher + lease heartbeat task
    let mut mic_child = spawn_mic_pcm_process()?;
    let mut stdout = mic_child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Mic capture stdout unavailable"))?;

    let audio_url = format!("{base}/streams/{}/audio", created.id);
    let hb_url = format!("{base}/streams/{}/heartbeat", created.id);
    let cancel_url = format!("{base}/streams/{}/cancel", created.id);

    tokio::spawn(async move {
        // 160ms chunks at 16 kHz s16le mono = 5120 bytes (Hex recommends 100ms - 1s requests)
        let mut buf = vec![0u8; 5120];
        let mut last_hb = tokio::time::Instant::now();

        loop {
            if tx.is_closed() {
                break;
            }
            match stdout.read_exact(&mut buf).await {
                Ok(_) => {
                    if control.is_muted() {
                        if last_hb.elapsed() >= Duration::from_secs(4) {
                            let _ = client
                                .post(&hb_url)
                                .bearer_auth(&disc.token)
                                .header("X-Hex-Stream-Token", &created.owner_token)
                                .header("Content-Length", 0)
                                .send()
                                .await;
                            last_hb = tokio::time::Instant::now();
                        }
                        continue;
                    }

                    let rms_norm = compute_pcm16_rms_norm(&buf);
                    let _ = tx.try_send(VoiceEvent::LocalAcousticPcm {
                        pcm: buf.clone(),
                        rms_norm,
                    });
                    let res = client
                        .post(&audio_url)
                        .bearer_auth(&disc.token)
                        .header("X-Hex-Stream-Token", &created.owner_token)
                        .header("Content-Type", "application/octet-stream")
                        .header("Content-Length", buf.len())
                        .body(buf.clone())
                        .send()
                        .await;
                    if let Err(err) = res {
                        warn!("Failed pushing audio to Hex /streams: {err}");
                        break;
                    }
                    last_hb = tokio::time::Instant::now();
                }
                Err(err) => {
                    warn!("Mic reader stopped: {err}");
                    break;
                }
            }
        }

        let _ = client
            .post(&cancel_url)
            .bearer_auth(&disc.token)
            .header("X-Hex-Stream-Token", &created.owner_token)
            .header("Content-Length", 0)
            .send()
            .await;
        let _ = mic_child.kill().await;
    });

    Ok(())
}

/// Normalized 0.0..=1.0 loudness from 16-bit signed LE PCM samples (boosted gently for speech).
fn compute_pcm16_rms_norm(pcm: &[u8]) -> f32 {
    if pcm.len() < 2 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for chunk in pcm.chunks_exact(2) {
        let s = i16::from_le_bytes([chunk[0], chunk[1]]) as f64 / 32768.0;
        sum_sq += s * s;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let rms = (sum_sq / (count as f64)).sqrt() as f32;
    // Map typical conversational speech RMS (~0.01 - 0.15) smoothly to 0.0..=1.0
    (rms * 8.0).clamp(0.0, 1.0)
}

pub fn which_exists(bin: &str) -> bool {
    std::env::var_os("PATH")
        .map(|paths| {
            std::env::split_paths(&paths).any(|dir| {
                let candidate = dir.join(bin);
                candidate.is_file()
            })
        })
        .unwrap_or(false)
}
