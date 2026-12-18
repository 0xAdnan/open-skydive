use crate::config::VoiceSource;
use anyhow::{Context, Result, anyhow};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::process::Command;
use tokio::sync::mpsc;

#[derive(Debug, Clone)]
pub enum VoiceEvent {
    /// Live streaming partial transcript (from embedded CPU Sherpa STT).
    Partial { stable: String, tentative: String },
    /// Completed spoken utterance ready for fast-path or VLM dispatch.
    Segment { text: String },
    /// Local-only 16 kHz PCM chunk fed to on-device snap/clap DSP & HUD meter.
    LocalAcousticPcm { pcm: Vec<u8>, rms_norm: f32 },
    /// Live microphone level (0.0..=1.0) for the HUD waveform meter.
    MicLevel(f32),
    /// Non-transcript HUD status hint (e.g. "Listening...", "Transcribing...") that never triggers commands.
    StatusHint(String),
    /// Active voice backend notification for the HUD.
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

/// Start the selected local voice pipeline:
/// - `Whisper`: adaptive VAD + in-memory WAV posted to any local/SSH-tunneled `whisper-server`.
/// - `Sherpa`: embedded pure-Rust CPU streaming STT (`Zipformer-EN-20M` int8, zero GPU).
/// - `Disabled`: keyboard-only mode via the floating command capsule or terminal.
pub async fn spawn_voice_pipeline(
    source: VoiceSource,
    whisper_url: &str,
    control: VoiceControl,
) -> Result<mpsc::Receiver<VoiceEvent>> {
    let (tx, rx) = mpsc::channel::<VoiceEvent>(32);

    match source {
        VoiceSource::Whisper => {
            crate::stt_http::spawn_whisper_worker(whisper_url.to_string(), control, tx).await?;
        }
        VoiceSource::Sherpa => {
            crate::stt_local::spawn_sherpa_worker(control, tx).await?;
        }
        VoiceSource::Disabled => {
            let _ = tx
                .send(VoiceEvent::BackendChanged("Text-only mode".to_string()))
                .await;
        }
    }

    Ok(rx)
}

/// Spawns `pw-record` (PipeWire native) or `parec` (PulseAudio compat) producing 16 kHz mono s16le PCM.
pub fn spawn_mic_pcm_process_pub() -> Result<tokio::process::Child> {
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

/// Normalized 0.0..=1.0 loudness from 16-bit signed LE PCM samples (boosted gently for speech).
pub fn compute_pcm16_rms_norm_pub(pcm: &[u8]) -> f32 {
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
