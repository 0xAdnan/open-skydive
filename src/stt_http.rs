use crate::brain::http_vlm::validate_http_endpoint;
use crate::voice::{VoiceControl, VoiceEvent, compute_pcm16_rms_norm_pub, spawn_mic_pcm_process_pub};
use anyhow::{Result, anyhow};
use reqwest::Client;
use serde_json::Value;
use std::collections::VecDeque;
use std::time::Duration;
use tokio::io::AsyncReadExt;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

const SAMPLE_RATE: u32 = 16_000;
const CHUNK_BYTES: usize = 1280; // 40 ms @ 16 kHz mono s16le
const PRE_SPEECH_CHUNKS: usize = 8; // 320 ms pre-roll so first syllable is never clipped
const SILENCE_HANGOVER_CHUNKS: usize = 15; // 600 ms trailing silence ends utterance
const MIN_SPEECH_CHUNKS: usize = 5; // 200 ms minimum speech to send
const MAX_UTTERANCE_CHUNKS: usize = 375; // 15 s safety cap

/// Pure-Rust adaptive energy VAD that segments 40ms PCM frames into complete spoken utterances.
struct SpeechSegmenter {
    noise_floor: f32,
    pre_roll: VecDeque<Vec<u8>>,
    speaking: bool,
    consecutive_loud: usize,
    consecutive_quiet: usize,
    speech_chunks: usize,
    utterance_chunks: usize,
    utterance_pcm: Vec<u8>,
}

impl SpeechSegmenter {
    fn new() -> Self {
        Self {
            noise_floor: 0.025,
            pre_roll: VecDeque::with_capacity(PRE_SPEECH_CHUNKS + 1),
            speaking: false,
            consecutive_loud: 0,
            consecutive_quiet: 0,
            speech_chunks: 0,
            utterance_chunks: 0,
            utterance_pcm: Vec::with_capacity(CHUNK_BYTES * 64),
        }
    }

    fn reset(&mut self) {
        self.speaking = false;
        self.consecutive_loud = 0;
        self.consecutive_quiet = 0;
        self.speech_chunks = 0;
        self.utterance_chunks = 0;
        self.utterance_pcm.clear();
        self.pre_roll.clear();
    }

    /// Feed one 40ms PCM chunk and its normalized RMS (0.0..=1.0).
    /// Returns `(started_now, finished_utterance_pcm)`.
    fn push(&mut self, chunk: &[u8], rms_norm: f32) -> (bool, Option<Vec<u8>>) {
        let start_thresh = (self.noise_floor * 2.5).clamp(0.08, 0.45);
        let cont_thresh = (self.noise_floor * 1.7).clamp(0.05, 0.30);

        if !self.speaking {
            // Update ambient noise floor slowly when quiet
            if rms_norm < start_thresh {
                self.noise_floor = (self.noise_floor * 0.96 + rms_norm * 0.04).clamp(0.005, 0.25);
                self.consecutive_loud = 0;
            } else {
                self.consecutive_loud += 1;
            }

            if self.pre_roll.len() >= PRE_SPEECH_CHUNKS {
                self.pre_roll.pop_front();
            }
            self.pre_roll.push_back(chunk.to_vec());

            if self.consecutive_loud >= 2 {
                self.speaking = true;
                self.consecutive_quiet = 0;
                self.speech_chunks = self.consecutive_loud;
                self.utterance_chunks = 0;
                self.utterance_pcm.clear();
                for prev in self.pre_roll.drain(..) {
                    self.utterance_pcm.extend_from_slice(&prev);
                    self.utterance_chunks += 1;
                }
                return (true, None);
            }
            return (false, None);
        }

        // Currently speaking
        self.utterance_pcm.extend_from_slice(chunk);
        self.utterance_chunks += 1;

        if rms_norm >= cont_thresh {
            self.consecutive_quiet = 0;
            self.speech_chunks += 1;
        } else {
            self.consecutive_quiet += 1;
        }

        if self.consecutive_quiet >= SILENCE_HANGOVER_CHUNKS
            || self.utterance_chunks >= MAX_UTTERANCE_CHUNKS
        {
            let enough_speech = self.speech_chunks >= MIN_SPEECH_CHUNKS;
            let pcm = if enough_speech {
                Some(std::mem::take(&mut self.utterance_pcm))
            } else {
                self.utterance_pcm.clear();
                None
            };
            self.speaking = false;
            self.consecutive_loud = 0;
            self.consecutive_quiet = 0;
            self.speech_chunks = 0;
            self.utterance_chunks = 0;
            return (false, pcm);
        }

        (false, None)
    }
}

/// Encode 16 kHz mono signed 16-bit LE PCM into an in-memory RIFF/WAV buffer.
pub fn encode_wav_16k_mono(pcm: &[u8]) -> Vec<u8> {
    let data_len = pcm.len() as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = SAMPLE_RATE * 2;
    let mut wav = Vec::with_capacity(44 + pcm.len());
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&riff_len.to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM fmt chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SAMPLE_RATE.to_le_bytes());
    wav.extend_from_slice(&byte_rate.to_le_bytes());
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    wav.extend_from_slice(pcm);
    wav
}

fn build_whisper_multipart(wav: &[u8], boundary: &str) -> Vec<u8> {
    let mut body = Vec::with_capacity(wav.len() + 512);
    body.extend_from_slice(
        format!(
            "--{boundary}\r\n\
             Content-Disposition: form-data; name=\"file\"; filename=\"speech.wav\"\r\n\
             Content-Type: audio/wav\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(wav);
    body.extend_from_slice(
        format!(
            "\r\n--{boundary}\r\n\
             Content-Disposition: form-data; name=\"response_format\"\r\n\r\n\
             json\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"temperature\"\r\n\r\n\
             0.0\r\n\
             --{boundary}\r\n\
             Content-Disposition: form-data; name=\"no_timestamps\"\r\n\r\n\
             true\r\n\
             --{boundary}--\r\n"
        )
        .as_bytes(),
    );
    body
}

/// Filter out Whisper silence/non-speech artifacts (e.g. `[BLANK_AUDIO]`, `(music)`, lone `.`).
pub fn clean_whisper_transcript(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut in_bracket = false;
    let mut in_paren = false;
    for ch in raw.chars() {
        match ch {
            '[' => in_bracket = true,
            ']' => in_bracket = false,
            '(' => in_paren = true,
            ')' => in_paren = false,
            _ if !in_bracket && !in_paren => out.push(ch),
            _ => {}
        }
    }
    let normalized = out.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = normalized
        .trim_matches(|c: char| c.is_whitespace() || matches!(c, '.' | ',' | '-' | '_' | '!' | '?'))
        .trim();
    if trimmed.len() < 2 || !trimmed.chars().any(|c| c.is_alphanumeric()) {
        return None;
    }
    let lower = trimmed.to_lowercase();
    if matches!(
        lower.as_str(),
        "you" | "thank you" | "thanks" | "thanks for watching" | "bye" | "hmm" | "uh"
    ) {
        return None;
    }
    Some(normalized)
}

/// Spawn PipeWire mic capture -> local adaptive VAD -> HTTP whisper.cpp server (e.g. GPU via SSH tunnel).
pub async fn spawn_whisper_worker(
    whisper_url: String,
    control: VoiceControl,
    tx: mpsc::Sender<VoiceEvent>,
) -> Result<()> {
    validate_http_endpoint(&whisper_url)?;
    let mut mic_child = spawn_mic_pcm_process_pub()?;
    let mut stdout = mic_child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("Mic capture stdout unavailable"))?;

    let client = Client::builder()
        .timeout(Duration::from_secs(20))
        .build()?;

    info!(url = %whisper_url, "Starting Whisper HTTP STT pipeline");
    let _ = tx
        .send(VoiceEvent::BackendChanged(
            "Whisper Large-v3-Turbo (GPU)".to_string(),
        ))
        .await;

    // Channel of finalized speech utterances -> serialized HTTP transcription worker
    let (utt_tx, mut utt_rx) = mpsc::channel::<Vec<u8>>(8);
    let tx_http = tx.clone();
    let url_http = whisper_url.clone();
    tokio::spawn(async move {
        const BOUNDARY: &str = "----OpenSkydiveWhisperBoundary7a9f";
        while let Some(pcm) = utt_rx.recv().await {
            let wav = encode_wav_16k_mono(&pcm);
            let body = build_whisper_multipart(&wav, BOUNDARY);
            let content_type = format!("multipart/form-data; boundary={BOUNDARY}");

            let _ = tx_http
                .send(VoiceEvent::StatusHint("Transcribing...".to_string()))
                .await;

            match client
                .post(&url_http)
                .header(reqwest::header::CONTENT_TYPE, content_type)
                .body(body)
                .send()
                .await
            {
                Ok(resp) if resp.status().is_success() => match resp.json::<Value>().await {
                    Ok(val) => {
                        let raw_text = val.get("text").and_then(|t| t.as_str()).unwrap_or("");
                        debug!(raw = %raw_text, "Whisper raw transcript");
                        if let Some(clean) = clean_whisper_transcript(raw_text) {
                            if tx_http.send(VoiceEvent::Segment { text: clean }).await.is_err() {
                                break;
                            }
                        } else {
                            let _ = tx_http
                                .send(VoiceEvent::StatusHint("Ready".to_string()))
                                .await;
                        }
                    }
                    Err(err) => warn!("Whisper JSON parse error: {err}"),
                },
                Ok(resp) => {
                    warn!("Whisper server HTTP {}", resp.status());
                }
                Err(err) => {
                    warn!("Whisper server unreachable ({url_http}): {err}");
                }
            }
        }
    });

    // Mic reader + adaptive VAD loop
    tokio::spawn(async move {
        let mut buf = vec![0u8; CHUNK_BYTES];
        let mut vad = SpeechSegmenter::new();

        loop {
            match stdout.read_exact(&mut buf).await {
                Ok(_) => {
                    if control.is_muted() {
                        vad.reset();
                        let _ = tx.try_send(VoiceEvent::MicLevel(0.0));
                        continue;
                    }
                    let rms_norm = compute_pcm16_rms_norm_pub(&buf);
                    let _ = tx.try_send(VoiceEvent::LocalAcousticPcm {
                        pcm: buf.clone(),
                        rms_norm,
                    });

                    let (started, finished_pcm) = vad.push(&buf, rms_norm);
                    if started {
                        let _ = tx.try_send(VoiceEvent::StatusHint("Listening...".to_string()));
                    }
                    if let Some(pcm) = finished_pcm {
                        if utt_tx.try_send(pcm).is_err() {
                            debug!("Dropping utterance because Whisper queue is full");
                        }
                    }
                }
                Err(err) => {
                    warn!("Whisper mic reader ended: {err}");
                    break;
                }
            }
        }
        let _ = mic_child.kill().await;
    });

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_valid_16k_mono_wav_header() {
        let pcm = vec![0u8; 640];
        let wav = encode_wav_16k_mono(&pcm);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(wav.len(), 44 + 640);
        assert_eq!(u32::from_le_bytes(wav[40..44].try_into().unwrap()), 640);
    }

    #[test]
    fn cleans_whisper_blank_audio_and_keeps_commands() {
        assert_eq!(clean_whisper_transcript(" [BLANK_AUDIO] \n"), None);
        assert_eq!(clean_whisper_transcript(" .\n"), None);
        assert_eq!(clean_whisper_transcript(" (music) "), None);
        assert_eq!(
            clean_whisper_transcript("  Open Brave and search for CUDA. \n"),
            Some("Open Brave and search for CUDA.".to_string())
        );
    }

    #[test]
    fn vad_segments_speech_and_trailing_silence() {
        let mut vad = SpeechSegmenter::new();
        let quiet = vec![0u8; CHUNK_BYTES];
        let loud = vec![100u8; CHUNK_BYTES];

        // Quiet ambient frames
        for _ in 0..10 {
            let (started, done) = vad.push(&quiet, 0.02);
            assert!(!started);
            assert!(done.is_none());
        }
        // Speech burst (10 chunks = 400 ms)
        let mut saw_start = false;
        for _ in 0..10 {
            let (started, done) = vad.push(&loud, 0.35);
            if started {
                saw_start = true;
            }
            assert!(done.is_none());
        }
        assert!(saw_start);

        // Trailing silence triggers utterance completion
        let mut emitted = None;
        for _ in 0..(SILENCE_HANGOVER_CHUNKS + 2) {
            let (_, done) = vad.push(&quiet, 0.015);
            if done.is_some() {
                emitted = done;
                break;
            }
        }
        let pcm = emitted.expect("expected finalized speech PCM");
        assert!(pcm.len() >= CHUNK_BYTES * 10);
    }

    #[test]
    fn vad_discards_brief_non_speech_click_blip() {
        let mut vad = SpeechSegmenter::new();
        let quiet = vec![0u8; CHUNK_BYTES];
        let blip = vec![100u8; CHUNK_BYTES];

        for _ in 0..5 {
            let _ = vad.push(&quiet, 0.02);
        }
        // Only 2 loud chunks (80ms) — shorter than MIN_SPEECH_CHUNKS (200ms)
        let _ = vad.push(&blip, 0.4);
        let _ = vad.push(&blip, 0.4);
        for _ in 0..(SILENCE_HANGOVER_CHUNKS + 2) {
            let (_, done) = vad.push(&quiet, 0.015);
            assert!(done.is_none(), "brief 80ms noise blip should be discarded");
        }
    }
}
