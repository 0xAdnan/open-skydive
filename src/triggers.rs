use crate::brain::DesktopAction;
use crate::config::Config;
use anyhow::{Result, anyhow};
use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use tracing::{debug, info, warn};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TriggerKind {
    /// Single sharp finger snap (high-frequency short impulse).
    Snap,
    /// Two finger snaps within 700ms.
    DoubleSnap,
    /// Loud hand clap (broadband short impulse).
    Clap,
    /// Custom spoken phrase trigger matched against live transcript.
    Phrase,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TriggerRule {
    pub id: String,
    pub kind: TriggerKind,
    #[serde(default)]
    pub phrase: Option<String>,
    pub label: String,
    pub action: DesktopAction,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AcousticGesture {
    Snap,
    DoubleSnap,
    Clap,
}

/// Real-time pure-Rust DSP detector for finger snaps and claps on 16 kHz mono s16le PCM.
/// Runs in <50 µs per 40ms chunk with zero ML dependencies and zero cloud round-trip.
pub struct AcousticDetector {
    noise_floor_rms: f32,
    prev_chunk_loud: bool,
    last_impulse_at: Option<Instant>,
    pending_single_snap_at: Option<Instant>,
    last_fired_at: Option<Instant>,
}

impl AcousticDetector {
    pub fn new() -> Self {
        Self {
            noise_floor_rms: 0.015,
            prev_chunk_loud: false,
            last_impulse_at: None,
            pending_single_snap_at: None,
            last_fired_at: None,
        }
    }

    /// Analyze one 16 kHz mono s16le PCM chunk (~40ms = 640 samples).
    /// Returns a detected acoustic gesture if an impulse matches snap/double-snap/clap.
    pub fn process_chunk(
        &mut self,
        pcm: &[u8],
        now: Instant,
        has_double_snap_rule: bool,
    ) -> Option<AcousticGesture> {
        // Flush a pending single snap if double-snap window (420ms) elapsed without a second snap
        if let Some(pending) = self.pending_single_snap_at {
            if now.duration_since(pending) >= Duration::from_millis(420) {
                self.pending_single_snap_at = None;
                self.last_fired_at = Some(now);
                return Some(AcousticGesture::Snap);
            }
        }

        if pcm.len() < 64 {
            return None;
        }

        // Respect post-trigger cooldown so one gesture never double-fires
        if let Some(fired) = self.last_fired_at {
            if now.duration_since(fired) < Duration::from_millis(650) {
                return None;
            }
        }

        let mut samples = Vec::with_capacity(pcm.len() / 2);
        let mut peak: f32 = 0.0;
        let mut sum_sq: f64 = 0.0;
        let mut zero_crossings: u32 = 0;
        let mut high_diff_sq: f64 = 0.0;
        let mut prev: f32 = 0.0;

        for (idx, chunk) in pcm.chunks_exact(2).enumerate() {
            let s = (i16::from_le_bytes([chunk[0], chunk[1]]) as f32) / 32768.0;
            let abs = s.abs();
            if abs > peak {
                peak = abs;
            }
            sum_sq += (s as f64) * (s as f64);
            if idx > 0 {
                if (s >= 0.0 && prev < 0.0) || (s < 0.0 && prev >= 0.0) {
                    zero_crossings += 1;
                }
                let d = s - prev;
                high_diff_sq += (d as f64) * (d as f64);
            }
            prev = s;
            samples.push(s);
        }

        let n = samples.len() as f32;
        let rms = ((sum_sq / (samples.len() as f64)).sqrt()) as f32;
        let crest_factor = if rms > 1e-5 { peak / rms } else { 0.0 };
        let zcr = (zero_crossings as f32) / n;
        let hf_ratio = if sum_sq > 1e-9 {
            (high_diff_sq / sum_sq) as f32
        } else {
            0.0
        };

        // Check if energy is concentrated in a sharp transient (short attack/decay inside the 40ms window)
        let is_loud_transient = peak >= 0.14
            && peak >= (self.noise_floor_rms * 4.5).max(0.14)
            && crest_factor >= 3.2
            && !self.prev_chunk_loud;

        // Slowly adapt ambient noise floor when not in a transient
        if !is_loud_transient {
            self.noise_floor_rms = (self.noise_floor_rms * 0.94 + rms * 0.06).clamp(0.004, 0.08);
        }
        self.prev_chunk_loud = rms > (self.noise_floor_rms * 3.0).max(0.07);

        if !is_loud_transient {
            return None;
        }

        // Distinguish finger snap (crisp high-frequency transient, high hf_ratio/zcr) vs clap (louder/broader)
        let is_snap_like = hf_ratio >= 0.35 || zcr >= 0.14;
        debug!(
            peak,
            rms,
            crest_factor,
            zcr,
            hf_ratio,
            is_snap_like,
            "Acoustic transient detected"
        );

        if is_snap_like {
            if let Some(prev_imp) = self.last_impulse_at {
                let dt = now.duration_since(prev_imp);
                if dt >= Duration::from_millis(90) && dt <= Duration::from_millis(550) {
                    self.last_impulse_at = None;
                    self.pending_single_snap_at = None;
                    self.last_fired_at = Some(now);
                    return Some(AcousticGesture::DoubleSnap);
                }
            }
            self.last_impulse_at = Some(now);
            if has_double_snap_rule {
                // Hold briefly to see if a second snap arrives
                self.pending_single_snap_at = Some(now);
                return None;
            }
            self.last_fired_at = Some(now);
            return Some(AcousticGesture::Snap);
        }

        // Broader impulsive sound (clap)
        if peak >= 0.22 && crest_factor >= 3.0 {
            self.last_fired_at = Some(now);
            return Some(AcousticGesture::Clap);
        }

        None
    }
}

/// Manages on-the-fly user rules (snap, double_snap, clap, phrase) persisted at
/// `~/.config/open-skydive/triggers.json` (mode 0600).
pub struct TriggerStore {
    rules: Vec<TriggerRule>,
    last_phrase_fired: Option<(String, Instant)>,
}

impl TriggerStore {
    pub fn load() -> Self {
        let Ok(path) = Self::store_path() else {
            return Self {
                rules: Vec::new(),
                last_phrase_fired: None,
            };
        };
        if !path.exists() {
            return Self {
                rules: Vec::new(),
                last_phrase_fired: None,
            };
        }
        match fs::read_to_string(&path).and_then(|s| {
            serde_json::from_str::<Vec<TriggerRule>>(&s)
                .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))
        }) {
            Ok(rules) => {
                if !rules.is_empty() {
                    info!(count = rules.len(), "Loaded saved on-the-fly triggers");
                }
                Self {
                    rules,
                    last_phrase_fired: None,
                }
            }
            Err(err) => {
                warn!("Could not load triggers.json ({err}); starting empty");
                Self {
                    rules: Vec::new(),
                    last_phrase_fired: None,
                }
            }
        }
    }

    fn store_path() -> Result<PathBuf> {
        Ok(Config::config_dir()?.join("triggers.json"))
    }

    fn save(&self) -> Result<()> {
        let dir = Config::config_dir()?;
        fs::create_dir_all(&dir)?;
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        let path = Self::store_path()?;
        let json = serde_json::to_string_pretty(&self.rules)?;
        fs::write(&path, json)?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        Ok(())
    }

    pub fn add_rule(&mut self, rule: TriggerRule) -> Result<TriggerRule> {
        // Replace existing rule for the same acoustic gesture (snap / double_snap / clap)
        // or same phrase so redefining "when I snap..." updates cleanly instead of piling up.
        self.rules.retain(|existing| match (existing.kind, rule.kind) {
            (TriggerKind::Phrase, TriggerKind::Phrase) => {
                existing.phrase.as_deref().map(str::to_lowercase)
                    != rule.phrase.as_deref().map(str::to_lowercase)
            }
            (a, b) => a != b,
        });
        self.rules.push(rule.clone());
        let _ = self.save();
        Ok(rule)
    }

    pub fn remove(&mut self, id: Option<&str>, kind: Option<TriggerKind>, all: bool) -> usize {
        let before = self.rules.len();
        if all {
            self.rules.clear();
        } else {
            self.rules.retain(|r| {
                if let Some(target_id) = id {
                    if r.id == target_id || r.label.eq_ignore_ascii_case(target_id) {
                        return false;
                    }
                }
                if let Some(k) = kind {
                    if r.kind == k {
                        return false;
                    }
                }
                true
            });
        }
        let removed = before.saturating_sub(self.rules.len());
        if removed > 0 {
            let _ = self.save();
        }
        removed
    }

    pub fn list(&self) -> &[TriggerRule] {
        &self.rules
    }

    pub fn has_acoustic_rules(&self) -> bool {
        self.rules.iter().any(|r| {
            matches!(
                r.kind,
                TriggerKind::Snap | TriggerKind::DoubleSnap | TriggerKind::Clap
            )
        })
    }

    pub fn has_double_snap_rule(&self) -> bool {
        self.rules
            .iter()
            .any(|r| r.kind == TriggerKind::DoubleSnap)
    }

    pub fn match_acoustic(&self, gesture: AcousticGesture) -> Option<TriggerRule> {
        let want = match gesture {
            AcousticGesture::Snap => TriggerKind::Snap,
            AcousticGesture::DoubleSnap => TriggerKind::DoubleSnap,
            AcousticGesture::Clap => TriggerKind::Clap,
        };
        // Prefer exact match first; fall back across snap/clap if only one acoustic kind is configured
        // (built-in laptop mics often roll off >4kHz, making snaps look clap-like or vice versa).
        self.rules
            .iter()
            .find(|r| r.kind == want)
            .cloned()
            .or_else(|| match gesture {
                AcousticGesture::DoubleSnap => {
                    self.rules.iter().find(|r| r.kind == TriggerKind::Snap).cloned()
                }
                AcousticGesture::Clap => {
                    self.rules.iter().find(|r| r.kind == TriggerKind::Snap).cloned()
                }
                AcousticGesture::Snap => {
                    self.rules.iter().find(|r| r.kind == TriggerKind::Clap).cloned()
                }
            })
    }

    pub fn match_phrase(&mut self, spoken: &str) -> Option<TriggerRule> {
        let lower = spoken.to_lowercase();
        // Don't fire a phrase rule while the user is actively setting or deleting a trigger
        if lower.contains("when i say")
            || lower.contains("when i snap")
            || lower.contains("whenever i ")
            || lower.contains("every time i ")
            || lower.contains("remove trigger")
            || lower.contains("delete trigger")
        {
            return None;
        }
        let now = Instant::now();
        for rule in &self.rules {
            if rule.kind == TriggerKind::Phrase {
                if let Some(phrase) = &rule.phrase {
                    let p = phrase.trim().to_lowercase();
                    if !p.is_empty() && lower.contains(&p) {
                        if let Some((last_id, last_t)) = &self.last_phrase_fired {
                            if last_id == &rule.id && now.duration_since(*last_t) < Duration::from_secs(4) {
                                return None;
                            }
                        }
                        self.last_phrase_fired = Some((rule.id.clone(), now));
                        return Some(rule.clone());
                    }
                }
            }
        }
        None
    }

    pub fn prompt_summary(&self) -> String {
        if self.rules.is_empty() {
            return String::new();
        }
        self.rules
            .iter()
            .map(|r| {
                let trig = match r.kind {
                    TriggerKind::Snap => "snap".to_string(),
                    TriggerKind::DoubleSnap => "double_snap".to_string(),
                    TriggerKind::Clap => "clap".to_string(),
                    TriggerKind::Phrase => {
                        format!("phrase '{}'", r.phrase.as_deref().unwrap_or(""))
                    }
                };
                format!("- [{}] on {} -> {}", r.id, trig, r.label)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// Build a safe DesktopAction from tool arguments (`action_kind` + `target`).
pub fn build_trigger_action(action_kind: &str, target: &str) -> Result<DesktopAction> {
    let t = target.trim().to_string();
    if t.is_empty() {
        return Err(anyhow!("Trigger action target cannot be empty"));
    }
    match action_kind.trim().to_lowercase().as_str() {
        "press_key" | "hotkey" | "shortcut" => Ok(DesktopAction::PressKey {
            keys: t,
            sensitive: false,
        }),
        "launch_app" | "open_app" => Ok(DesktopAction::LaunchApp { app: t }),
        "close_app" => Ok(DesktopAction::CloseApp { app: t }),
        "open_url" => Ok(DesktopAction::OpenUrl { url: t }),
        "open_folder" => Ok(DesktopAction::OpenFolder { path: t }),
        "open_file" => Ok(DesktopAction::OpenFile { path: t }),
        "volume_change" => {
            let delta = t
                .trim_end_matches('%')
                .parse::<i32>()
                .unwrap_or_else(|_| if t.to_lowercase().contains("down") { -10 } else { 10 })
                .clamp(-50, 50);
            Ok(DesktopAction::VolumeChange {
                delta_percent: delta,
            })
        }
        "volume_mute" | "mute" => {
            let lower = t.to_lowercase();
            let mute = !matches!(lower.as_str(), "false" | "0" | "unmute" | "off");
            Ok(DesktopAction::VolumeMute { mute })
        }
        "type_text" => Ok(DesktopAction::TypeText {
            text: t,
            x: None,
            y: None,
            clear_first: false,
            press_enter: false,
            sensitive: false,
        }),
        other => Err(anyhow!(
            "Unsupported trigger action_kind '{other}' (use press_key, launch_app, close_app, open_url, open_folder, open_file, volume_change, volume_mute, or type_text)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pcm_from_f32(samples: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(samples.len() * 2);
        for &s in samples {
            let v = (s.clamp(-1.0, 1.0) * 32767.0) as i16;
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    fn detects_sharp_finger_snap_impulse() {
        let mut det = AcousticDetector::new();
        let t0 = Instant::now();

        // 2 quiet baseline chunks
        let quiet = make_pcm_from_f32(&vec![0.005; 640]);
        assert!(det.process_chunk(&quiet, t0, false).is_none());
        assert!(det.process_chunk(&quiet, t0 + Duration::from_millis(40), false).is_none());

        // Sharp 8ms high-frequency finger-snap impulse inside a 40ms chunk
        let mut snap_samples = vec![0.005f32; 640];
        for i in 100..210 {
            let env = (-(i as f32 - 100.0) / 18.0).exp();
            // ~3.5 kHz oscillation (typical crisp snap)
            let wave = ((i as f32) * 1.4).sin();
            snap_samples[i] = 0.65 * env * wave;
        }
        let snap_pcm = make_pcm_from_f32(&snap_samples);
        let hit = det.process_chunk(&snap_pcm, t0 + Duration::from_millis(80), false);
        assert_eq!(hit, Some(AcousticGesture::Snap));
    }

    #[test]
    fn ignores_steady_speech_like_sine_wave() {
        let mut det = AcousticDetector::new();
        let t0 = Instant::now();
        // Continuous steady tone (low crest factor ~1.41, not an impulse)
        let speech: Vec<f32> = (0..640).map(|i| 0.25 * ((i as f32) * 0.12).sin()).collect();
        let pcm = make_pcm_from_f32(&speech);
        assert!(det.process_chunk(&pcm, t0, false).is_none());
        assert!(det.process_chunk(&pcm, t0 + Duration::from_millis(40), false).is_none());
    }

    #[test]
    fn detects_double_snap_within_window_and_builds_rich_actions() {
        let mut det = AcousticDetector::new();
        let t0 = Instant::now();
        let quiet = make_pcm_from_f32(&vec![0.005; 640]);
        assert!(det.process_chunk(&quiet, t0, true).is_none());

        let mut snap_samples = vec![0.005f32; 640];
        for i in 100..210 {
            let env = (-(i as f32 - 100.0) / 18.0).exp();
            snap_samples[i] = 0.65 * env * ((i as f32) * 1.4).sin();
        }
        let snap_pcm = make_pcm_from_f32(&snap_samples);

        // First snap held when double-snap rule exists
        assert!(det.process_chunk(&snap_pcm, t0 + Duration::from_millis(40), true).is_none());
        // Quiet gap clears prev_chunk_loud
        assert!(det.process_chunk(&quiet, t0 + Duration::from_millis(120), true).is_none());
        // Second snap within 90..550ms fires DoubleSnap
        let hit = det.process_chunk(&snap_pcm, t0 + Duration::from_millis(260), true);
        assert_eq!(hit, Some(AcousticGesture::DoubleSnap));

        // Rich trigger action builders
        assert!(matches!(
            build_trigger_action("volume_change", "-15").unwrap(),
            DesktopAction::VolumeChange { delta_percent: -15 }
        ));
        assert!(matches!(
            build_trigger_action("volume_mute", "true").unwrap(),
            DesktopAction::VolumeMute { mute: true }
        ));
        assert!(matches!(
            build_trigger_action("open_file", "Desktop/demo.mp4").unwrap(),
            DesktopAction::OpenFile { .. }
        ));
    }

    #[test]
    fn phrase_trigger_skips_rule_definition_and_matches_normal_speech() {
        let mut store = TriggerStore {
            rules: vec![TriggerRule {
                id: "phrase_1".to_string(),
                kind: TriggerKind::Phrase,
                phrase: Some("focus mode".to_string()),
                label: "Mute audio".to_string(),
                action: DesktopAction::VolumeMute { mute: true },
            }],
            last_phrase_fired: None,
        };
        assert!(store.match_phrase("when I say focus mode mute audio").is_none());
        assert!(store.match_phrase("every time I say focus mode mute").is_none());
        let hit = store.match_phrase("activate focus mode now");
        assert!(hit.is_some());
        // Cooldown prevents immediate double-fire
        assert!(store.match_phrase("focus mode").is_none());
    }

    #[test]
    fn acoustic_detector_runs_under_one_millisecond_per_chunk() {
        let mut det = AcousticDetector::new();
        let pcm = make_pcm_from_f32(&vec![0.01; 640]);
        let t0 = Instant::now();
        for i in 0..100 {
            let _ = det.process_chunk(&pcm, t0 + Duration::from_millis(i * 40), true);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(elapsed_ms < 100, "100 chunks (4s audio) took {elapsed_ms}ms");
    }
}
