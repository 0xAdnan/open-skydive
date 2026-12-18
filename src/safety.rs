use crate::brain::DesktopAction;
use crate::config::{BudgetConfig, SafetyConfig};
use std::time::{Duration, Instant};

/// Verdict returned by the real-time synchronous safety check before any action runs.
#[derive(Debug, Clone)]
pub enum SafetyVerdict {
    Allow,
    RequireConfirmation { reason: String },
    Block { reason: String },
}

/// Redact API keys, bearer tokens, and query secrets before writing any error or log string.
pub fn redact_secrets(input: &str) -> String {
    let mut out = input.to_string();
    // Redact ?key=... or &key=... query parameters
    for marker in ["?key=", "&key=", "access_token=", "Bearer ", "x-goog-api-key:"] {
        let mut search_from = 0;
        while let Some(rel) = out[search_from..].find(marker) {
            let start = search_from + rel + marker.len();
            let end = out[start..]
                .find(|c: char| c.is_whitespace() || c == '&' || c == '"' || c == '\'' || c == ')')
                .map(|i| start + i)
                .unwrap_or(out.len());
            if end > start {
                out.replace_range(start..end, "[REDACTED]");
                search_from = start + "[REDACTED]".len();
            } else {
                search_from = start;
            }
        }
    }
    // Redact Google AI Studio keys ("AIza..." and new 2026 "AQ....")
    for prefix in ["AIza", "AQ."] {
        let mut idx = 0;
        while let Some(rel) = out[idx..].find(prefix) {
            let start = idx + rel;
            let end = out[start..]
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.'))
                .map(|i| start + i)
                .unwrap_or(out.len());
            if end - start >= 20 {
                let replacement = format!("{prefix}[REDACTED]");
                out.replace_range(start..end, &replacement);
                idx = start + replacement.len();
            } else {
                idx = end;
            }
        }
    }
    out
}

/// Strip disallowed ASCII control characters and clamp length before injecting synthetic keystrokes.
pub fn sanitize_typed_text(text: &str) -> String {
    text.chars()
        .filter(|&c| c == '\n' || c == '\t' || !c.is_control())
        .take(2000)
        .collect()
}

/// Tracks sensitive-action gating, double-Escape emergency stop, human mouse takeover,
/// per-turn runaway action limits, and Skydive-style session budget thresholds.
pub struct SafetyGuard {
    safety: SafetyConfig,
    budget: BudgetConfig,
    #[allow(dead_code)]
    last_escape_at: Option<Instant>,
    last_synthetic_cursor: Option<(f64, f64)>,
    frames_sent: u64,
    last_notice_bucket: u64,
    fifty_percent_approved: bool,
    total_tokens: u64,
    actions_this_turn: u32,
    max_actions_per_turn: u32,
}

#[derive(Debug, Clone)]
pub enum BudgetEvent {
    Notice { percent: u64, frames: u64 },
    PauseAtHalf { percent: u64, frames: u64 },
    LimitReached { frames: u64 },
}

impl SafetyGuard {
    pub fn new(safety: SafetyConfig, budget: BudgetConfig) -> Self {
        Self {
            safety,
            budget,
            last_escape_at: None,
            last_synthetic_cursor: None,
            frames_sent: 0,
            last_notice_bucket: 0,
            fifty_percent_approved: false,
            total_tokens: 0,
            actions_this_turn: 0,
            max_actions_per_turn: 25,
        }
    }

    pub fn reset_turn_counter(&mut self) {
        self.actions_this_turn = 0;
    }

    /// Evaluate an action synchronously before executing it on the user's desktop.
    pub fn check_action(&mut self, action: &DesktopAction) -> SafetyVerdict {
        // Always reject empty/oversized/secret-exfiltrating text regardless of confirm_sensitive_actions
        if let DesktopAction::TypeText { text, .. } = action {
            if text.len() > 2000 {
                return SafetyVerdict::Block {
                    reason: "Refused typing >2000 characters in one action".to_string(),
                };
            }
            if text.contains("AIza")
                || text.contains("AQ.")
                || text.contains("BEGIN PRIVATE KEY")
                || text.contains("BEGIN OPENSSH PRIVATE KEY")
            {
                return SafetyVerdict::Block {
                    reason: "Blocked attempt to type API key or private key material".to_string(),
                };
            }
        }

        if !self.safety.confirm_sensitive_actions {
            return SafetyVerdict::Allow;
        }

        self.actions_this_turn += 1;
        if self.actions_this_turn > self.max_actions_per_turn {
            return SafetyVerdict::RequireConfirmation {
                reason: format!(
                    "Runaway-loop guard: exceeded {} actions in a single turn",
                    self.max_actions_per_turn
                ),
            };
        }

        match action {
            DesktopAction::Click {
                sensitive,
                description,
                ..
            } => {
                if *sensitive {
                    return SafetyVerdict::RequireConfirmation {
                        reason: format!(
                            "Model flagged sensitive click: {}",
                            if description.is_empty() {
                                "confirm before clicking"
                            } else {
                                description
                            }
                        ),
                    };
                }
                if let Some(word) = detect_sensitive_keyword(description) {
                    return SafetyVerdict::RequireConfirmation {
                        reason: format!("Sensitive click target (\"{word}\"): {description}"),
                    };
                }
                SafetyVerdict::Allow
            }
            DesktopAction::TypeText {
                text,
                press_enter,
                sensitive,
                ..
            } => {
                if *sensitive {
                    return SafetyVerdict::RequireConfirmation {
                        reason: "Model flagged sensitive text entry".to_string(),
                    };
                }
                let lower = text.to_lowercase();
                for dangerous in [
                    "rm -rf",
                    "sudo ",
                    "dd if=",
                    "mkfs",
                    ":(){",
                    "chmod ",
                    "chown ",
                    "| sh",
                    "| bash",
                    "curl ",
                    "wget ",
                    "base64 -d",
                    "passwd",
                    "~/.ssh",
                    ".env",
                    "git push --force",
                    "git push -f",
                ] {
                    if lower.contains(dangerous) && (*press_enter || dangerous.starts_with('|') || dangerous == "rm -rf" || dangerous == "~/.ssh") {
                        return SafetyVerdict::RequireConfirmation {
                            reason: format!(
                                "Potentially sensitive or destructive command (\"{dangerous}\")"
                            ),
                        };
                    }
                }
                SafetyVerdict::Allow
            }
            DesktopAction::PressKey { keys, sensitive } => {
                if *sensitive {
                    return SafetyVerdict::RequireConfirmation {
                        reason: format!("Model flagged sensitive key combo: {keys}"),
                    };
                }
                let lower = keys.to_lowercase();
                if lower == "ctrl+return"
                    || lower == "ctrl+enter"
                    || lower == "shift+delete"
                    || lower == "ctrl+alt+delete"
                {
                    return SafetyVerdict::RequireConfirmation {
                        reason: format!("Potentially irreversible shortcut: {keys}"),
                    };
                }
                SafetyVerdict::Allow
            }
            _ => SafetyVerdict::Allow,
        }
    }

    /// Returns `true` when Escape has been pressed twice within 1 second (Skydive kill switch).
    #[allow(dead_code)]
    pub fn register_escape_press(&mut self) -> bool {
        let now = Instant::now();
        if let Some(prev) = self.last_escape_at {
            if now.duration_since(prev) <= Duration::from_secs(1) {
                self.last_escape_at = None;
                return true;
            }
        }
        self.last_escape_at = Some(now);
        false
    }

    /// Record where our agent last positioned the cursor so we can detect human takeover.
    pub fn record_synthetic_cursor(&mut self, x: f64, y: f64) {
        self.last_synthetic_cursor = Some((x, y));
    }

    /// Check if the physical pointer moved significantly away from where the agent placed it.
    pub fn check_human_takeover(&self, actual_x: f64, actual_y: f64) -> bool {
        if !self.safety.yield_on_human_mouse_move {
            return false;
        }
        if let Some((sx, sy)) = self.last_synthetic_cursor {
            let dx = actual_x - sx;
            let dy = actual_y - sy;
            let dist = (dx * dx + dy * dy).sqrt();
            return dist > (self.safety.human_takeover_px as f64);
        }
        false
    }

    pub fn clear_synthetic_cursor(&mut self) {
        self.last_synthetic_cursor = None;
    }

    pub fn record_tokens(&mut self, tokens: u64) {
        self.total_tokens = tokens;
    }

    pub fn total_tokens(&self) -> u64 {
        self.total_tokens
    }

    pub fn frames_sent(&self) -> u64 {
        self.frames_sent
    }

    /// Track streamed frames and emit Skydive-style 10-40% notices & 50% pause prompt.
    pub fn record_frame_sent(&mut self) -> Option<BudgetEvent> {
        self.frames_sent += 1;
        let max = self.budget.max_frames_per_session.max(1);
        let pct = (self.frames_sent * 100) / max;

        if self.frames_sent >= max {
            return Some(BudgetEvent::LimitReached {
                frames: self.frames_sent,
            });
        }

        if self.budget.pause_at_fifty_percent && pct >= 50 && !self.fifty_percent_approved {
            self.last_notice_bucket = 50;
            return Some(BudgetEvent::PauseAtHalf {
                percent: pct,
                frames: self.frames_sent,
            });
        }

        let bucket = (pct / 10) * 10;
        if bucket >= 10 && bucket > self.last_notice_bucket && bucket < 100 {
            self.last_notice_bucket = bucket;
            return Some(BudgetEvent::Notice {
                percent: bucket,
                frames: self.frames_sent,
            });
        }
        None
    }

    pub fn approve_past_fifty_percent(&mut self) {
        self.fifty_percent_approved = true;
    }
}

fn detect_sensitive_keyword(text: &str) -> Option<&'static str> {
    let lower = text.to_lowercase();
    const KEYWORDS: &[&str] = &[
        "send email",
        "send message",
        "send reply",
        "submit order",
        "place order",
        "pay now",
        "purchase",
        "checkout",
        "wire transfer",
        "permanently delete",
        "empty trash",
        "delete account",
        "delete repository",
        "force push",
        "publish",
    ];
    for kw in KEYWORDS {
        if lower.contains(kw) {
            return Some(kw);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::MouseButton;

    #[test]
    fn sensitive_click_requires_confirmation() {
        let mut cfg = SafetyConfig::default();
        cfg.confirm_sensitive_actions = true;
        let mut guard = SafetyGuard::new(cfg, BudgetConfig::default());
        let verdict = guard.check_action(&DesktopAction::Click {
            x: 500.0,
            y: 500.0,
            button: MouseButton::Left,
            double: false,
            description: "Send email button in Gmail".to_string(),
            sensitive: false,
        });
        assert!(matches!(verdict, SafetyVerdict::RequireConfirmation { .. }));
    }

    #[test]
    fn redacts_api_keys_in_errors() {
        let leaked = "connect wss://example.com/ws?key=AIzaSySecretKey123456789012345 failed AQ.Ab8RN6SecretKey12345678901234567890";
        let clean = redact_secrets(leaked);
        assert!(!clean.contains("SecretKey"));
        assert!(clean.contains("[REDACTED]"));
        assert!(clean.contains("AQ.[REDACTED]"));
    }

    #[test]
    fn blocks_private_key_typing() {
        let mut guard = SafetyGuard::new(SafetyConfig::default(), BudgetConfig::default());
        let verdict = guard.check_action(&DesktopAction::TypeText {
            text: "-----BEGIN OPENSSH PRIVATE KEY-----".to_string(),
            x: None,
            y: None,
            clear_first: false,
            press_enter: false,
            sensitive: false,
        });
        assert!(matches!(verdict, SafetyVerdict::Block { .. }));
    }

    #[test]
    fn budget_pauses_at_fifty_percent() {
        let mut guard = SafetyGuard::new(
            SafetyConfig::default(),
            BudgetConfig {
                max_frames_per_session: 10,
                pause_at_fifty_percent: true,
            },
        );
        let mut saw_pause = false;
        for _ in 0..5 {
            if let Some(BudgetEvent::PauseAtHalf { .. }) = guard.record_frame_sent() {
                saw_pause = true;
            }
        }
        assert!(saw_pause);
    }

    #[test]
    fn double_escape_triggers_kill() {
        let mut guard = SafetyGuard::new(SafetyConfig::default(), BudgetConfig::default());
        assert!(!guard.register_escape_press());
        assert!(guard.register_escape_press());
    }
}
