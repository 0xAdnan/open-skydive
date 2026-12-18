use crate::apps::AppCatalog;
use crate::brain::DesktopAction;
use std::collections::HashSet;

/// Ultra-fast (<1 ms) pure-Rust speculative command matcher.
/// Fires obvious, reversible desktop commands the *instant* streaming STT (Earlybird-29M or Hex)
/// commits the words — even while the user is still finishing the rest of their sentence.
pub struct FastPathRouter {
    fired_keys: HashSet<String>,
}

impl FastPathRouter {
    pub fn new() -> Self {
        Self {
            fired_keys: HashSet::new(),
        }
    }

    /// Clear fired tracking when a new utterance begins or finishes.
    pub fn reset_utterance(&mut self) {
        self.fired_keys.clear();
    }

    /// Inspect the words spoken so far (`partial_text`) and return an immediate local action
    /// if a clear, unambiguous prefix/command is already complete.
    pub fn match_speculative(
        &mut self,
        partial_text: &str,
        apps: &AppCatalog,
    ) -> Option<(String, DesktopAction)> {
        let cleaned = normalize_speech(partial_text);
        if cleaned.len() < 4 {
            return None;
        }
        // Never fire speculative fast-path while the user is defining or deleting a trigger rule
        if cleaned.contains("when i ")
            || cleaned.contains("whenever i ")
            || cleaned.contains("every time i ")
            || cleaned.contains("remove trigger")
            || cleaned.contains("delete trigger")
            || cleaned.contains("clear trigger")
        {
            return None;
        }

        // 1. Instant system volume & mute controls (via PipeWire wpctl, no window needed)
        if cleaned.contains("volume up") || cleaned.contains("turn up the volume") || cleaned.contains("louder") {
            return self.once("vol_up", "Volume up", DesktopAction::VolumeChange { delta_percent: 10 });
        }
        if cleaned.contains("volume down") || cleaned.contains("turn down the volume") || cleaned.contains("quieter") {
            return self.once("vol_down", "Volume down", DesktopAction::VolumeChange { delta_percent: -10 });
        }
        if cleaned == "mute" || cleaned.ends_with(" mute") || cleaned.contains("mute audio") || cleaned.contains("mute volume") {
            return self.once("vol_mute", "Mute audio", DesktopAction::VolumeMute { mute: true });
        }
        if cleaned.contains("unmute") {
            return self.once("vol_unmute", "Unmute audio", DesktopAction::VolumeMute { mute: false });
        }

        // 2. Clear drawings
        if cleaned.contains("clear drawings") || cleaned.contains("clear annotations") {
            return self.once("clear_ann", "Clear drawings", DesktopAction::ClearAnnotations);
        }

        // 3. Instant folder opens ("open desktop", "open downloads", "open documents", "open pictures")
        for folder in ["desktop", "downloads", "documents", "pictures", "videos", "music"] {
            let pat1 = format!("open {folder}");
            let pat2 = format!("open the {folder}");
            let pat3 = format!("open my {folder}");
            if cleaned.contains(&pat1) || cleaned.contains(&pat2) || cleaned.contains(&pat3) {
                let pretty = capitalize(folder);
                return self.once(
                    &format!("folder:{folder}"),
                    &format!("Open {pretty}"),
                    DesktopAction::OpenFolder {
                        path: pretty,
                    },
                );
            }
        }

        // 4. Instant app launch mid-sentence: "open <app> ..." (e.g. "open spotify and play..." -> opens Spotify immediately!)
        if let Some(rest) = extract_after_verb(&cleaned, &["open ", "launch ", "start "]) {
            // Strip leading articles
            let rest = rest
                .trim_start_matches("the ")
                .trim_start_matches("my ")
                .trim();

            // Take up to first connector (" and ", " then ", " to ")
            let head = rest
                .split(" and ")
                .next()
                .unwrap_or(rest)
                .split(" then ")
                .next()
                .unwrap_or(rest)
                .split(" to ")
                .next()
                .unwrap_or(rest)
                .trim();

            let words: Vec<&str> = head.split_whitespace().collect();
            if !words.is_empty() && words.len() <= 3 {
                // Avoid firing on generic non-app nouns like "a new tab" or "this link"
                let first = words[0];
                if !matches!(
                    first,
                    "a" | "an" | "this" | "that" | "it" | "up" | "new" | "tab" | "link" | "window" | "page"
                ) {
                    // Try exact friendly aliases first
                    let candidate = head;
                    let is_known_alias = matches!(
                        candidate,
                        "camera"
                            | "webcam"
                            | "files"
                            | "file manager"
                            | "settings"
                            | "terminal"
                            | "browser"
                            | "spotify"
                            | "teams"
                            | "microsoft teams"
                            | "docker"
                            | "discord"
                            | "slack"
                            | "brave"
                            | "chrome"
                            | "firefox"
                            | "code"
                            | "vscode"
                            | "calculator"
                    );
                    if is_known_alias || apps.find(candidate).is_some() {
                        return self.once(
                            &format!("launch:{candidate}"),
                            &format!("Opening {}", capitalize(candidate)),
                            DesktopAction::LaunchApp {
                                app: candidate.to_string(),
                            },
                        );
                    }
                }
            }
        }

        None
    }

    fn once(
        &mut self,
        key: &str,
        label: &str,
        action: DesktopAction,
    ) -> Option<(String, DesktopAction)> {
        if self.fired_keys.contains(key) {
            return None;
        }
        self.fired_keys.insert(key.to_string());
        Some((label.to_string(), action))
    }
}

fn normalize_speech(s: &str) -> String {
    s.chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c.is_whitespace() {
                c.to_ascii_lowercase()
            } else {
                ' '
            }
        })
        .collect::<String>()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn extract_after_verb<'a>(text: &'a str, verbs: &[&str]) -> Option<&'a str> {
    for v in verbs {
        if let Some(pos) = text.find(v) {
            // Ensure verb is at start or preceded by space
            if pos == 0 || text.as_bytes()[pos - 1] == b' ' {
                return Some(&text[pos + v.len()..]);
            }
        }
    }
    None
}

fn capitalize(s: &str) -> String {
    let mut chars = s.chars();
    match chars.next() {
        None => String::new(),
        Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fires_mid_sentence_open_app_once() {
        let apps = AppCatalog::scan();
        let mut fp = FastPathRouter::new();
        let hit = fp.match_speculative("open spotify and play kind of blue", &apps);
        assert!(matches!(hit, Some((_, DesktopAction::LaunchApp { ref app })) if app == "spotify"));
        // Calling again in same utterance does not double-fire
        assert!(fp.match_speculative("open spotify and play kind of blue", &apps).is_none());
        fp.reset_utterance();
        assert!(fp.match_speculative("turn the volume down please", &apps).is_some());
    }

    #[test]
    fn ignores_non_app_open_phrases() {
        let apps = AppCatalog::scan();
        let mut fp = FastPathRouter::new();
        assert!(fp.match_speculative("open a new tab", &apps).is_none());
    }

    #[test]
    fn never_fires_fastpath_while_defining_or_deleting_triggers() {
        let apps = AppCatalog::scan();
        let mut fp = FastPathRouter::new();
        assert!(fp.match_speculative("when I snap my finger open Desktop", &apps).is_none());
        assert!(fp.match_speculative("every time I clap mute audio", &apps).is_none());
        assert!(fp.match_speculative("whenever I snap volume down", &apps).is_none());
        assert!(fp.match_speculative("delete trigger for mute", &apps).is_none());
    }
}
