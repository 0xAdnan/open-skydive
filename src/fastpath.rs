use crate::apps::AppCatalog;
use crate::brain::DesktopAction;
use std::collections::HashSet;

/// Clean a raw spoken utterance by stripping hesitation fillers ("um", "uh", "hmm", "er", "like",
/// "you know", "basically", "actually") and dropping pure backchannel chatter ("okay", "yeah",
/// "never mind", "hold on") so only actionable commands reach the fast-path or VLM.
///
/// If the utterance contains a dictation verb (`"type "`, `"write "`, `"search for "`),
/// fillers are stripped ONLY before the payload so the user's dictated text stays intact.
pub fn sanitize_spoken_input(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }

    // Preserve verbatim payload after explicit dictation verbs
    let lower_full = trimmed.to_lowercase();
    for marker in ["type ", "write ", "enter text "] {
        if let Some(pos) = lower_full.find(marker) {
            let prefix_clean = strip_filler_tokens(&trimmed[..pos]);
            let tail = trimmed[pos..].trim();
            if tail.len() <= marker.len() {
                return None;
            }
            let combined = if prefix_clean.is_empty() {
                tail.to_string()
            } else {
                format!("{prefix_clean} {tail}")
            };
            return Some(combined);
        }
    }

    let cleaned = strip_filler_tokens(trimmed);
    if cleaned.is_empty() {
        return None;
    }

    let norm = normalize_speech(&cleaned);
    if is_pure_chatter(&norm) {
        return None;
    }

    Some(cleaned)
}

fn is_pure_chatter(norm: &str) -> bool {
    if norm.len() < 2 {
        return true;
    }
    matches!(
        norm,
        "ok" | "okay"
            | "yeah"
            | "yes"
            | "yep"
            | "nope"
            | "no"
            | "alright"
            | "all right"
            | "sure"
            | "fine"
            | "cool"
            | "nice"
            | "great"
            | "good"
            | "thanks"
            | "thank you"
            | "sorry"
            | "excuse me"
            | "wait"
            | "wait a second"
            | "hold on"
            | "one second"
            | "one moment"
            | "never mind"
            | "nevermind"
            | "forget it"
            | "nothing"
            | "let me see"
            | "let me think"
            | "hello"
            | "hi"
            | "hey"
            | "bye"
            | "goodbye"
    )
}

fn strip_filler_tokens(input: &str) -> String {
    // First remove common two-word verbal crutches (case-insensitive word-boundary matching)
    let words: Vec<&str> = input.split_whitespace().collect();
    let mut out: Vec<&str> = Vec::with_capacity(words.len());
    let mut i = 0usize;

    while i < words.len() {
        let w_clean = words[i]
            .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
            .to_lowercase();

        // Single-word pure hesitation fillers (always safe to drop in commands)
        if matches!(
            w_clean.as_str(),
            "um" | "umm"
                | "ummm"
                | "uh"
                | "uhh"
                | "uhhh"
                | "er"
                | "erm"
                | "ah"
                | "ahh"
                | "hmm"
                | "hm"
                | "mhm"
                | "huh"
                | "uh-huh"
                | "basically"
                | "literally"
                | "actually"
        ) {
            i += 1;
            continue;
        }

        // Two-word fillers: "you know", "i mean", "sort of", "kind of", "so yeah", "okay so", "ok so", "hey so"
        if i + 1 < words.len() {
            let next_clean = words[i + 1]
                .trim_matches(|c: char| !c.is_alphanumeric() && c != '-' && c != '\'')
                .to_lowercase();
            let pair = (w_clean.as_str(), next_clean.as_str());
            if matches!(
                pair,
                ("you", "know")
                    | ("i", "mean")
                    | ("sort", "of")
                    | ("kind", "of")
                    | ("so", "yeah")
                    | ("yeah", "so")
                    | ("okay", "so")
                    | ("ok", "so")
                    | ("hey", "so")
                    | ("well", "uh")
                    | ("well", "um")
            ) {
                i += 2;
                continue;
            }
        }

        // Drop filler "like" unless it's clearly a verb ("i like ...", "don't like ...")
        if w_clean == "like" {
            let prev_is_pronoun = out
                .last()
                .map(|p| {
                    let pl = p
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase();
                    matches!(pl.as_str(), "i" | "we" | "they" | "dont" | "don't" | "would")
                })
                .unwrap_or(false);
            if !prev_is_pronoun {
                i += 1;
                continue;
            }
        }

        // Drop leading filler discourse markers at the very start of the utterance
        if out.is_empty()
            && matches!(
                w_clean.as_str(),
                "so" | "well" | "yeah" | "ok" | "okay" | "hey" | "alright"
            )
        {
            i += 1;
            continue;
        }

        out.push(words[i]);
        i += 1;
    }

    out.join(" ")
}

/// Ultra-fast (<1 ms) pure-Rust speculative command matcher.
/// Fires obvious, reversible desktop commands the *instant* speech lands — even through
/// conversational fillers ("um hey can you open uh Brave please").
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
        let stripped = strip_filler_tokens(partial_text);
        let cleaned_raw = normalize_speech(&stripped);
        let cleaned = cleaned_raw
            .trim_end_matches(" please")
            .trim_end_matches(" now")
            .trim();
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
        if cleaned.contains("volume up")
            || cleaned.contains("turn up the volume")
            || cleaned.contains("turn the volume up")
            || cleaned.contains("louder")
        {
            return self.once(
                "vol_up",
                "Volume up",
                DesktopAction::VolumeChange { delta_percent: 10 },
            );
        }
        if cleaned.contains("volume down")
            || cleaned.contains("turn down the volume")
            || cleaned.contains("turn the volume down")
            || cleaned.contains("quieter")
        {
            return self.once(
                "vol_down",
                "Volume down",
                DesktopAction::VolumeChange { delta_percent: -10 },
            );
        }
        if cleaned == "mute"
            || cleaned.ends_with(" mute")
            || cleaned.contains("mute audio")
            || cleaned.contains("mute volume")
            || cleaned.contains("mute sound")
        {
            return self.once("vol_mute", "Mute audio", DesktopAction::VolumeMute { mute: true });
        }
        if cleaned.contains("unmute") {
            return self.once(
                "vol_unmute",
                "Unmute audio",
                DesktopAction::VolumeMute { mute: false },
            );
        }

        // 2. Instant browser tab, desktop & media shortcuts (0 px error, <20 ms local!)
        if cleaned == "close tab"
            || cleaned == "close this tab"
            || cleaned == "close the tab"
            || cleaned.ends_with(" close tab")
            || cleaned.ends_with(" close this tab")
            || cleaned.ends_with(" close the tab")
        {
            return self.once(
                "close_tab",
                "Close tab (Ctrl+W)",
                DesktopAction::PressKey {
                    keys: "ctrl+w".to_string(),
                    sensitive: false,
                },
            );
        }
        if cleaned == "new tab"
            || cleaned == "open new tab"
            || cleaned == "open a new tab"
            || cleaned.ends_with(" new tab")
        {
            return self.once(
                "new_tab",
                "New tab (Ctrl+T)",
                DesktopAction::PressKey {
                    keys: "ctrl+t".to_string(),
                    sensitive: false,
                },
            );
        }
        if cleaned.contains("reopen tab") || cleaned.contains("reopen closed tab") {
            return self.once(
                "reopen_tab",
                "Reopen tab (Ctrl+Shift+T)",
                DesktopAction::PressKey {
                    keys: "ctrl+shift+t".to_string(),
                    sensitive: false,
                },
            );
        }
        if cleaned == "show desktop"
            || cleaned == "show the desktop"
            || cleaned == "go to desktop"
            || cleaned == "go to my desktop"
            || cleaned == "go to the desktop"
        {
            return self.once("show_desktop", "Show desktop", DesktopAction::ShowDesktop);
        }
        if cleaned == "pause"
            || cleaned == "pause video"
            || cleaned == "pause the video"
            || cleaned == "resume video"
            || cleaned == "play pause"
        {
            return self.once(
                "media_space",
                "Play / Pause",
                DesktopAction::PressKey {
                    keys: "space".to_string(),
                    sensitive: false,
                },
            );
        }

        // 3. Clear drawings
        if cleaned.contains("clear drawings") || cleaned.contains("clear annotations") {
            return self.once(
                "clear_ann",
                "Clear drawings",
                DesktopAction::ClearAnnotations,
            );
        }

        // 4. Instant folder opens ("open desktop", "open downloads", "open documents", "open pictures")
        for folder in ["desktop", "downloads", "documents", "pictures", "videos", "music"] {
            let pat1 = format!("open {folder}");
            let pat2 = format!("open the {folder}");
            let pat3 = format!("open my {folder}");
            if cleaned.contains(&pat1) || cleaned.contains(&pat2) || cleaned.contains(&pat3) {
                let pretty = capitalize(folder);
                return self.once(
                    &format!("folder:{folder}"),
                    &format!("Open {pretty}"),
                    DesktopAction::OpenFolder { path: pretty },
                );
            }
        }

        // 5. Instant app launch mid-sentence: "open <app> ..." (e.g. "open spotify and play...")
        if let Some(rest) = extract_after_verb(&cleaned, &["open ", "launch ", "start "]) {
            let rest = rest
                .trim_start_matches("the ")
                .trim_start_matches("my ")
                .trim();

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
                .trim_end_matches(" please")
                .trim();

            let words: Vec<&str> = head.split_whitespace().collect();
            if !words.is_empty() && words.len() <= 3 {
                let first = words[0];
                if !matches!(
                    first,
                    "a" | "an"
                        | "this"
                        | "that"
                        | "it"
                        | "up"
                        | "new"
                        | "tab"
                        | "link"
                        | "window"
                        | "page"
                ) {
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
    fn ignores_non_app_open_phrases_and_fires_tab_shortcut() {
        let apps = AppCatalog::scan();
        let mut fp = FastPathRouter::new();
        let tab = fp.match_speculative("um hey open a new tab", &apps);
        assert!(matches!(
            tab,
            Some((_, DesktopAction::PressKey { ref keys, .. })) if keys == "ctrl+t"
        ));
        fp.reset_utterance();
        let close = fp.match_speculative("uh like close this tab", &apps);
        assert!(matches!(
            close,
            Some((_, DesktopAction::PressKey { ref keys, .. })) if keys == "ctrl+w"
        ));
        fp.reset_utterance();
        assert!(fp.match_speculative("open this link", &apps).is_none());
    }

    #[test]
    fn strips_fillers_and_drops_pure_chatter() {
        assert_eq!(sanitize_spoken_input("um... uh... hmm..."), None);
        assert_eq!(sanitize_spoken_input("yeah okay never mind"), None);
        assert_eq!(sanitize_spoken_input("wait a second"), None);
        assert_eq!(
            sanitize_spoken_input("um, hey, like, open uh Brave please"),
            Some("open Brave please".to_string())
        );
        // Preserves verbatim dictated text after "type "
        assert_eq!(
            sanitize_spoken_input("um hey type I literally like Rust"),
            Some("type I literally like Rust".to_string())
        );
    }

    #[test]
    fn fastpath_handles_noisy_filler_commands_instantly() {
        let apps = AppCatalog::scan();
        let mut fp = FastPathRouter::new();
        let hit = fp.match_speculative("um hey can you open uh Brave please", &apps);
        assert!(matches!(hit, Some((_, DesktopAction::LaunchApp { ref app })) if app == "brave"));

        fp.reset_utterance();
        let desk = fp.match_speculative("uh so basically go to my desktop", &apps);
        assert!(matches!(desk, Some((_, DesktopAction::ShowDesktop))));

        fp.reset_utterance();
        let pause = fp.match_speculative("um pause the video", &apps);
        assert!(matches!(
            pause,
            Some((_, DesktopAction::PressKey { ref keys, .. })) if keys == "space"
        ));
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
