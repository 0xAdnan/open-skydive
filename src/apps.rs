use anyhow::{Result, anyhow};
use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use tracing::info;

#[derive(Debug, Clone)]
pub struct InstalledApp {
    pub desktop_id: String,
    pub name: String,
    pub generic_name: String,
    pub exec_bin: String,
}

#[derive(Debug, Clone)]
pub struct AppCatalog {
    apps: Vec<InstalledApp>,
}

impl AppCatalog {
    /// Scan all installed APT, Snap, Flatpak, and user `.desktop` applications ONCE at startup.
    pub fn scan() -> Self {
        let mut seen_ids = HashSet::new();
        let mut seen_names = HashSet::new();
        let mut apps = Vec::new();

        for dir in desktop_app_dirs() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.extension().and_then(|e| e.to_str()) != Some("desktop") {
                    continue;
                }
                let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                let stem_lower = stem.to_lowercase();
                if stem_lower.contains("uri-handler")
                    || stem_lower.contains("url-handler")
                    || seen_ids.contains(&stem_lower)
                {
                    continue;
                }
                let Ok(content) = std::fs::read_to_string(&path) else {
                    continue;
                };
                let Some(parsed) = parse_desktop_file(stem, &content) else {
                    continue;
                };

                let name_key = parsed.name.to_lowercase();
                if seen_names.contains(&name_key) {
                    continue;
                }
                seen_ids.insert(stem_lower);
                seen_names.insert(name_key);
                apps.push(parsed);
            }
        }

        apps.sort_by(|a, b| a.name.to_lowercase().cmp(&b.name.to_lowercase()));
        info!(count = apps.len(), "Indexed installed Linux applications at startup");
        Self { apps }
    }

    pub fn len(&self) -> usize {
        self.apps.len()
    }

    /// Compact, token-efficient summary injected into the model's startup system prompt
    /// so it immediately knows every installed app without guessing.
    pub fn prompt_summary(&self) -> String {
        let mut lines = Vec::with_capacity(self.apps.len().min(120));
        for app in self.apps.iter().take(120) {
            if !app.generic_name.is_empty()
                && app.generic_name.to_lowercase() != app.name.to_lowercase()
            {
                lines.push(format!("- {} ({})", app.name, app.generic_name));
            } else {
                lines.push(format!("- {}", app.name));
            }
        }
        lines.join("\n")
    }

    pub fn find(&self, query: &str) -> Option<&InstalledApp> {
        let q = query.trim().to_lowercase();
        if q.is_empty() || q.len() > 80 {
            return None;
        }
        if q.contains('/') || q.contains('\\') || q.contains(';') || q.contains('&') || q.contains('|') {
            return None;
        }
        let q_words: Vec<&str> = q.split_whitespace().filter(|w| w.len() >= 2).collect();

        let mut best: Option<(u32, &InstalledApp)> = None;
        for app in &self.apps {
            let name_l = app.name.to_lowercase();
            let stem_l = app.desktop_id.to_lowercase();
            let gen_l = app.generic_name.to_lowercase();
            let bin_l = app.exec_bin.to_lowercase();

            let score = if name_l == q || stem_l == q || bin_l == q {
                100
            } else if name_l.contains(&q) {
                85
            } else if stem_l.contains(&q) || (!bin_l.is_empty() && bin_l.contains(&q)) {
                75
            } else if !q_words.is_empty()
                && q_words
                    .iter()
                    .all(|w| name_l.contains(w) || stem_l.contains(w) || gen_l.contains(w))
            {
                70
            } else if gen_l.contains(&q) {
                55
            } else {
                0
            };

            if score > 0 && best.map(|(bs, _)| score > bs).unwrap_or(true) {
                best = Some((score, app));
            }
        }

        best.map(|(_, app)| app)
    }

    /// Launch an installed app using the startup-indexed catalog (zero shell invocation).
    pub fn launch(&self, raw: &str) -> Result<String> {
        let key = raw.trim().to_lowercase();
        if key.is_empty() || key.len() > 80 {
            return Err(anyhow!("Invalid application name"));
        }
        if key.contains('/') || key.contains('\\') || key.contains(';') || key.contains('&') || key.contains('|') {
            return Err(anyhow!("Invalid characters in application name"));
        }

        // Common friendly aliases first (e.g. "camera" -> Cheese/Snapshot, "files" -> Nautilus)
        let alias_bins: &[&str] = match key.as_str() {
            "camera" | "webcam" | "cheese" => &["snapshot", "cheese", "guvcview", "kamoso"],
            "files" | "file manager" | "nautilus" => &["nautilus", "dolphin", "thunar", "nemo"],
            "settings" | "system settings" | "control center" => {
                &["gnome-control-center", "systemsettings"]
            }
            "terminal" | "bash" | "shell" => {
                &["gnome-terminal", "ptyxis", "ghostty", "kitty", "alacritty", "konsole", "x-terminal-emulator"]
            }
            "browser" => &["brave-browser", "firefox", "google-chrome", "chromium"],
            _ => &[],
        };

        for bin in alias_bins {
            if crate::voice::which_exists(bin) {
                std::process::Command::new(bin)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()?;
                return Ok((*bin).to_string());
            }
        }

        if let Some(app) = self.find(&key) {
            if crate::voice::which_exists("gtk-launch") {
                let status = std::process::Command::new("gtk-launch")
                    .arg(&app.desktop_id)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status();
                if let Ok(st) = status {
                    if st.success() {
                        return Ok(format!("{} ({})", app.name, app.desktop_id));
                    }
                }
            }
            if !app.exec_bin.is_empty() && crate::voice::which_exists(&app.exec_bin) {
                std::process::Command::new(&app.exec_bin)
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .spawn()?;
                return Ok(format!("{} ({})", app.name, app.exec_bin));
            }
        }

        if key
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
            && !key.starts_with('.')
            && crate::voice::which_exists(&key)
        {
            std::process::Command::new(&key)
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()?;
            return Ok(key);
        }

        Err(anyhow!("Could not find installed Linux app matching '{raw}'"))
    }
}

fn desktop_app_dirs() -> Vec<PathBuf> {
    let mut dirs_list = Vec::new();
    if let Some(local) = dirs::data_local_dir() {
        dirs_list.push(local.join("applications"));
    }
    dirs_list.push(PathBuf::from("/var/lib/snapd/desktop/applications"));
    dirs_list.push(PathBuf::from("/var/lib/flatpak/exports/share/applications"));
    dirs_list.push(PathBuf::from("/usr/local/share/applications"));
    dirs_list.push(PathBuf::from("/usr/share/applications"));
    dirs_list
}

fn parse_desktop_file(stem: &str, content: &str) -> Option<InstalledApp> {
    let mut in_main = false;
    let mut name = String::new();
    let mut generic_name = String::new();
    let mut exec_raw = String::new();
    let mut entry_type = String::new();
    let mut no_display = false;
    let mut hidden = false;

    for line in content.lines() {
        let l = line.trim();
        if l.starts_with('[') {
            in_main = l == "[Desktop Entry]";
            continue;
        }
        if !in_main {
            continue;
        }
        if let Some(v) = l.strip_prefix("Name=") {
            if name.is_empty() {
                name = v.trim().to_string();
            }
        } else if let Some(v) = l.strip_prefix("GenericName=") {
            if generic_name.is_empty() {
                generic_name = v.trim().to_string();
            }
        } else if let Some(v) = l.strip_prefix("Exec=") {
            if exec_raw.is_empty() {
                exec_raw = v.trim().to_string();
            }
        } else if let Some(v) = l.strip_prefix("Type=") {
            if entry_type.is_empty() {
                entry_type = v.trim().to_string();
            }
        } else if let Some(v) = l.strip_prefix("NoDisplay=") {
            no_display = v.trim().eq_ignore_ascii_case("true");
        } else if let Some(v) = l.strip_prefix("Hidden=") {
            hidden = v.trim().eq_ignore_ascii_case("true");
        }
    }

    if no_display || hidden || name.is_empty() || (!entry_type.is_empty() && entry_type != "Application") {
        return None;
    }

    Some(InstalledApp {
        desktop_id: stem.to_string(),
        name,
        generic_name,
        exec_bin: extract_exec_basename(&exec_raw),
    })
}

fn extract_exec_basename(exec_line: &str) -> String {
    let mut parts = exec_line.split_whitespace();
    let Some(first) = parts.next() else {
        return String::new();
    };
    let token = if first == "env" {
        parts
            .find(|p| !p.contains('=') && !p.starts_with('-'))
            .unwrap_or(first)
    } else if first.ends_with("/snap") || first == "snap" {
        parts
            .find(|p| !p.starts_with('-') && *p != "run")
            .unwrap_or(first)
    } else {
        first
    };
    let clean = token.trim_matches('"').trim_matches('\'');
    Path::new(clean)
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn startup_scan_rejects_shell_injection() {
        let catalog = AppCatalog::scan();
        assert!(catalog.launch("nautilus; rm -rf /").is_err());
        assert!(catalog.launch("../../bin/sh").is_err());
    }

    #[test]
    fn startup_scan_finds_installed_apps() {
        let catalog = AppCatalog::scan();
        assert!(catalog.len() > 0);
        if Path::new("/var/lib/snapd/desktop/applications/teams-for-linux_teams-for-linux.desktop").exists() {
            let found = catalog.find("teams").expect("should index Teams at startup");
            assert!(found.desktop_id.contains("teams"));
        }
        if Path::new("/usr/share/applications/docker-desktop.desktop").exists() {
            let found = catalog.find("docker").expect("should index Docker at startup");
            assert!(found.desktop_id.contains("docker"));
        }
    }
}
