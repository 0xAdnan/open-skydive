use serde::{Deserialize, Serialize};
use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

#[derive(Debug, Clone, Serialize)]
pub struct CmdResult {
    pub ok: bool,
    pub stdout: String,
    pub stderr: String,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ConfigView {
    pub provider: String,
    pub local_base_url: String,
    pub action_speed: String,
    pub voice_source: String,
    pub whisper_url: String,
    pub zoom_refine: bool,
    pub custom_instructions: String,
    pub model: String,
    pub play_audio_replies: bool,
    pub overlay_enabled: bool,
    /// Raw API key is never returned to the WebView DOM.
    pub api_key_configured: bool,
    pub api_key_suffix: String,
}

#[derive(Debug, Clone, Deserialize)]
pub struct ConfigPatch {
    pub provider: Option<String>,
    pub local_base_url: Option<String>,
    pub action_speed: Option<String>,
    pub voice_source: Option<String>,
    pub whisper_url: Option<String>,
    pub zoom_refine: Option<bool>,
    pub custom_instructions: Option<String>,
    pub model: Option<String>,
    pub play_audio_replies: Option<bool>,
    pub api_key: Option<String>,
}

pub fn config_path() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("open-skydive").join("config.toml")
}

pub fn triggers_path() -> PathBuf {
    let base = dirs::config_dir().unwrap_or_else(|| PathBuf::from("."));
    base.join("open-skydive").join("triggers.json")
}

/// Resolve the compiled `open-skydive` engine binary across dev builds, installed paths, and PATH.
pub fn resolve_engine_binary() -> PathBuf {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sibling = dir.join("open-skydive");
            if sibling.is_file() {
                return sibling;
            }
        }
    }
    let repo_release = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("target")
        .join("release")
        .join("open-skydive");
    if repo_release.is_file() {
        return repo_release;
    }
    if let Some(home) = dirs::home_dir() {
        let local_bin = home.join(".local").join("bin").join("open-skydive");
        if local_bin.is_file() {
            return local_bin;
        }
    }
    PathBuf::from("open-skydive")
}

pub fn exec_binary(bin: &Path, args: &[&str]) -> CmdResult {
    match Command::new(bin).args(args).output() {
        Ok(out) => CmdResult {
            ok: out.status.success(),
            stdout: String::from_utf8_lossy(&out.stdout).to_string(),
            stderr: String::from_utf8_lossy(&out.stderr).to_string(),
            error: if out.status.success() {
                None
            } else {
                Some(format!("Exited with status {}", out.status))
            },
        },
        Err(err) => CmdResult {
            ok: false,
            stdout: String::new(),
            stderr: String::new(),
            error: Some(err.to_string()),
        },
    }
}

pub fn read_config_view() -> ConfigView {
    let path = config_path();
    if !path.is_file() {
        let bin = resolve_engine_binary();
        let _ = exec_binary(&bin, &["config", "init"]);
    }
    let raw = fs::read_to_string(&path).unwrap_or_default();
    parse_config_view(&raw)
}

pub fn parse_config_view(raw: &str) -> ConfigView {
    let val: toml::Value = toml::from_str(raw).unwrap_or(toml::Value::Table(Default::default()));
    let top_str = |k: &str, d: &str| {
        val.get(k)
            .and_then(|v| v.as_str())
            .unwrap_or(d)
            .to_string()
    };
    let sub_str = |sec: &str, k: &str, d: &str| {
        val.get(sec)
            .and_then(|s| s.get(k))
            .and_then(|v| v.as_str())
            .unwrap_or(d)
            .to_string()
    };
    let sub_bool = |sec: &str, k: &str, d: bool| {
        val.get(sec)
            .and_then(|s| s.get(k))
            .and_then(|v| v.as_bool())
            .unwrap_or(d)
    };

    let provider = top_str("provider", "local");
    let model = if provider == "local" {
        sub_str("local_brain", "model", "qwen3-vl:8b-instruct")
    } else {
        sub_str("gemini", "model", "gemini-3.8-live")
    };
    let api_key = sub_str("gemini", "api_key", "");
    let env_key = std::env::var("GEMINI_API_KEY").unwrap_or_default();
    let api_key_configured = api_key.len() >= 20 || !env_key.trim().is_empty();
    let api_key_suffix = if api_key.len() >= 4 {
        api_key[api_key.len() - 4..].to_string()
    } else {
        String::new()
    };

    ConfigView {
        provider,
        local_base_url: sub_str("local_brain", "base_url", "http://127.0.0.1:11434/v1"),
        action_speed: top_str("action_speed", "balanced"),
        voice_source: top_str("voice_source", "sherpa"),
        whisper_url: top_str("whisper_url", "http://127.0.0.1:11436/inference"),
        zoom_refine: sub_bool("local_brain", "zoom_refine", true),
        custom_instructions: top_str("custom_instructions", ""),
        model,
        play_audio_replies: sub_bool("gemini", "play_audio_replies", false),
        overlay_enabled: sub_bool("overlay", "enabled", true),
        api_key_configured,
        api_key_suffix,
    }
}

pub fn save_config_patch(patch: ConfigPatch) -> Result<ConfigView, String> {
    let path = config_path();
    if let Some(dir) = path.parent() {
        fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        let _ = fs::set_permissions(dir, fs::Permissions::from_mode(0o700));
    }
    let raw = fs::read_to_string(&path).unwrap_or_default();
    let mut table: toml::map::Map<String, toml::Value> = toml::from_str(&raw).unwrap_or_default();

    let active_provider = patch.provider.clone().unwrap_or_else(|| {
        table
            .get("provider")
            .and_then(|v| v.as_str())
            .unwrap_or("local")
            .to_string()
    });

    if let Some(p) = patch.provider {
        table.insert("provider".into(), toml::Value::String(p));
    }
    if let Some(s) = patch.action_speed {
        table.insert("action_speed".into(), toml::Value::String(s));
    }
    if let Some(v) = patch.voice_source {
        table.insert("voice_source".into(), toml::Value::String(v));
    }
    if let Some(w) = patch.whisper_url {
        if !w.trim().is_empty() {
            table.insert("whisper_url".into(), toml::Value::String(w.trim().into()));
        }
    }
    if let Some(c) = patch.custom_instructions {
        table.insert("custom_instructions".into(), toml::Value::String(c));
    }

    let local_sec = table
        .entry("local_brain".to_string())
        .or_insert_with(|| toml::Value::Table(Default::default()))
        .as_table_mut()
        .ok_or("invalid [local_brain] table")?;
    if let Some(u) = patch.local_base_url {
        if !u.trim().is_empty() {
            local_sec.insert("base_url".into(), toml::Value::String(u.trim().into()));
        }
    }
    if let Some(zr) = patch.zoom_refine {
        local_sec.insert("zoom_refine".into(), toml::Value::Boolean(zr));
    }
    if active_provider == "local" {
        if let Some(ref m) = patch.model {
            if !m.trim().is_empty() {
                local_sec.insert("model".into(), toml::Value::String(m.trim().into()));
            }
        }
    }

    let gemini_sec = table
        .entry("gemini".to_string())
        .or_insert_with(|| toml::Value::Table(Default::default()))
        .as_table_mut()
        .ok_or("invalid [gemini] table")?;
    if active_provider != "local" {
        if let Some(ref m) = patch.model {
            if !m.trim().is_empty() {
                gemini_sec.insert("model".into(), toml::Value::String(m.trim().into()));
            }
        }
    }
    if let Some(play) = patch.play_audio_replies {
        gemini_sec.insert("play_audio_replies".into(), toml::Value::Boolean(play));
    }
    if let Some(k) = patch.api_key {
        if k.trim().len() >= 20 {
            gemini_sec.insert("api_key".into(), toml::Value::String(k.trim().into()));
        }
    }

    let serialized = toml::to_string_pretty(&table).map_err(|e| e.to_string())?;
    fs::write(&path, &serialized).map_err(|e| e.to_string())?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).map_err(|e| e.to_string())?;
    Ok(parse_config_view(&serialized))
}

pub fn list_triggers() -> Vec<serde_json::Value> {
    let path = triggers_path();
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

pub fn delete_trigger(id: &str) -> Vec<serde_json::Value> {
    let path = triggers_path();
    let list = list_triggers();
    let next: Vec<serde_json::Value> = list
        .into_iter()
        .filter(|r| r.get("id").and_then(|v| v.as_str()) != Some(id))
        .collect();
    if let Ok(json) = serde_json::to_string_pretty(&next) {
        if fs::write(&path, json).is_ok() {
            let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
        }
    }
    next
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_config_view_never_exposes_raw_api_key() {
        let sample = r#"
provider = "local"
voice_source = "whisper"
whisper_url = "http://127.0.0.1:11436/inference"

[local_brain]
base_url = "http://127.0.0.1:11435/v1"
model = "qwen3-vl:30b-a3b-instruct"
zoom_refine = true

[gemini]
api_key = "AIzaSyTestDummySecretKey1234567890"
"#;
        let view = parse_config_view(sample);
        assert_eq!(view.provider, "local");
        assert_eq!(view.voice_source, "whisper");
        assert_eq!(view.whisper_url, "http://127.0.0.1:11436/inference");
        assert_eq!(view.model, "qwen3-vl:30b-a3b-instruct");
        assert!(view.zoom_refine);
        assert!(view.api_key_configured);
        assert_eq!(view.api_key_suffix, "7890");
    }
}
