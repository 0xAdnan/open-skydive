use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ActionSpeed {
    /// Slow, easy-to-follow cursor movement and generous pauses between actions.
    Deliberate,
    /// Default smooth and brisk pacing.
    Balanced,
    /// Minimal pauses, near-instant pointer movement for maximum throughput.
    Fast,
}

impl Default for ActionSpeed {
    fn default() -> Self {
        Self::Balanced
    }
}

impl ActionSpeed {
    pub fn step_delay_ms(self) -> u64 {
        match self {
            Self::Deliberate => 180,
            Self::Balanced => 45,
            Self::Fast => 10,
        }
    }

    pub fn cursor_steps(self) -> usize {
        match self {
            Self::Deliberate => 14,
            Self::Balanced => 5,
            Self::Fast => 1,
        }
    }

    pub fn key_delay_ms(self) -> u64 {
        match self {
            Self::Deliberate => 35,
            Self::Balanced => 12,
            Self::Fast => 4,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VoiceSource {
    /// Remote or local whisper.cpp HTTP server (e.g. Whisper Large-v3-Turbo on GPU).
    Whisper,
    /// Embedded pure-Rust Sherpa-ONNX local CPU streaming STT (Zipformer-20M int8, zero GPU).
    Sherpa,
    /// Keyboard-only text prompts via the floating command pill or terminal.
    Disabled,
}

impl Default for VoiceSource {
    fn default() -> Self {
        Self::Sherpa
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct LocalBrainConfig {
    /// Chat-completions VLM base URL (e.g. http://127.0.0.1:11434/v1 for Ollama/llama-server, or https://...).
    pub base_url: String,
    /// Vision-language model ID (e.g. "qwen3-vl:8b-instruct", "qwen3-vl:30b-a3b-instruct").
    pub model: String,
    /// Optional Bearer API key (not needed for local Ollama/llama-server/vLLM).
    pub api_key: Option<String>,
    /// Automatic 2-pass zoomed crop-and-refine before clicking (~250 ms, cuts click error from ~10px to ~1-2px).
    pub zoom_refine: bool,
}

impl Default for LocalBrainConfig {
    fn default() -> Self {
        Self {
            base_url: "http://127.0.0.1:11434/v1".to_string(),
            model: "qwen3-vl:8b-instruct".to_string(),
            api_key: None,
            zoom_refine: true,
        }
    }
}

impl LocalBrainConfig {
    pub fn resolve_api_key(&self) -> Option<String> {
        std::env::var("SKYDIVE_API_KEY")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                std::env::var("OPENAI_API_KEY")
                    .ok()
                    .filter(|s| !s.trim().is_empty())
            })
            .or_else(|| self.api_key.clone().filter(|s| !s.trim().is_empty()))
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct CaptureConfig {
    /// Target frames per second streamed when the screen is changing (1.0 - 2.0 recommended).
    pub max_fps: f32,
    /// Maximum width in pixels when downscaling frames before JPEG encoding.
    pub max_width: u32,
    /// JPEG compression quality (1-100). 80-85 keeps UI text sharp at tiny byte sizes.
    pub jpeg_quality: u8,
    /// Perceptual dHash Hamming distance threshold (0-64). Static frames below this are skipped.
    pub diff_threshold: u32,
    /// Even if screen is unchanged, send a keep-alive refresh frame after this many seconds.
    pub heartbeat_secs: u64,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            max_fps: 2.0,
            max_width: 1280,
            jpeg_quality: 85,
            diff_threshold: 3,
            heartbeat_secs: 15,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SafetyConfig {
    /// Pause and request confirmation before sensitive actions (send, delete, pay, destructive hotkeys).
    pub confirm_sensitive_actions: bool,
    /// Pause immediately if user physically moves the mouse while agent is acting.
    pub yield_on_human_mouse_move: bool,
    /// Pixel movement threshold to treat cursor motion as human takeover.
    pub human_takeover_px: i32,
    /// Auto-confirm countdown in seconds when confirm_sensitive_actions is enabled (0 = require explicit approval).
    pub sensitive_pause_secs: u64,
}

impl Default for SafetyConfig {
    fn default() -> Self {
        Self {
            confirm_sensitive_actions: false,
            yield_on_human_mouse_move: true,
            human_takeover_px: 35,
            sensitive_pause_secs: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BudgetConfig {
    /// Soft session cap on streamed image frames before reaching 100%.
    pub max_frames_per_session: u64,
    /// Pause and ask to continue once 50% of session budget is reached.
    pub pause_at_fifty_percent: bool,
}

impl Default for BudgetConfig {
    fn default() -> Self {
        Self {
            max_frames_per_session: 3600,
            pause_at_fifty_percent: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct OverlayConfig {
    /// Show the top-center floating command pill and transparent click-through annotation layer.
    pub enabled: bool,
    /// Accent color in #RRGGBB hex for circles, arrows, and active pill glow.
    pub accent_hex: String,
    /// Background color in #RRGGBB hex for floating notes and command pill.
    pub bg_hex: String,
    /// Text color in #RRGGBB hex for floating notes and command pill.
    pub text_hex: String,
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            accent_hex: "#38BDF8".to_string(),
            bg_hex: "#0F172A".to_string(),
            text_hex: "#F8FAFC".to_string(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    pub action_speed: ActionSpeed,
    pub voice_source: VoiceSource,
    /// Whisper.cpp HTTP `/inference` URL used when `voice_source = "whisper"`.
    pub whisper_url: String,
    /// Persistent user preferences sent to the model (e.g. "Prefer Firefox over Chrome").
    pub custom_instructions: String,
    #[serde(alias = "brain")]
    pub local_brain: LocalBrainConfig,
    pub capture: CaptureConfig,
    pub safety: SafetyConfig,
    pub budget: BudgetConfig,
    pub overlay: OverlayConfig,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            action_speed: ActionSpeed::Balanced,
            voice_source: VoiceSource::Sherpa,
            whisper_url: "http://127.0.0.1:11436/inference".to_string(),
            custom_instructions: String::new(),
            local_brain: LocalBrainConfig::default(),
            capture: CaptureConfig::default(),
            safety: SafetyConfig::default(),
            budget: BudgetConfig::default(),
            overlay: OverlayConfig::default(),
        }
    }
}

impl Config {
    pub fn config_dir() -> Result<PathBuf> {
        let base = dirs::config_dir().context("Could not resolve XDG config directory")?;
        Ok(base.join("open-skydive"))
    }

    pub fn config_path() -> Result<PathBuf> {
        Ok(Self::config_dir()?.join("config.toml"))
    }

    pub fn data_dir() -> Result<PathBuf> {
        let base = dirs::data_local_dir().context("Could not resolve XDG local data directory")?;
        Ok(base.join("open-skydive"))
    }

    pub fn portal_token_path() -> Result<PathBuf> {
        Ok(Self::data_dir()?.join("portal-token"))
    }

    pub fn load() -> Result<Self> {
        let path = Self::config_path()?;
        if !path.exists() {
            return Ok(Self::default());
        }
        let raw = fs::read_to_string(&path)
            .with_context(|| format!("Failed reading config at {}", path.display()))?;
        let cfg: Self = toml::from_str(&raw)
            .with_context(|| format!("Invalid TOML in {}", path.display()))?;
        Ok(cfg)
    }

    pub fn write_default(force: bool) -> Result<PathBuf> {
        use std::os::unix::fs::PermissionsExt;
        let dir = Self::config_dir()?;
        fs::create_dir_all(&dir)?;
        let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
        let path = dir.join("config.toml");
        if path.exists() && !force {
            return Ok(path);
        }
        let sample = Self::sample_toml();
        fs::write(&path, sample)?;
        fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
        Ok(path)
    }

    /// Warn if config.toml contains an API key and is readable by group/others.
    pub fn check_config_permissions(&self) -> Option<String> {
        use std::os::unix::fs::PermissionsExt;
        if self
            .local_brain
            .api_key
            .as_deref()
            .unwrap_or("")
            .trim()
            .is_empty()
        {
            return None;
        }
        let path = Self::config_path().ok()?;
        let meta = fs::metadata(&path).ok()?;
        let mode = meta.permissions().mode();
        if mode & 0o077 != 0 {
            return Some(format!(
                "Security warning: {} contains an api_key and has mode {:o}; run `chmod 600 {}`",
                path.display(),
                mode & 0o777,
                path.display()
            ));
        }
        None
    }

    pub fn sample_toml() -> String {
        r##"# Open Skydive configuration — plug in any local or SSH-tunneled Vision-Language Model

# Cursor and typing pacing: "deliberate" | "balanced" | "fast"
action_speed = "balanced"

# Voice input mode: "whisper" (whisper-server HTTP) | "sherpa" (embedded CPU STT) | "disabled" (text only)
voice_source = "sherpa"
whisper_url = "http://127.0.0.1:11436/inference"

# Persistent instructions appended to every session
custom_instructions = ""

[local_brain]
# Any chat-completions vision+tool-calling endpoint (Ollama, llama-server, vLLM, or HTTPS)
base_url = "http://127.0.0.1:11434/v1"
model = "qwen3-vl:8b-instruct"
# api_key = ""
zoom_refine = true

[capture]
max_fps = 2.0
max_width = 1280
jpeg_quality = 85
diff_threshold = 3
heartbeat_secs = 15

[safety]
confirm_sensitive_actions = false
yield_on_human_mouse_move = true
human_takeover_px = 35
sensitive_pause_secs = 0

[budget]
max_frames_per_session = 3600
pause_at_fifty_percent = false

[overlay]
enabled = true
accent_hex = "#38BDF8"
bg_hex = "#0F172A"
text_hex = "#F8FAFC"
"##
        .to_string()
    }
}
