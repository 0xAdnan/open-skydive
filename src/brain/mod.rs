use serde::{Deserialize, Serialize};

pub mod grounding;
pub mod http_vlm;
pub mod realtime_ws;
pub mod tools;

/// Normalized coordinates in `[0, 1000]` matching Gemini's spatial grounding convention.
/// `(0, 0)` is top-left of the captured desktop, `(1000, 1000)` is bottom-right.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct NormPoint {
    pub x: f64,
    pub y: f64,
}

impl NormPoint {
    pub fn to_screen(self, width: u32, height: u32) -> (f64, f64) {
        let nx = self.x.clamp(0.0, 1000.0) / 1000.0;
        let ny = self.y.clamp(0.0, 1000.0) / 1000.0;
        (nx * (width as f64), ny * (height as f64))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MouseButton {
    Left,
    Right,
    Middle,
}

impl MouseButton {
    /// Linux Evdev button codes expected by org.freedesktop.portal.RemoteDesktop.
    pub fn evdev_code(self) -> i32 {
        match self {
            Self::Left => 272,   // BTN_LEFT
            Self::Right => 273,  // BTN_RIGHT
            Self::Middle => 274, // BTN_MIDDLE
        }
    }
}

/// Unified desktop + annotation actions emitted by any Brain implementation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DesktopAction {
    Click {
        x: f64,
        y: f64,
        #[serde(default = "default_left")]
        button: MouseButton,
        #[serde(default)]
        double: bool,
        #[serde(default)]
        description: String,
        #[serde(default)]
        sensitive: bool,
    },
    MoveMouse {
        x: f64,
        y: f64,
    },
    Drag {
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        #[serde(default)]
        description: String,
    },
    Scroll {
        x: f64,
        y: f64,
        /// Negative scrolls up, positive scrolls down (in discrete wheel notches).
        delta_y: i32,
        #[serde(default)]
        delta_x: i32,
    },
    TypeText {
        text: String,
        #[serde(default)]
        x: Option<f64>,
        #[serde(default)]
        y: Option<f64>,
        #[serde(default)]
        clear_first: bool,
        #[serde(default)]
        press_enter: bool,
        #[serde(default)]
        sensitive: bool,
    },
    PressKey {
        /// Key combo like "ctrl+l", "Return", "alt+Tab", "ctrl+shift+t", "Escape".
        keys: String,
        #[serde(default)]
        sensitive: bool,
    },
    AnnotateCircle {
        x: f64,
        y: f64,
        #[serde(default = "default_radius")]
        radius: f64,
        #[serde(default)]
        label: Option<String>,
    },
    AnnotateArrow {
        from_x: f64,
        from_y: f64,
        to_x: f64,
        to_y: f64,
        #[serde(default)]
        label: Option<String>,
    },
    AnnotateBox {
        x: f64,
        y: f64,
        width: f64,
        height: f64,
        #[serde(default)]
        label: Option<String>,
    },
    AnnotateNote {
        x: f64,
        y: f64,
        text: String,
    },
    ClearAnnotations,
    Wait {
        ms: u64,
    },
    LaunchApp {
        app: String,
    },
    CloseApp {
        app: String,
    },
    OpenUrl {
        url: String,
    },
    OpenFolder {
        path: String,
    },
    OpenFile {
        path: String,
    },
    ShowDesktop,
    VolumeChange {
        delta_percent: i32,
    },
    VolumeMute {
        mute: bool,
    },
    ListWindows,
    FocusWindow {
        window_id: u32,
    },
    CloseWindow {
        window_id: u32,
    },
    MinimizeWindow {
        window_id: u32,
    },
    AddTrigger {
        trigger_type: String,
        #[serde(default)]
        phrase: Option<String>,
        action_kind: String,
        target: String,
        #[serde(default)]
        label: Option<String>,
    },
    ListTriggers,
    RemoveTrigger {
        #[serde(default)]
        id: Option<String>,
        #[serde(default)]
        trigger_type: Option<String>,
        #[serde(default)]
        all: bool,
    },
    TaskComplete {
        summary: String,
    },
}

fn default_left() -> MouseButton {
    MouseButton::Left
}

fn default_radius() -> f64 {
    28.0
}

impl DesktopAction {
    pub fn short_label(&self) -> String {
        match self {
            Self::Click {
                x,
                y,
                button,
                double,
                description,
                ..
            } => {
                let kind = if *double {
                    "Double-click"
                } else {
                    match button {
                        MouseButton::Left => "Click",
                        MouseButton::Right => "Right-click",
                        MouseButton::Middle => "Middle-click",
                    }
                };
                if description.is_empty() {
                    format!("{kind} ({x:.0}, {y:.0})")
                } else {
                    format!("{kind}: {description}")
                }
            }
            Self::MoveMouse { x, y } => format!("Move cursor ({x:.0}, {y:.0})"),
            Self::Drag {
                from_x,
                from_y,
                to_x,
                to_y,
                description,
            } => {
                if description.is_empty() {
                    format!("Drag ({from_x:.0},{from_y:.0}) → ({to_x:.0},{to_y:.0})")
                } else {
                    format!("Drag: {description}")
                }
            }
            Self::Scroll { delta_y, .. } => {
                if *delta_y < 0 {
                    format!("Scroll up ({})", delta_y.abs())
                } else {
                    format!("Scroll down ({delta_y})")
                }
            }
            Self::TypeText { text, press_enter, .. } => {
                let preview: String = text.chars().take(36).collect();
                let suffix = if *press_enter { " + Enter" } else { "" };
                format!("Type \"{preview}\"{suffix}")
            }
            Self::PressKey { keys, .. } => format!("Press {keys}"),
            Self::AnnotateCircle { label, .. } => format!(
                "Highlight circle{}",
                label.as_deref().map(|l| format!(": {l}")).unwrap_or_default()
            ),
            Self::AnnotateArrow { label, .. } => format!(
                "Draw arrow{}",
                label.as_deref().map(|l| format!(": {l}")).unwrap_or_default()
            ),
            Self::AnnotateBox { label, .. } => format!(
                "Highlight region{}",
                label.as_deref().map(|l| format!(": {l}")).unwrap_or_default()
            ),
            Self::AnnotateNote { text, .. } => {
                let preview: String = text.chars().take(36).collect();
                format!("Note: {preview}")
            }
            Self::ClearAnnotations => "Clear screen drawings".to_string(),
            Self::Wait { ms } => format!("Wait {ms}ms"),
            Self::LaunchApp { app } => format!("Launch app: {app}"),
            Self::CloseApp { app } => format!("Close app: {app}"),
            Self::OpenUrl { url } => format!("Open URL: {url}"),
            Self::OpenFolder { path } => format!("Open folder: {path}"),
            Self::OpenFile { path } => format!("Open file: {path}"),
            Self::ShowDesktop => "Show desktop".to_string(),
            Self::VolumeChange { delta_percent } => {
                if *delta_percent >= 0 {
                    format!("Volume +{delta_percent}%")
                } else {
                    format!("Volume {delta_percent}%")
                }
            }
            Self::VolumeMute { mute } => {
                if *mute {
                    "Mute audio".to_string()
                } else {
                    "Unmute audio".to_string()
                }
            }
            Self::ListWindows => "List open windows".to_string(),
            Self::FocusWindow { window_id } => format!("Focus window #{window_id}"),
            Self::CloseWindow { window_id } => format!("Close window #{window_id}"),
            Self::MinimizeWindow { window_id } => format!("Minimize window #{window_id}"),
            Self::AddTrigger {
                trigger_type,
                action_kind,
                target,
                label,
                ..
            } => format!(
                "Set trigger ({trigger_type} → {})",
                label
                    .as_deref()
                    .filter(|s| !s.is_empty())
                    .unwrap_or(&format!("{action_kind}: {target}"))
            ),
            Self::ListTriggers => "List active triggers".to_string(),
            Self::RemoveTrigger { all, trigger_type, id } => {
                if *all {
                    "Clear all triggers".to_string()
                } else {
                    format!(
                        "Remove trigger {}",
                        id.as_deref()
                            .or(trigger_type.as_deref())
                            .unwrap_or("")
                    )
                }
            }
            Self::TaskComplete { summary } => format!("Done: {summary}"),
        }
    }
}

/// Incoming events emitted by a live Brain session.
#[derive(Debug, Clone)]
pub enum BrainEvent {
    Ready,
    InputTranscriptDelta(String),
    TextDelta(String),
    AudioPcm24k(Vec<u8>),
    ToolCall {
        call_id: String,
        action: DesktopAction,
    },
    Interrupted,
    TurnComplete,
    GoAway {
        reason: String,
    },
    Usage {
        total_tokens: u64,
    },
    Error(String),
}
