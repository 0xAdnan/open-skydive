use crate::brain::{DesktopAction, MouseButton};
use anyhow::{Result, anyhow};
use serde_json::{Value, json};

/// Canonical tool declarations in uppercase-type format (used by realtime WebSocket setup).
pub fn tool_declarations_realtime() -> Value {
    json!([
        {
            "name": "click",
            "description": "Single left-click at normalized desktop coordinates (0..1000). Use exact @x,y from on-screen controls whenever listed.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER", "description": "Horizontal coordinate 0..1000" },
                    "y": { "type": "NUMBER", "description": "Vertical coordinate 0..1000" },
                    "button": { "type": "STRING", "enum": ["left", "right", "middle"] },
                    "double": { "type": "BOOLEAN", "description": "True for double-click" },
                    "description": { "type": "STRING", "description": "Short label of UI element being clicked" },
                    "sensitive": { "type": "BOOLEAN", "description": "True if clicking triggers send, delete, pay, submit, or irreversible action" }
                },
                "required": ["x", "y", "description"]
            }
        },
        {
            "name": "double_click",
            "description": "Double-click at normalized coordinates (0..1000). Use to open files, videos, audio, folders, or desktop icons in Linux file managers.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER", "description": "Horizontal coordinate 0..1000" },
                    "y": { "type": "NUMBER", "description": "Vertical coordinate 0..1000" },
                    "description": { "type": "STRING", "description": "Short label of UI element being double-clicked" }
                },
                "required": ["x", "y", "description"]
            }
        },
        {
            "name": "right_click",
            "description": "Right-click at normalized coordinates (0..1000) to open a context menu.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER", "description": "Horizontal coordinate 0..1000" },
                    "y": { "type": "NUMBER", "description": "Vertical coordinate 0..1000" },
                    "description": { "type": "STRING", "description": "Short label of UI element being right-clicked" }
                },
                "required": ["x", "y", "description"]
            }
        },
        {
            "name": "move_mouse",
            "description": "Move the pointer to normalized desktop coordinates (0..1000) without clicking.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER" },
                    "y": { "type": "NUMBER" }
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "drag",
            "description": "Press left mouse button at (from_x, from_y) and drag to (to_x, to_y) in 0..1000 coordinates.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "from_x": { "type": "NUMBER" },
                    "from_y": { "type": "NUMBER" },
                    "to_x": { "type": "NUMBER" },
                    "to_y": { "type": "NUMBER" },
                    "description": { "type": "STRING" }
                },
                "required": ["from_x", "from_y", "to_x", "to_y"]
            }
        },
        {
            "name": "scroll",
            "description": "Scroll mouse wheel at normalized coordinates (x, y). Positive delta_y scrolls down, negative scrolls up.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER" },
                    "y": { "type": "NUMBER" },
                    "delta_y": { "type": "INTEGER", "description": "Vertical scroll steps (positive = down, negative = up)" },
                    "delta_x": { "type": "INTEGER", "description": "Horizontal scroll steps" }
                },
                "required": ["x", "y", "delta_y"]
            }
        },
        {
            "name": "type_text",
            "description": "Type text into the focused field. Optionally pass x, y (0..1000) to click the field first and clear_first=true to replace existing text.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "text": { "type": "STRING" },
                    "x": { "type": "NUMBER", "description": "Optional horizontal coordinate 0..1000 to click before typing" },
                    "y": { "type": "NUMBER", "description": "Optional vertical coordinate 0..1000 to click before typing" },
                    "clear_first": { "type": "BOOLEAN", "description": "Select-all and clear existing text before typing" },
                    "press_enter": { "type": "BOOLEAN", "description": "Press Enter after typing" },
                    "sensitive": { "type": "BOOLEAN", "description": "True if submitting a message, command, or form" }
                },
                "required": ["text"]
            }
        },
        {
            "name": "press_key",
            "description": "Press a key or keyboard shortcut, e.g. 'ctrl+l', 'Return', 'Escape', 'alt+Tab', 'ctrl+shift+t'.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "keys": { "type": "STRING" },
                    "sensitive": { "type": "BOOLEAN" }
                },
                "required": ["keys"]
            }
        },
        {
            "name": "annotate_circle",
            "description": "Draw a glowing highlight circle on the click-through overlay to point out a UI element.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER" },
                    "y": { "type": "NUMBER" },
                    "radius": { "type": "NUMBER", "description": "Radius in normalized 0..1000 units (default 28)" },
                    "label": { "type": "STRING" }
                },
                "required": ["x", "y"]
            }
        },
        {
            "name": "annotate_arrow",
            "description": "Draw an arrow on screen from (from_x, from_y) pointing to (to_x, to_y).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "from_x": { "type": "NUMBER" },
                    "from_y": { "type": "NUMBER" },
                    "to_x": { "type": "NUMBER" },
                    "to_y": { "type": "NUMBER" },
                    "label": { "type": "STRING" }
                },
                "required": ["from_x", "from_y", "to_x", "to_y"]
            }
        },
        {
            "name": "annotate_box",
            "description": "Draw a highlighted rectangle over a region of the screen.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER" },
                    "y": { "type": "NUMBER" },
                    "width": { "type": "NUMBER" },
                    "height": { "type": "NUMBER" },
                    "label": { "type": "STRING" }
                },
                "required": ["x", "y", "width", "height"]
            }
        },
        {
            "name": "annotate_note",
            "description": "Display a floating on-screen text note near (x, y) to guide or answer the user.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "x": { "type": "NUMBER" },
                    "y": { "type": "NUMBER" },
                    "text": { "type": "STRING" }
                },
                "required": ["x", "y", "text"]
            }
        },
        {
            "name": "clear_annotations",
            "description": "Clear all on-screen drawings, circles, arrows, and notes.",
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        },
        {
            "name": "launch_app",
            "description": "Launch any installed Linux desktop application by name (searches APT, Snap, Flatpak, and user .desktop entries — e.g. 'teams', 'docker', 'files', 'settings', 'terminal', 'brave', 'chrome', 'firefox', 'vscode', 'calculator', 'spotify').",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "app": { "type": "STRING", "description": "Application name (e.g. 'Microsoft Teams', 'Docker', 'Files')" }
                },
                "required": ["app"]
            }
        },
        {
            "name": "close_app",
            "description": "Quit ALL windows/processes of a single-window application by name (e.g. 'docker', 'teams', 'calculator'). WARNING: NEVER use this on a browser (brave/chrome/firefox) when you only want to close ONE window — use list_windows + close_window(window_id) instead!",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "app": { "type": "STRING", "description": "Name of the application to quit completely" }
                },
                "required": ["app"]
            }
        },
        {
            "name": "list_windows",
            "description": "List all currently open desktop windows with their exact window_id, title, app wm_class, focused state, and screen bounds.",
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        },
        {
            "name": "focus_window",
            "description": "Bring one specific open window to the front by window_id (from list_windows).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "window_id": { "type": "INTEGER", "description": "Window ID from list_windows" }
                },
                "required": ["window_id"]
            }
        },
        {
            "name": "close_window",
            "description": "Close ONLY one specific open window by window_id (from list_windows), leaving all other windows of the same app untouched.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "window_id": { "type": "INTEGER", "description": "Window ID from list_windows" }
                },
                "required": ["window_id"]
            }
        },
        {
            "name": "minimize_window",
            "description": "Minimize one specific open window by window_id (from list_windows).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "window_id": { "type": "INTEGER", "description": "Window ID from list_windows" }
                },
                "required": ["window_id"]
            }
        },
        {
            "name": "add_trigger",
            "description": "Create an instant local on-the-fly trigger rule fired by a finger snap, double snap, clap, or spoken phrase. Runs locally in <40ms without waiting on the model.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "trigger_type": { "type": "STRING", "enum": ["snap", "double_snap", "clap", "phrase"] },
                    "phrase": { "type": "STRING", "description": "Required only when trigger_type is 'phrase'" },
                    "action_kind": { "type": "STRING", "enum": ["press_key", "launch_app", "close_app", "open_url", "open_folder", "open_file", "volume_change", "volume_mute", "type_text"] },
                    "target": { "type": "STRING", "description": "Argument for the action (e.g. 'ctrl+w', 'space', 'teams', 'https://youtube.com', 'Desktop', 'Desktop/demo.mp4', '-10', 'true')" },
                    "label": { "type": "STRING", "description": "Short human-readable description shown in the HUD when fired" }
                },
                "required": ["trigger_type", "action_kind", "target"]
            }
        },
        {
            "name": "list_triggers",
            "description": "List all currently active on-the-fly snap/clap/phrase trigger rules.",
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        },
        {
            "name": "remove_trigger",
            "description": "Remove one or all active on-the-fly trigger rules.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "id": { "type": "STRING", "description": "Rule ID or label to remove" },
                    "trigger_type": { "type": "STRING", "enum": ["snap", "double_snap", "clap", "phrase"] },
                    "all": { "type": "BOOLEAN", "description": "True to clear all triggers" }
                }
            }
        },
        {
            "name": "open_url",
            "description": "Open an http:// or https:// URL in the user's default Linux web browser.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "url": { "type": "STRING", "description": "Full https:// URL to open" }
                },
                "required": ["url"]
            }
        },
        {
            "name": "open_folder",
            "description": "Open a folder in the file manager directly (e.g. 'Desktop', 'Downloads', 'Documents', 'Home', 'Pictures', 'Videos', or '~/Documents/open-skydive').",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "path": { "type": "STRING", "description": "Folder name or path under home directory" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "open_file",
            "description": "Open or play a file (video, audio, PDF, image, document) inside the user's home directory using its default Linux app (e.g. 'Desktop/demo.mp4', 'Downloads/report.pdf', 'Music/track.mp3'). Prefer this over clicking files in the file manager.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "path": { "type": "STRING", "description": "File path relative to home directory (e.g. 'Desktop/demo.mp4') or full path under ~" }
                },
                "required": ["path"]
            }
        },
        {
            "name": "show_desktop",
            "description": "Show the Linux desktop by hiding open windows (closes nothing). Use when the user says 'show desktop' or 'go to desktop'.",
            "parameters": {
                "type": "OBJECT",
                "properties": {}
            }
        },
        {
            "name": "volume_change",
            "description": "Adjust Linux system audio volume up or down via PipeWire (e.g. +10 or -10).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "delta_percent": { "type": "INTEGER", "description": "Volume delta in percent, e.g. 10 or -10" }
                },
                "required": ["delta_percent"]
            }
        },
        {
            "name": "volume_mute",
            "description": "Mute or unmute Linux system audio via PipeWire.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "mute": { "type": "BOOLEAN", "description": "true to mute, false to unmute" }
                },
                "required": ["mute"]
            }
        },
        {
            "name": "wait",
            "description": "Wait briefly for an app or webpage to finish loading (max 5000ms).",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "ms": { "type": "INTEGER" }
                },
                "required": ["ms"]
            }
        },
        {
            "name": "task_complete",
            "description": "Signal that the user's current request is finished.",
            "parameters": {
                "type": "OBJECT",
                "properties": {
                    "summary": { "type": "STRING" }
                },
                "required": ["summary"]
            }
        }
    ])
}

/// Standard JSON Schema tool declarations (`{ type: "function", function: ... }`) for HTTP chat-completions VLMs.
pub fn tool_declarations_chat_http() -> Value {
    let arr = tool_declarations_realtime()
        .as_array()
        .cloned()
        .unwrap_or_default();
    let mapped: Vec<Value> = arr
        .into_iter()
        .map(|mut d| {
            if let Some(params) = d.get_mut("parameters") {
                lowercase_schema_types(params);
            }
            json!({
                "type": "function",
                "function": d
            })
        })
        .collect();
    Value::Array(mapped)
}

fn lowercase_schema_types(v: &mut Value) {
    match v {
        Value::Object(map) => {
            if let Some(Value::String(t)) = map.get_mut("type") {
                *t = t.to_lowercase();
            }
            for val in map.values_mut() {
                lowercase_schema_types(val);
            }
        }
        Value::Array(arr) => {
            for val in arr.iter_mut() {
                lowercase_schema_types(val);
            }
        }
        _ => {}
    }
}

/// Parse a named tool call and JSON arguments into a typed `DesktopAction`.
pub fn parse_tool_call(name: &str, args: &Value) -> Result<DesktopAction> {
    let f = |k: &str| args.get(k).and_then(|v| v.as_f64());
    let i = |k: &str| args.get(k).and_then(|v| v.as_i64());
    let b = |k: &str| args.get(k).and_then(|v| v.as_bool()).unwrap_or(false);
    let s = |k: &str| {
        args.get(k)
            .and_then(|v| v.as_str())
            .map(|v| v.to_string())
    };

    match name {
        "click" => {
            let button = match s("button").as_deref() {
                Some("right") => MouseButton::Right,
                Some("middle") => MouseButton::Middle,
                _ => MouseButton::Left,
            };
            Ok(DesktopAction::Click {
                x: f("x").ok_or_else(|| anyhow!("missing x"))?,
                y: f("y").ok_or_else(|| anyhow!("missing y"))?,
                button,
                double: b("double"),
                description: s("description").unwrap_or_default(),
                sensitive: b("sensitive"),
            })
        }
        "double_click" => Ok(DesktopAction::Click {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
            button: MouseButton::Left,
            double: true,
            description: s("description").unwrap_or_default(),
            sensitive: false,
        }),
        "right_click" => Ok(DesktopAction::Click {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
            button: MouseButton::Right,
            double: false,
            description: s("description").unwrap_or_default(),
            sensitive: false,
        }),
        "move_mouse" => Ok(DesktopAction::MoveMouse {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
        }),
        "drag" => Ok(DesktopAction::Drag {
            from_x: f("from_x").ok_or_else(|| anyhow!("missing from_x"))?,
            from_y: f("from_y").ok_or_else(|| anyhow!("missing from_y"))?,
            to_x: f("to_x").ok_or_else(|| anyhow!("missing to_x"))?,
            to_y: f("to_y").ok_or_else(|| anyhow!("missing to_y"))?,
            description: s("description").unwrap_or_default(),
        }),
        "scroll" => Ok(DesktopAction::Scroll {
            x: f("x").unwrap_or(500.0),
            y: f("y").unwrap_or(500.0),
            delta_y: i("delta_y").unwrap_or(0).clamp(-30, 30) as i32,
            delta_x: i("delta_x").unwrap_or(0).clamp(-30, 30) as i32,
        }),
        "type_text" => Ok(DesktopAction::TypeText {
            text: s("text").ok_or_else(|| anyhow!("missing text"))?,
            x: f("x"),
            y: f("y"),
            clear_first: b("clear_first"),
            press_enter: b("press_enter"),
            sensitive: b("sensitive"),
        }),
        "press_key" => Ok(DesktopAction::PressKey {
            keys: s("keys").ok_or_else(|| anyhow!("missing keys"))?,
            sensitive: b("sensitive"),
        }),
        "annotate_circle" => Ok(DesktopAction::AnnotateCircle {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
            radius: f("radius").unwrap_or(28.0).clamp(6.0, 250.0),
            label: s("label"),
        }),
        "annotate_arrow" => Ok(DesktopAction::AnnotateArrow {
            from_x: f("from_x").ok_or_else(|| anyhow!("missing from_x"))?,
            from_y: f("from_y").ok_or_else(|| anyhow!("missing from_y"))?,
            to_x: f("to_x").ok_or_else(|| anyhow!("missing to_x"))?,
            to_y: f("to_y").ok_or_else(|| anyhow!("missing to_y"))?,
            label: s("label"),
        }),
        "annotate_box" => Ok(DesktopAction::AnnotateBox {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
            width: f("width").ok_or_else(|| anyhow!("missing width"))?,
            height: f("height").ok_or_else(|| anyhow!("missing height"))?,
            label: s("label"),
        }),
        "annotate_note" => Ok(DesktopAction::AnnotateNote {
            x: f("x").ok_or_else(|| anyhow!("missing x"))?,
            y: f("y").ok_or_else(|| anyhow!("missing y"))?,
            text: s("text").ok_or_else(|| anyhow!("missing text"))?,
        }),
        "clear_annotations" => Ok(DesktopAction::ClearAnnotations),
        "launch_app" => Ok(DesktopAction::LaunchApp {
            app: s("app").ok_or_else(|| anyhow!("missing app"))?,
        }),
        "close_app" => Ok(DesktopAction::CloseApp {
            app: s("app").ok_or_else(|| anyhow!("missing app"))?,
        }),
        "open_url" => Ok(DesktopAction::OpenUrl {
            url: s("url").ok_or_else(|| anyhow!("missing url"))?,
        }),
        "open_folder" => Ok(DesktopAction::OpenFolder {
            path: s("path").ok_or_else(|| anyhow!("missing path"))?,
        }),
        "open_file" => Ok(DesktopAction::OpenFile {
            path: s("path").ok_or_else(|| anyhow!("missing path"))?,
        }),
        "show_desktop" => Ok(DesktopAction::ShowDesktop),
        "volume_change" => Ok(DesktopAction::VolumeChange {
            delta_percent: i("delta_percent").unwrap_or(10).clamp(-50, 50) as i32,
        }),
        "volume_mute" => Ok(DesktopAction::VolumeMute { mute: b("mute") }),
        "list_windows" => Ok(DesktopAction::ListWindows),
        "focus_window" => Ok(DesktopAction::FocusWindow {
            window_id: i("window_id").ok_or_else(|| anyhow!("missing window_id"))? as u32,
        }),
        "close_window" => Ok(DesktopAction::CloseWindow {
            window_id: i("window_id").ok_or_else(|| anyhow!("missing window_id"))? as u32,
        }),
        "minimize_window" => Ok(DesktopAction::MinimizeWindow {
            window_id: i("window_id").ok_or_else(|| anyhow!("missing window_id"))? as u32,
        }),
        "add_trigger" => Ok(DesktopAction::AddTrigger {
            trigger_type: s("trigger_type").ok_or_else(|| anyhow!("missing trigger_type"))?,
            phrase: s("phrase"),
            action_kind: s("action_kind").ok_or_else(|| anyhow!("missing action_kind"))?,
            target: s("target").ok_or_else(|| anyhow!("missing target"))?,
            label: s("label"),
        }),
        "list_triggers" => Ok(DesktopAction::ListTriggers),
        "remove_trigger" => Ok(DesktopAction::RemoveTrigger {
            id: s("id"),
            trigger_type: s("trigger_type"),
            all: b("all"),
        }),
        "wait" => Ok(DesktopAction::Wait {
            ms: (i("ms").unwrap_or(500).clamp(50, 5000)) as u64,
        }),
        "task_complete" => Ok(DesktopAction::TaskComplete {
            summary: s("summary").unwrap_or_else(|| "Task completed".to_string()),
        }),
        other => Err(anyhow!("Unknown tool '{other}'")),
    }
}

pub fn action_tool_name(action: &DesktopAction) -> &'static str {
    match action {
        DesktopAction::Click { .. } => "click",
        DesktopAction::MoveMouse { .. } => "move_mouse",
        DesktopAction::Drag { .. } => "drag",
        DesktopAction::Scroll { .. } => "scroll",
        DesktopAction::TypeText { .. } => "type_text",
        DesktopAction::PressKey { .. } => "press_key",
        DesktopAction::AnnotateCircle { .. } => "annotate_circle",
        DesktopAction::AnnotateArrow { .. } => "annotate_arrow",
        DesktopAction::AnnotateBox { .. } => "annotate_box",
        DesktopAction::AnnotateNote { .. } => "annotate_note",
        DesktopAction::ClearAnnotations => "clear_annotations",
        DesktopAction::LaunchApp { .. } => "launch_app",
        DesktopAction::CloseApp { .. } => "close_app",
        DesktopAction::OpenUrl { .. } => "open_url",
        DesktopAction::OpenFolder { .. } => "open_folder",
        DesktopAction::OpenFile { .. } => "open_file",
        DesktopAction::ShowDesktop => "show_desktop",
        DesktopAction::VolumeChange { .. } => "volume_change",
        DesktopAction::VolumeMute { .. } => "volume_mute",
        DesktopAction::ListWindows => "list_windows",
        DesktopAction::FocusWindow { .. } => "focus_window",
        DesktopAction::CloseWindow { .. } => "close_window",
        DesktopAction::MinimizeWindow { .. } => "minimize_window",
        DesktopAction::AddTrigger { .. } => "add_trigger",
        DesktopAction::ListTriggers => "list_triggers",
        DesktopAction::RemoveTrigger { .. } => "remove_trigger",
        DesktopAction::Wait { .. } => "wait",
        DesktopAction::TaskComplete { .. } => "task_complete",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chat_http_schema_lowercases_all_json_schema_types() {
        let tools = tool_declarations_chat_http();
        let arr = tools.as_array().expect("tools array");
        assert!(arr.len() >= 25);
        for item in arr {
            assert_eq!(item["type"], "function");
            let params_type = item["function"]["parameters"]["type"]
                .as_str()
                .expect("parameters.type");
            assert_eq!(params_type, "object");
        }
    }

    #[test]
    fn parses_click_double_click_and_right_click_variants() {
        let dc = parse_tool_call(
            "double_click",
            &json!({"x": 450, "y": 300, "description": "demo.mp4"}),
        )
        .unwrap();
        match dc {
            DesktopAction::Click {
                x,
                y,
                button,
                double,
                description,
                ..
            } => {
                assert_eq!(x, 450.0);
                assert_eq!(y, 300.0);
                assert_eq!(button, MouseButton::Left);
                assert!(double);
                assert_eq!(description, "demo.mp4");
            }
            _ => panic!("expected Click"),
        }

        let rc = parse_tool_call(
            "right_click",
            &json!({"x": 120, "y": 80, "description": "file row"}),
        )
        .unwrap();
        assert!(matches!(
            rc,
            DesktopAction::Click {
                button: MouseButton::Right,
                double: false,
                ..
            }
        ));
    }

    #[test]
    fn parses_type_text_with_optional_click_and_clear() {
        let act = parse_tool_call(
            "type_text",
            &json!({"text": "rust async", "x": 500, "y": 60, "clear_first": true, "press_enter": true}),
        )
        .unwrap();
        match act {
            DesktopAction::TypeText {
                text,
                x,
                y,
                clear_first,
                press_enter,
                ..
            } => {
                assert_eq!(text, "rust async");
                assert_eq!(x, Some(500.0));
                assert_eq!(y, Some(60.0));
                assert!(clear_first);
                assert!(press_enter);
            }
            _ => panic!("expected TypeText"),
        }
    }

    #[test]
    fn parses_open_file_show_desktop_and_clamps_volume_wait() {
        assert!(matches!(
            parse_tool_call("open_file", &json!({"path": "Desktop/demo.mp4"})).unwrap(),
            DesktopAction::OpenFile { .. }
        ));
        assert!(matches!(
            parse_tool_call("show_desktop", &json!({})).unwrap(),
            DesktopAction::ShowDesktop
        ));
        assert!(matches!(
            parse_tool_call("volume_change", &json!({"delta_percent": 999})).unwrap(),
            DesktopAction::VolumeChange { delta_percent: 50 }
        ));
        assert!(matches!(
            parse_tool_call("wait", &json!({"ms": 99999})).unwrap(),
            DesktopAction::Wait { ms: 5000 }
        ));
    }

    #[test]
    fn rejects_unknown_tool_and_missing_required_fields() {
        assert!(parse_tool_call("drop_database", &json!({})).is_err());
        assert!(parse_tool_call("click", &json!({"x": 100})).is_err());
        assert!(parse_tool_call("open_file", &json!({})).is_err());
    }
}
