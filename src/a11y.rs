use std::process::Stdio;
use std::time::Duration;
use tokio::process::Command;
use tracing::debug;

/// Compact snapshot of the active Linux window and its visible clickable controls
/// read through AT-SPI2 (Linux's equivalent of macOS AXUIElement), with exact 0..999 centers.
#[derive(Debug, Clone, Default)]
pub struct ScreenAccessibility {
    pub active_app: Option<String>,
    pub window_title: Option<String>,
    pub elements: Vec<String>,
}

impl ScreenAccessibility {
    pub fn format_for_prompt(&self) -> Option<String> {
        let mut lines = Vec::new();
        if let Some(app) = &self.active_app {
            if let Some(win) = &self.window_title {
                lines.push(format!("Front app: {app} | Window: {win}"));
            } else {
                lines.push(format!("Front app: {app}"));
            }
        }
        if !self.elements.is_empty() {
            lines.push(
                "Exact on-screen controls (use these @x,y coordinates whenever your target is listed):"
                    .to_string(),
            );
            for el in &self.elements {
                lines.push(el.clone());
            }
        }
        if lines.is_empty() {
            None
        } else {
            Some(lines.join("\n"))
        }
    }
}

const ATSPI_HELPER_PY: &str = r#"
import json, sys, time
try:
    import gi
    gi.require_version('Atspi', '2.0')
    from gi.repository import Atspi
except Exception:
    print("{}")
    sys.exit(0)

W = max(1, int(sys.argv[1])) if len(sys.argv) > 1 else 1920
H = max(1, int(sys.argv[2])) if len(sys.argv) > 2 else 1080
INTERESTING = {
    'push button', 'toggle button', 'menu item', 'check box', 'radio button',
    'text', 'entry', 'password text', 'combo box', 'page tab', 'link',
    'icon', 'list item', 'table cell', 'menu', 'spin button', 'slider',
}

desktop = Atspi.get_desktop(0)
active_app = None
active_win = None
for i in range(desktop.get_child_count()):
    app = desktop.get_child_at_index(i)
    if not app:
        continue
    aname = (app.get_name() or "").strip()
    if aname in ("", "gjs", "gnome-shell", "open-skydive"):
        continue
    for j in range(app.get_child_count()):
        win = app.get_child_at_index(j)
        if not win:
            continue
        try:
            st = win.get_state_set()
            if st.contains(Atspi.StateType.ACTIVE):
                active_app = aname
                active_win = win
                break
        except Exception:
            pass
    if active_win is not None:
        break

elements = []
seen = []
win_title = None
if active_win is not None:
    try:
        win_title = (active_win.get_name() or "").strip()[:100] or None
    except Exception:
        pass
    queue = [active_win]
    idx = 0
    deadline = time.time() + 0.25
    while idx < len(queue) and len(elements) < 80 and time.time() < deadline:
        node = queue[idx]
        idx += 1
        try:
            role = node.get_role_name()
            st = node.get_state_set()
            if idx > 1 and not (st.contains(Atspi.StateType.SHOWING) or st.contains(Atspi.StateType.VISIBLE)):
                continue
            if role in INTERESTING:
                comp = node.get_component_iface()
                if comp:
                    ext = comp.get_extents(Atspi.CoordType.SCREEN)
                    if ext.width > 2 and ext.height > 2 and ext.x + ext.width > 0 and ext.y + ext.height > 0 and ext.x < W and ext.y < H:
                        lbl = (node.get_name() or node.get_description() or "").strip()
                        lbl = " ".join(lbl.split())[:55]
                        if lbl:
                            cx = max(0, min(999, round((ext.x + ext.width / 2.0) / W * 1000.0)))
                            cy = max(0, min(999, round((ext.y + ext.height / 2.0) / H * 1000.0)))
                            dup = any(l == lbl and abs(x - cx) < 12 and abs(y - cy) < 12 for (l, x, y) in seen)
                            if not dup:
                                seen.append((lbl, cx, cy))
                                short_role = role.replace("push ", "").replace("page ", "")
                                elements.append(f'{short_role} "{lbl}" @{cx},{cy}')
            nchild = min(node.get_child_count(), 60)
            for k in range(nchild):
                ch = node.get_child_at_index(k)
                if ch is not None:
                    queue.append(ch)
        except Exception:
            pass

print(json.dumps({
    "app": active_app,
    "window": win_title,
    "elements": elements,
}))
"#;

/// Query Linux AT-SPI2 for the front app, window title, and visible clickable UI elements
/// with exact 0..999 center coordinates (bounded to 450 ms so it never slows down a turn).
pub async fn snapshot_active_window(screen_w: u32, screen_h: u32) -> ScreenAccessibility {
    let py = if std::path::Path::new("/usr/bin/python3").is_file() {
        "/usr/bin/python3"
    } else {
        "python3"
    };

    let mut cmd = Command::new(py);
    cmd.args([
        "-c",
        ATSPI_HELPER_PY,
        &screen_w.to_string(),
        &screen_h.to_string(),
    ])
    .stdin(Stdio::null())
    .stdout(Stdio::piped())
    .stderr(Stdio::null())
    .kill_on_drop(true);

    let Ok(output) = tokio::time::timeout(Duration::from_millis(450), cmd.output()).await else {
        debug!("AT-SPI2 UI snapshot timed out (450ms)");
        return ScreenAccessibility::default();
    };
    let Ok(output) = output else {
        return ScreenAccessibility::default();
    };
    if !output.status.success() {
        return ScreenAccessibility::default();
    }

    let Ok(val) = serde_json::from_slice::<serde_json::Value>(&output.stdout) else {
        return ScreenAccessibility::default();
    };

    ScreenAccessibility {
        active_app: val
            .get("app")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        window_title: val
            .get("window")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string),
        elements: val
            .get("elements")
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|s| s.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_accessibility_elements_compactly() {
        let snap = ScreenAccessibility {
            active_app: Some("Brave Browser".to_string()),
            window_title: Some("YouTube - Brave".to_string()),
            elements: vec![r#"button "Close Tab" @312,22"#.to_string()],
        };
        let formatted = snap.format_for_prompt().unwrap();
        assert!(formatted.contains("Front app: Brave Browser | Window: YouTube - Brave"));
        assert!(formatted.contains(r#"button "Close Tab" @312,22"#));
    }

    #[test]
    fn empty_accessibility_returns_none() {
        assert!(ScreenAccessibility::default().format_for_prompt().is_none());
    }
}
