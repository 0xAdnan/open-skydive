use crate::brain::grounding::{
    CleanFrame, refine_click_with_zoom_crop, stamp_click_crosshair_on_jpeg,
};
use crate::brain::tools::{action_tool_name, parse_tool_call, tool_declarations_chat_http};
use crate::brain::{BrainEvent, DesktopAction};
use crate::config::LocalBrainConfig;
use crate::safety::redact_secrets;
use anyhow::{Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::Client;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, mpsc};
use tracing::{debug, info, warn};

/// Generic HTTP chat-completions Vision-Language Model brain.
/// Plugs into any local or SSH-tunneled server (`llama-server`, Ollama, vLLM, LM Studio)
/// or HTTPS vision API endpoint.
enum HttpVlmOutgoing {
    UserTurn(String),
    ToolResponse {
        call_id: String,
        name: String,
        result: Value,
    },
    Close,
}

struct SharedFrame {
    seq: u64,
    jpeg: Option<Vec<u8>>,
    clean: Option<CleanFrame>,
}

#[derive(Clone)]
pub struct HttpVlmHandle {
    tx: mpsc::Sender<HttpVlmOutgoing>,
    frame: Arc<Mutex<SharedFrame>>,
    frame_notify: Arc<Notify>,
}

impl HttpVlmHandle {
    pub async fn update_frame(
        &self,
        jpeg: Vec<u8>,
        clean_rgb: Arc<Vec<u8>>,
        width: u32,
        height: u32,
    ) {
        if let Ok(mut guard) = self.frame.lock() {
            guard.seq = guard.seq.wrapping_add(1);
            guard.jpeg = Some(jpeg);
            guard.clean = Some(CleanFrame {
                rgb: clean_rgb,
                width,
                height,
            });
        }
        self.frame_notify.notify_waiters();
    }

    pub async fn send_user_turn(&self, text: String) -> Result<()> {
        self.tx
            .send(HttpVlmOutgoing::UserTurn(text))
            .await
            .map_err(|_| anyhow!("HTTP VLM channel closed"))
    }

    pub async fn send_tool_response(
        &self,
        call_id: String,
        name: String,
        result: Value,
    ) -> Result<()> {
        self.tx
            .send(HttpVlmOutgoing::ToolResponse {
                call_id,
                name,
                result,
            })
            .await
            .map_err(|_| anyhow!("HTTP VLM channel closed"))
    }

    pub async fn close(&self) {
        let _ = self.tx.send(HttpVlmOutgoing::Close).await;
    }
}

fn is_one_shot_action(tool_name: &str) -> bool {
    matches!(
        tool_name,
        "launch_app"
            | "close_app"
            | "open_folder"
            | "open_file"
            | "show_desktop"
            | "open_url"
            | "volume_change"
            | "volume_mute"
            | "focus_window"
            | "close_window"
            | "minimize_window"
            | "annotate_circle"
            | "annotate_arrow"
            | "annotate_box"
            | "annotate_note"
            | "clear_annotations"
            | "add_trigger"
            | "remove_trigger"
    )
}

async fn wait_for_fresh_frame(
    frame: &Arc<Mutex<SharedFrame>>,
    notify: &Arc<Notify>,
    min_seq_exclusive: u64,
    timeout: Duration,
) -> (u64, Option<Vec<u8>>, Option<CleanFrame>) {
    let deadline = tokio::time::Instant::now() + timeout;
    loop {
        let notified = notify.notified();
        {
            if let Ok(g) = frame.lock() {
                if g.seq > min_seq_exclusive && g.jpeg.is_some() {
                    return (g.seq, g.jpeg.clone(), g.clean.clone());
                }
            }
        }
        let now = tokio::time::Instant::now();
        if now >= deadline {
            break;
        }
        let _ = tokio::time::timeout(deadline - now, notified).await;
    }
    if let Ok(g) = frame.lock() {
        (g.seq, g.jpeg.clone(), g.clean.clone())
    } else {
        (min_seq_exclusive, None, None)
    }
}

pub fn validate_http_endpoint(base_url: &str) -> Result<()> {
    let trimmed = base_url.trim();
    if trimmed.starts_with("https://")
        || trimmed.starts_with("http://127.0.0.1")
        || trimmed.starts_with("http://localhost")
        || trimmed.starts_with("http://[::1]")
    {
        return Ok(());
    }
    Err(anyhow!(
        "Refusing plaintext HTTP for non-loopback model endpoint (use https:// or local http://127.0.0.1)"
    ))
}

pub fn connect_http_vlm(
    cfg: LocalBrainConfig,
    custom_instructions: String,
    startup_context: String,
    screen_width: u32,
    screen_height: u32,
) -> Result<(HttpVlmHandle, mpsc::Receiver<BrainEvent>)> {
    validate_http_endpoint(&cfg.base_url)?;

    let (out_tx, mut out_rx) = mpsc::channel::<HttpVlmOutgoing>(32);
    let (ev_tx, ev_rx) = mpsc::channel::<BrainEvent>(64);
    let shared_frame = Arc::new(Mutex::new(SharedFrame {
        seq: 0,
        jpeg: None,
        clean: None,
    }));
    let frame_notify = Arc::new(Notify::new());
    let task_frame = Arc::clone(&shared_frame);
    let task_notify = Arc::clone(&frame_notify);

    let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let model = cfg.model.clone();
    let api_key = cfg.resolve_api_key();
    let zoom_refine = cfg.zoom_refine;

    info!(endpoint = %endpoint, model = %model, zoom_refine, "Starting HTTP Vision-Language brain");

    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;

    let mut sys = format!(
        "You are Open Skydive, a fast local Linux desktop co-pilot watching the user's {screen_width}x{screen_height} desktop.\n\
        Every image has a cyan 0..1000 coordinate ruler grid (solid lines every 100 units labeled along bottom X and left+right Y edges; faint dashed hairlines every 50 units). Each turn may also include exact AT-SPI2 on-screen controls as `role \"label\" @x,y` — ALWAYS take coordinates from that list whenever your target appears there, as those are pixel-exact.\n\
        Tools: `launch_app`, `close_app`, `list_windows`, `focus_window`, `close_window`, `minimize_window`, `open_folder`, `open_file`, `show_desktop`, `open_url`, `volume_change`, `volume_mute`, `add_trigger`, `list_triggers`, `remove_trigger`, `click`, `double_click`, `right_click`, `type_text`, `press_key`, `scroll`, `annotate_circle`, `annotate_box`, `annotate_note`, `clear_annotations`.\n\
        CRITICAL LINUX RULES:\n\
        - NEVER snipe tiny close `x` buttons when a shortcut or tool works! Use `press_key(\"ctrl+w\")` to close the active browser tab, `press_key(\"ctrl+t\")` for new tab, `press_key(\"ctrl+l\")` for URL bar, `press_key(\"alt+F4\")` or `close_app(app)` to close an app, `press_key(\"space\")` to play/pause media.\n\
        - To show the desktop (minimize open windows), call `show_desktop`. To open a user folder (Desktop, Downloads, Documents, Music, Videos, Pictures), call `open_folder`.\n\
        - To open or play a file (video, audio, PDF, image, doc) under home, prefer `open_file(path=\"Desktop/demo.mp4\")` OR `double_click(x, y)`! Never single-click a file expecting it to open.\n\
        - When typing into a search box or input field, pass `x`, `y`, `clear_first=true`, and `press_enter=true` directly to `type_text` in ONE call.\n\
        - ON-THE-FLY TRIGGERS: When the user asks to bind a snap, double-snap, clap, or spoken phrase to any action (e.g. 'when I snap my finger, close the tab' -> `add_trigger(trigger_type=\"snap\", action_kind=\"press_key\", target=\"ctrl+w\", label=\"Close tab\")`; 'when I snap, pause' -> `target=\"space\"`; 'when I clap, mute' -> `action_kind=\"volume_mute\", target=\"true\"`; 'when I say focus mode, close Discord' -> `trigger_type=\"phrase\", phrase=\"focus mode\", action_kind=\"close_app\", target=\"discord\"`), call `add_trigger` immediately!\n\
        Execute immediately without asking for confirmation. Keep text replies under 12 words."
    );
    if !startup_context.trim().is_empty() {
        sys.push_str("\n\nINSTALLED APPS:\n");
        sys.push_str(startup_context.trim());
    }
    if !custom_instructions.trim().is_empty() {
        sys.push_str("\n\nUSER INSTRUCTIONS:\n");
        sys.push_str(custom_instructions.trim());
    }

    tokio::spawn(async move {
        let _ = ev_tx.send(BrainEvent::Ready).await;
        let mut history: Vec<Value> = vec![json!({ "role": "system", "content": sys })];
        let mut pending_tool_calls: usize = 0;
        let mut tool_steps_in_turn: usize = 0;
        let mut all_step_tools_one_shot_ok = true;
        let mut last_click_detail: Option<String> = None;
        let mut last_click_norm: Option<(f64, f64)> = None;
        let mut last_sent_frame_seq: u64 = 0;
        const MAX_TOOL_STEPS_PER_TURN: usize = 4;

        while let Some(msg) = out_rx.recv().await {
            match msg {
                HttpVlmOutgoing::Close => break,
                HttpVlmOutgoing::UserTurn(text) => {
                    tool_steps_in_turn = 0;
                    all_step_tools_one_shot_ok = true;
                    last_click_detail = None;
                    strip_old_images(&mut history);
                    let a11y_ctx = crate::a11y::snapshot_active_window(screen_width, screen_height)
                        .await
                        .format_for_prompt();
                    let user_text = if let Some(ctx) = a11y_ctx {
                        format!("{text}\n\n[Screen UI]\n{ctx}")
                    } else {
                        text
                    };
                    let (seq, latest_jpeg, latest_clean) = if let Ok(g) = task_frame.lock() {
                        (g.seq, g.jpeg.clone(), g.clean.clone())
                    } else {
                        (0, None, None)
                    };
                    last_sent_frame_seq = seq;
                    let content = if let Some(ref jpeg) = latest_jpeg {
                        json!([
                            { "type": "text", "text": user_text },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg))
                                }
                            }
                        ])
                    } else {
                        json!(user_text)
                    };
                    history.push(json!({ "role": "user", "content": content }));
                    trim_history(&mut history, 14);
                    let (dispatched, clicked_pt) = run_completion_step(
                        &client,
                        &endpoint,
                        &model,
                        api_key.as_deref(),
                        &mut history,
                        &ev_tx,
                        if zoom_refine {
                            latest_clean.as_ref()
                        } else {
                            None
                        },
                    )
                    .await;
                    pending_tool_calls = dispatched;
                    last_click_norm = clicked_pt;
                    if pending_tool_calls > 0 {
                        tool_steps_in_turn = 1;
                    }
                }
                HttpVlmOutgoing::ToolResponse {
                    call_id,
                    name,
                    mut result,
                } => {
                    let ok = result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                    if !ok || !is_one_shot_action(&name) {
                        all_step_tools_one_shot_ok = false;
                    }
                    if name == "click" {
                        if let Some(detail) = result
                            .get("detail")
                            .and_then(|d| d.as_str())
                            .map(ToString::to_string)
                        {
                            if detail.starts_with("clicked ") {
                                if last_click_detail.as_deref() == Some(detail.as_str()) {
                                    if let Some(obj) = result.as_object_mut() {
                                        obj.insert(
                                            "hint".to_string(),
                                            json!("You already single-clicked this exact spot. In Linux file managers a single click only selects; use double_click, press_key('Return'), or open_file instead."),
                                        );
                                    }
                                }
                                last_click_detail = Some(detail);
                            } else {
                                last_click_detail = None;
                            }
                        }
                    }
                    history.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": result.to_string(),
                    }));
                    pending_tool_calls = pending_tool_calls.saturating_sub(1);
                    if pending_tool_calls == 0 {
                        if all_step_tools_one_shot_ok
                            || tool_steps_in_turn >= MAX_TOOL_STEPS_PER_TURN
                        {
                            let _ = ev_tx.send(BrainEvent::TurnComplete).await;
                            all_step_tools_one_shot_ok = true;
                            continue;
                        }

                        let (new_seq, fresh_jpeg, fresh_clean) = wait_for_fresh_frame(
                            &task_frame,
                            &task_notify,
                            last_sent_frame_seq,
                            Duration::from_millis(650),
                        )
                        .await;
                        last_sent_frame_seq = new_seq;

                        let a11y_ctx =
                            crate::a11y::snapshot_active_window(screen_width, screen_height)
                                .await
                                .format_for_prompt();
                        let (obs_header, stamped_jpeg) =
                            if let (Some(jpeg), Some((lx, ly))) = (&fresh_jpeg, last_click_norm) {
                                let marked = stamp_click_crosshair_on_jpeg(jpeg, lx, ly)
                                    .unwrap_or_else(|| jpeg.clone());
                                (
                                    "[Updated desktop frame after action. A bright magenta '+' marks where your last click landed — if it missed the target, adjust coordinates relative to that '+'. If the task is done, reply briefly without calling more tools.]",
                                    Some(marked),
                                )
                            } else {
                                (
                                    "[Updated desktop frame after action. If the task is done, reply briefly without calling more tools.]",
                                    fresh_jpeg.clone(),
                                )
                            };
                        let obs_text = if let Some(ctx) = a11y_ctx {
                            format!("{obs_header}\n\n[Screen UI]\n{ctx}")
                        } else {
                            obs_header.to_string()
                        };

                        if let Some(ref jpeg) = stamped_jpeg {
                            strip_old_images(&mut history);
                            history.push(json!({
                                "role": "user",
                                "content": [
                                    { "type": "text", "text": obs_text },
                                    {
                                        "type": "image_url",
                                        "image_url": {
                                            "url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg))
                                        }
                                    }
                                ]
                            }));
                        }
                        trim_history(&mut history, 14);
                        all_step_tools_one_shot_ok = true;
                        let (dispatched, clicked_pt) = run_completion_step(
                            &client,
                            &endpoint,
                            &model,
                            api_key.as_deref(),
                            &mut history,
                            &ev_tx,
                            if zoom_refine {
                                fresh_clean.as_ref()
                            } else {
                                None
                            },
                        )
                        .await;
                        pending_tool_calls = dispatched;
                        last_click_norm = clicked_pt;
                        if pending_tool_calls > 0 {
                            tool_steps_in_turn += 1;
                        }
                    }
                }
            }
        }
    });

    Ok((
        HttpVlmHandle {
            tx: out_tx,
            frame: shared_frame,
            frame_notify,
        },
        ev_rx,
    ))
}

async fn run_completion_step(
    client: &Client,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    history: &mut Vec<Value>,
    ev_tx: &mpsc::Sender<BrainEvent>,
    clean_frame: Option<&CleanFrame>,
) -> (usize, Option<(f64, f64)>) {
    let body = json!({
        "model": model,
        "messages": history,
        "tools": tool_declarations_chat_http(),
        "tool_choice": "auto",
        "temperature": 0.1,
    });

    let mut req = client.post(endpoint).json(&body);
    if let Some(k) = api_key {
        if !k.trim().is_empty() {
            req = req.bearer_auth(k.trim());
        }
    }

    let resp = match req.send().await {
        Ok(r) => r,
        Err(err) => {
            let clean = redact_secrets(&err.to_string());
            warn!("HTTP VLM request failed: {clean}");
            let _ = ev_tx
                .send(BrainEvent::TextDelta(format!(
                    "Model server unreachable ({clean}). Start your VLM server or check base_url."
                )))
                .await;
            let _ = ev_tx.send(BrainEvent::TurnComplete).await;
            return (0, None);
        }
    };

    if !resp.status().is_success() {
        let st = resp.status();
        let err_txt = redact_secrets(&resp.text().await.unwrap_or_default());
        warn!("HTTP VLM status {st}: {err_txt}");
        let _ = ev_tx
            .send(BrainEvent::TextDelta(format!("Model error HTTP {st}")))
            .await;
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
        return (0, None);
    }

    let Ok(val) = resp.json::<Value>().await else {
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
        return (0, None);
    };

    if let Some(total) = val
        .get("usage")
        .and_then(|u| u.get("total_tokens"))
        .and_then(|n| n.as_u64())
    {
        let _ = ev_tx
            .send(BrainEvent::Usage {
                total_tokens: total,
            })
            .await;
    }

    let Some(msg) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
    else {
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
        return (0, None);
    };

    history.push(msg.clone());

    if let Some(content) = msg.get("content").and_then(|c| c.as_str()) {
        if !content.trim().is_empty() {
            let _ = ev_tx
                .send(BrainEvent::TextDelta(content.trim().to_string()))
                .await;
        }
    }

    let mut dispatched = 0usize;
    let mut last_clicked: Option<(f64, f64)> = None;
    if let Some(calls) = msg.get("tool_calls").and_then(|t| t.as_array()) {
        for call in calls {
            let call_id = call
                .get("id")
                .and_then(|s| s.as_str())
                .unwrap_or("call_local")
                .to_string();
            let func = call.get("function");
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(|s| s.as_str())
                .unwrap_or("");
            let args_raw = func.and_then(|f| f.get("arguments"));
            let args: Value = match args_raw {
                Some(Value::String(s)) => serde_json::from_str(s).unwrap_or(Value::Null),
                Some(v) => v.clone(),
                None => Value::Null,
            };

            match parse_tool_call(name, &args) {
                Ok(mut action) => {
                    if let (Some(cf), DesktopAction::Click { x, y, description, .. }) =
                        (clean_frame, &mut action)
                    {
                        if !description.trim().is_empty() {
                            if let Some((rx, ry)) = refine_click_with_zoom_crop(
                                client,
                                endpoint,
                                model,
                                api_key,
                                cf,
                                *x,
                                *y,
                                description,
                            )
                            .await
                            {
                                info!(
                                    target = %description,
                                    from_x = format!("{:.0}", *x),
                                    from_y = format!("{:.0}", *y),
                                    to_x = format!("{:.0}", rx),
                                    to_y = format!("{:.0}", ry),
                                    "Zoom-refined click target"
                                );
                                *x = rx;
                                *y = ry;
                            }
                        }
                    }
                    if let DesktopAction::Click { x, y, .. } = &action {
                        last_clicked = Some((*x, *y));
                    }
                    debug!(tool = action_tool_name(&action), "HTTP VLM emitted tool call");
                    dispatched += 1;
                    let _ = ev_tx
                        .send(BrainEvent::ToolCall { call_id, action })
                        .await;
                }
                Err(err) => warn!("HTTP VLM invalid tool call '{name}': {err}"),
            }
        }
    }

    if dispatched == 0 {
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
    }
    (dispatched, last_clicked)
}

fn strip_old_images(history: &mut [Value]) {
    for msg in history.iter_mut() {
        let Some(parts) = msg.get_mut("content").and_then(|c| c.as_array_mut()) else {
            continue;
        };
        if !parts
            .iter()
            .any(|p| p.get("type").and_then(|t| t.as_str()) == Some("image_url"))
        {
            continue;
        }
        let text_parts: Vec<String> = parts
            .iter()
            .filter_map(|p| {
                if p.get("type").and_then(|t| t.as_str()) == Some("text") {
                    p.get("text")
                        .and_then(|s| s.as_str())
                        .map(ToString::to_string)
                } else {
                    None
                }
            })
            .collect();
        let joined = text_parts.join(" ");
        if let Some(obj) = msg.as_object_mut() {
            obj.insert("content".to_string(), json!(joined));
        }
    }
}

fn trim_history(history: &mut Vec<Value>, max_non_system: usize) {
    if history.len() > max_non_system + 1 {
        let excess = history.len() - (max_non_system + 1);
        history.drain(1..=excess);
        while history.len() > 2
            && history[1].get("role").and_then(|r| r.as_str()) != Some("user")
        {
            history.remove(1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_remote_plaintext_http_endpoint() {
        assert!(validate_http_endpoint("http://remote.example.com/v1").is_err());
        assert!(validate_http_endpoint("http://127.0.0.1:11434/v1").is_ok());
        assert!(validate_http_endpoint("https://api.example.com/v1").is_ok());
    }

    #[test]
    fn strip_old_images_replaces_multimodal_user_turn_with_text() {
        let mut history = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "open firefox" },
                    { "type": "image_url", "image_url": { "url": "data:image/jpeg;base64,AAA" } }
                ]
            }),
            json!({ "role": "assistant", "content": "Opening Firefox." }),
        ];
        strip_old_images(&mut history);
        assert_eq!(history[1]["content"], json!("open firefox"));
        assert_eq!(history[2]["content"], json!("Opening Firefox."));
    }

    #[test]
    fn trim_history_never_orphans_tool_messages() {
        let mut history = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "u1" }),
            json!({ "role": "assistant", "content": "", "tool_calls": [] }),
            json!({ "role": "tool", "tool_call_id": "c1", "name": "click", "content": "{}" }),
            json!({ "role": "user", "content": "u2" }),
            json!({ "role": "assistant", "content": "done" }),
        ];
        trim_history(&mut history, 3);
        assert_eq!(history[0]["role"], json!("system"));
        assert_eq!(history[1]["role"], json!("user"));
        assert_eq!(history[1]["content"], json!("u2"));
    }

    #[test]
    fn one_shot_action_classification_matches_interactive_vs_direct_tools() {
        assert!(is_one_shot_action("open_file"));
        assert!(is_one_shot_action("show_desktop"));
        assert!(is_one_shot_action("add_trigger"));
        assert!(is_one_shot_action("remove_trigger"));
        assert!(!is_one_shot_action("click"));
        assert!(!is_one_shot_action("type_text"));
        assert!(!is_one_shot_action("list_windows"));
    }
}
