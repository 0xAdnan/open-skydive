use crate::brain::{BrainEvent, DesktopAction};
use crate::brain::gemini_live::action_tool_name;
use crate::config::LocalBrainConfig;
use crate::safety::redact_secrets;
use anyhow::{Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, RgbImage};
use reqwest::Client;
use serde_json::{Value, json};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio::sync::{Notify, mpsc};
use tracing::{debug, info, warn};

/// Fully local / OpenAI-compatible vision+tool-calling brain adapter.
/// Works 100% offline on GPU laptops with Ollama (`http://127.0.0.1:11434/v1`, e.g. `qwen3-vl:8b`),
/// vLLM, llama.cpp server, LM Studio — or remotely over HTTPS with OpenRouter / OpenAI.
enum LocalOutgoing {
    UserTurn(String),
    ToolResponse {
        call_id: String,
        name: String,
        result: Value,
    },
    Close,
}

#[derive(Clone)]
struct CleanFrame {
    rgb: Arc<Vec<u8>>,
    width: u32,
    height: u32,
}

struct SharedFrame {
    seq: u64,
    jpeg: Option<Vec<u8>>,
    clean: Option<CleanFrame>,
}

#[derive(Clone)]
pub struct LocalBrainHandle {
    tx: mpsc::Sender<LocalOutgoing>,
    frame: Arc<Mutex<SharedFrame>>,
    frame_notify: Arc<Notify>,
}

impl LocalBrainHandle {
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
            .send(LocalOutgoing::UserTurn(text))
            .await
            .map_err(|_| anyhow!("Local brain channel closed"))
    }

    pub async fn send_tool_response(
        &self,
        call_id: String,
        name: String,
        result: Value,
    ) -> Result<()> {
        self.tx
            .send(LocalOutgoing::ToolResponse {
                call_id,
                name,
                result,
            })
            .await
            .map_err(|_| anyhow!("Local brain channel closed"))
    }

    pub async fn close(&self) {
        let _ = self.tx.send(LocalOutgoing::Close).await;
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

pub fn connect_local_brain(
    cfg: LocalBrainConfig,
    custom_instructions: String,
    startup_context: String,
    screen_width: u32,
    screen_height: u32,
) -> Result<(LocalBrainHandle, mpsc::Receiver<BrainEvent>)> {
    validate_http_endpoint(&cfg.base_url)?;

    let (out_tx, mut out_rx) = mpsc::channel::<LocalOutgoing>(32);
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

    info!(endpoint = %endpoint, model = %model, "Starting OpenAI-compatible / Local GPU VLM brain");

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
        let mut last_sent_frame_seq: u64 = 0;
        const MAX_TOOL_STEPS_PER_TURN: usize = 4;

        while let Some(msg) = out_rx.recv().await {
            match msg {
                LocalOutgoing::Close => break,
                LocalOutgoing::UserTurn(text) => {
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
                    pending_tool_calls = run_completion_step(
                        &client,
                        &endpoint,
                        &model,
                        api_key.as_deref(),
                        &mut history,
                        &ev_tx,
                        if zoom_refine { latest_clean.as_ref() } else { None },
                    )
                    .await;
                    if pending_tool_calls > 0 {
                        tool_steps_in_turn = 1;
                    }
                }
                LocalOutgoing::ToolResponse {
                    call_id,
                    name,
                    mut result,
                } => {
                    let ok = result.get("ok").and_then(|v| v.as_bool()).unwrap_or(false);
                    if !ok || !is_one_shot_action(&name) {
                        all_step_tools_one_shot_ok = false;
                    }
                    // If the VLM single-clicked the exact same target again, nudge it to double-click / Return / open_file
                    if name == "click" {
                        if let Some(detail) = result.get("detail").and_then(|d| d.as_str()).map(ToString::to_string) {
                            if detail.starts_with("clicked ") {
                                if last_click_detail.as_deref() == Some(detail.as_str()) {
                                    if let Some(obj) = result.as_object_mut() {
                                        obj.insert(
                                            "hint".to_string(),
                                            json!("You already single-clicked this exact spot. In Linux file managers a single click only selects; use click(..., double=true), press_key('Return'), or open_file instead."),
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
                        // Skip redundant follow-up round-trip when a one-shot desktop action succeeded,
                        // or when we've hit the max tool steps for a single voice turn.
                        if all_step_tools_one_shot_ok || tool_steps_in_turn >= MAX_TOOL_STEPS_PER_TURN {
                            let _ = ev_tx.send(BrainEvent::TurnComplete).await;
                            all_step_tools_one_shot_ok = true;
                            continue;
                        }

                        // Wait briefly for a genuinely NEW desktop frame after interactive UI actions
                        // (click/type/scroll) so the VLM sees the post-action state instead of looping on stale pixels.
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
                        let obs_text = if let Some(ctx) = a11y_ctx {
                            format!(
                                "[Updated desktop frame after action. If the task is done, reply briefly without calling more tools.]\n\n[Screen UI]\n{ctx}"
                            )
                        } else {
                            "[Updated desktop frame after action. If the task is done, reply briefly without calling more tools.]".to_string()
                        };

                        if let Some(ref jpeg) = fresh_jpeg {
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
                        pending_tool_calls = run_completion_step(
                            &client,
                            &endpoint,
                            &model,
                            api_key.as_deref(),
                            &mut history,
                            &ev_tx,
                            if zoom_refine { fresh_clean.as_ref() } else { None },
                        )
                        .await;
                        if pending_tool_calls > 0 {
                            tool_steps_in_turn += 1;
                        }
                    }
                }
            }
        }
    });

    Ok((
        LocalBrainHandle {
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
) -> usize {
    let body = json!({
        "model": model,
        "messages": history,
        "tools": openai_tools(),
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
            warn!("Local VLM request failed: {clean}");
            let _ = ev_tx
                .send(BrainEvent::TextDelta(format!(
                    "Local model unreachable ({clean}). Start Ollama/vLLM or switch to Gemini."
                )))
                .await;
            let _ = ev_tx.send(BrainEvent::TurnComplete).await;
            return 0;
        }
    };

    if !resp.status().is_success() {
        let st = resp.status();
        let err_txt = redact_secrets(&resp.text().await.unwrap_or_default());
        warn!("Local VLM HTTP {st}: {err_txt}");
        let _ = ev_tx
            .send(BrainEvent::TextDelta(format!("Model error HTTP {st}")))
            .await;
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
        return 0;
    }

    let Ok(val) = resp.json::<Value>().await else {
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
        return 0;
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
        return 0;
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

            match crate::brain::gemini_live::parse_tool_call_pub(name, &args) {
                Ok(mut action) => {
                    // 2-pass Zoom-In Crop & Refine: for visual clicks with a target label, crop a 2x-zoomed
                    // window around the rough (x, y) from the clean RGB frame and refine to ~1-2px accuracy.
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
                    debug!(tool = action_tool_name(&action), "Local VLM emitted tool call");
                    dispatched += 1;
                    let _ = ev_tx
                        .send(BrainEvent::ToolCall { call_id, action })
                        .await;
                }
                Err(err) => warn!("Local VLM invalid tool call '{name}': {err}"),
            }
        }
    }

    if dispatched == 0 {
        let _ = ev_tx.send(BrainEvent::TurnComplete).await;
    }
    dispatched
}

/// Crop a local window around normalized `(norm_x, norm_y)` from the un-ruled RGB frame,
/// upscale 2x for sharp small-icon visibility, and return `(crop_jpeg, x0_px, y0_px, crop_w, crop_h)`.
fn build_zoom_crop_jpeg(
    rgb: &[u8],
    frame_w: u32,
    frame_h: u32,
    norm_x: f64,
    norm_y: f64,
) -> Option<(Vec<u8>, u32, u32, u32, u32)> {
    if frame_w < 160 || frame_h < 120 || rgb.len() < (frame_w as usize) * (frame_h as usize) * 3 {
        return None;
    }
    // ~16% width x ~20% height window (e.g. ~204x144 on 1280x720, equivalent to ~300x216 on 1080p)
    let crop_w = ((frame_w as f64) * 0.16).round().clamp(160.0, 280.0) as u32;
    let crop_h = ((frame_h as f64) * 0.20).round().clamp(120.0, 210.0) as u32;
    let crop_w = crop_w.min(frame_w);
    let crop_h = crop_h.min(frame_h);

    let cx = ((norm_x.clamp(0.0, 1000.0) / 1000.0) * (frame_w as f64)).round() as i32;
    let cy = ((norm_y.clamp(0.0, 1000.0) / 1000.0) * (frame_h as f64)).round() as i32;
    let x0 = (cx - (crop_w as i32) / 2).clamp(0, (frame_w - crop_w) as i32) as u32;
    let y0 = (cy - (crop_h as i32) / 2).clamp(0, (frame_h - crop_h) as i32) as u32;

    let mut sub = vec![0u8; (crop_w as usize) * (crop_h as usize) * 3];
    let src_stride = (frame_w as usize) * 3;
    let dst_stride = (crop_w as usize) * 3;
    for row in 0..(crop_h as usize) {
        let src_off = ((y0 as usize) + row) * src_stride + (x0 as usize) * 3;
        let dst_off = row * dst_stride;
        sub[dst_off..dst_off + dst_stride]
            .copy_from_slice(&rgb[src_off..src_off + dst_stride]);
    }

    let sub_img = RgbImage::from_raw(crop_w, crop_h, sub)?;
    let zoomed = image::imageops::resize(&sub_img, crop_w * 2, crop_h * 2, FilterType::Triangle);

    let mut jpeg_bytes = Vec::with_capacity(24 * 1024);
    let mut enc = JpegEncoder::new_with_quality(&mut jpeg_bytes, 92);
    enc.encode(
        zoomed.as_raw(),
        zoomed.width(),
        zoomed.height(),
        ExtendedColorType::Rgb8,
    )
    .ok()?;
    Some((jpeg_bytes, x0, y0, crop_w, crop_h))
}

fn map_crop_norm_to_screen_norm(
    crop_nx: f64,
    crop_ny: f64,
    x0: u32,
    y0: u32,
    crop_w: u32,
    crop_h: u32,
    frame_w: u32,
    frame_h: u32,
) -> (f64, f64) {
    let px = (x0 as f64) + (crop_nx.clamp(0.0, 1000.0) / 1000.0) * (crop_w as f64);
    let py = (y0 as f64) + (crop_ny.clamp(0.0, 1000.0) / 1000.0) * (crop_h as f64);
    let sx = ((px / (frame_w as f64)) * 1000.0).clamp(0.0, 1000.0);
    let sy = ((py / (frame_h as f64)) * 1000.0).clamp(0.0, 1000.0);
    (sx, sy)
}

fn parse_refined_xy(text: &str) -> Option<(f64, f64)> {
    let start = text.find('{')?;
    let end = text[start..].find('}')? + start;
    let slice = &text[start..=end];
    let val: Value = serde_json::from_str(slice).ok()?;
    let x = val.get("x").and_then(|v| v.as_f64())?;
    let y = val.get("y").and_then(|v| v.as_f64())?;
    if (0.0..=1000.0).contains(&x) && (0.0..=1000.0).contains(&y) {
        Some((x, y))
    } else {
        None
    }
}

async fn refine_click_with_zoom_crop(
    client: &Client,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    frame: &CleanFrame,
    rough_x: f64,
    rough_y: f64,
    description: &str,
) -> Option<(f64, f64)> {
    let (crop_jpeg, x0, y0, crop_w, crop_h) =
        build_zoom_crop_jpeg(&frame.rgb, frame.width, frame.height, rough_x, rough_y)?;

    let body = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": format!(
                            "This is a zoomed-in crop. Return ONLY JSON {{\"x\":int,\"y\":int}} (0..1000 within this image) for the exact center of: {description}."
                        )
                    },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/jpeg;base64,{}", B64.encode(&crop_jpeg))
                        }
                    }
                ]
            }
        ]
    });

    let mut req = client
        .post(endpoint)
        .timeout(Duration::from_secs(6))
        .json(&body);
    if let Some(k) = api_key {
        if !k.trim().is_empty() {
            req = req.bearer_auth(k.trim());
        }
    }

    let resp = req.send().await.ok()?;
    if !resp.status().is_success() {
        return None;
    }
    let val: Value = resp.json().await.ok()?;
    let content = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())?;
    let (cnx, cny) = parse_refined_xy(content)?;
    Some(map_crop_norm_to_screen_norm(
        cnx,
        cny,
        x0,
        y0,
        crop_w,
        crop_h,
        frame.width,
        frame.height,
    ))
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
                    p.get("text").and_then(|s| s.as_str()).map(ToString::to_string)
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
        // Never leave an orphaned tool response or tool-call message at the start of history
        while history.len() > 2
            && history[1].get("role").and_then(|r| r.as_str()) != Some("user")
        {
            history.remove(1);
        }
    }
}

fn openai_tools() -> Value {
    let decls = crate::brain::gemini_live::tool_declarations_pub();
    let arr = decls.as_array().cloned().unwrap_or_default();
    let mapped: Vec<Value> = arr
        .into_iter()
        .map(|mut d| {
            // Convert Gemini uppercase schema types (OBJECT/STRING/NUMBER/INTEGER/BOOLEAN) to JSON Schema lowercase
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_remote_plaintext_http_endpoint() {
        assert!(validate_http_endpoint("http://remote.example.com/v1").is_err());
        assert!(validate_http_endpoint("http://127.0.0.1:11434/v1").is_ok());
        assert!(validate_http_endpoint("https://openrouter.ai/api/v1").is_ok());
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
    fn zoom_crop_maps_center_back_to_screen_coordinates() {
        let rgb = vec![128u8; 1280 * 720 * 3];
        let (jpeg, x0, y0, cw, ch) = build_zoom_crop_jpeg(&rgb, 1280, 720, 500.0, 500.0).unwrap();
        assert!(!jpeg.is_empty());
        let (sx, sy) = map_crop_norm_to_screen_norm(500.0, 500.0, x0, y0, cw, ch, 1280, 720);
        assert!((sx - 500.0).abs() < 2.0, "sx={sx}");
        assert!((sy - 500.0).abs() < 2.0, "sy={sy}");
    }

    #[test]
    fn parses_refined_xy_from_plain_or_fenced_json() {
        assert_eq!(parse_refined_xy(r#"{"x": 656, "y": 324}"#), Some((656.0, 324.0)));
        assert_eq!(
            parse_refined_xy("```json\n{\"x\": 12, \"y\": 998}\n```"),
            Some((12.0, 998.0))
        );
        assert_eq!(parse_refined_xy(r#"{"x": 1500, "y": 10}"#), None);
    }
}
