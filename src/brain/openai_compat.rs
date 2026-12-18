use crate::brain::{BrainEvent, DesktopAction};
use crate::brain::gemini_live::action_tool_name;
use crate::config::LocalBrainConfig;
use crate::safety::redact_secrets;
use anyhow::{Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, ImageFormat, RgbImage};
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
        let mut last_click_norm: Option<(f64, f64)> = None;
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
                    let (dispatched, clicked_pt) = run_completion_step(
                        &client,
                        &endpoint,
                        &model,
                        api_key.as_deref(),
                        &mut history,
                        &ev_tx,
                        if zoom_refine { latest_clean.as_ref() } else { None },
                    )
                    .await;
                    pending_tool_calls = dispatched;
                    last_click_norm = clicked_pt;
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
                            if zoom_refine { fresh_clean.as_ref() } else { None },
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
) -> (usize, Option<(f64, f64)>) {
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
            return (0, None);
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

            match crate::brain::gemini_live::parse_tool_call_pub(name, &args) {
                Ok(mut action) => {
                    // 2-pass Zoom-In Crop & Refine: for visual clicks with a target label, crop a 2x-zoomed
                    // window around the rough (x, y) from the clean RGB frame and refine to ~1-2px accuracy
                    // (with automatic wider-crop retry if the target wasn't inside the tight crop).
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
    (dispatched, last_clicked)
}

/// Crop a local window of `(frac_w, frac_h)` around normalized `(norm_x, norm_y)` from the
/// un-ruled RGB frame, scale by `zoom_scale`, and return `(crop_jpeg, x0_px, y0_px, crop_w, crop_h)`.
fn build_zoom_crop_jpeg_scaled(
    rgb: &[u8],
    frame_w: u32,
    frame_h: u32,
    norm_x: f64,
    norm_y: f64,
    frac_w: f64,
    frac_h: f64,
    zoom_scale: f64,
) -> Option<(Vec<u8>, u32, u32, u32, u32)> {
    if frame_w < 160 || frame_h < 120 || rgb.len() < (frame_w as usize) * (frame_h as usize) * 3 {
        return None;
    }
    let crop_w = ((frame_w as f64) * frac_w).round().clamp(160.0, frame_w as f64) as u32;
    let crop_h = ((frame_h as f64) * frac_h).round().clamp(120.0, frame_h as f64) as u32;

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
    let out_w = ((crop_w as f64) * zoom_scale).round().clamp(160.0, 768.0) as u32;
    let out_h = ((crop_h as f64) * zoom_scale).round().clamp(120.0, 576.0) as u32;
    let zoomed = image::imageops::resize(&sub_img, out_w, out_h, FilterType::Triangle);

    let mut jpeg_bytes = Vec::with_capacity(32 * 1024);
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

#[derive(Debug, PartialEq)]
enum RefineParse {
    Found(f64, f64),
    NotFound,
    Invalid,
}

fn parse_refine_response(text: &str) -> RefineParse {
    let Some(start) = text.find('{') else {
        return RefineParse::Invalid;
    };
    let Some(end_rel) = text[start..].find('}') else {
        return RefineParse::Invalid;
    };
    let slice = &text[start..=(start + end_rel)];
    let Ok(val) = serde_json::from_str::<Value>(slice) else {
        return RefineParse::Invalid;
    };
    if val.get("found").and_then(|v| v.as_bool()) == Some(false) {
        return RefineParse::NotFound;
    }
    let Some(x) = val.get("x").and_then(|v| v.as_f64()) else {
        return RefineParse::Invalid;
    };
    let Some(y) = val.get("y").and_then(|v| v.as_f64()) else {
        return RefineParse::Invalid;
    };
    if (0.0..=1000.0).contains(&x) && (0.0..=1000.0).contains(&y) {
        RefineParse::Found(x, y)
    } else {
        RefineParse::Invalid
    }
}

async fn query_crop_refine(
    client: &Client,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    crop_jpeg: &[u8],
    description: &str,
    allow_not_found: bool,
) -> RefineParse {
    let prompt = if allow_not_found {
        format!(
            "This is a zoomed-in crop. If '{description}' is visible here, return ONLY JSON {{\"x\":int,\"y\":int}} (0..1000 within this image) for its exact center. If it is NOT visible in this crop, return ONLY {{\"found\":false}}."
        )
    } else {
        format!(
            "This is a wider zoomed crop. Return ONLY JSON {{\"x\":int,\"y\":int}} (0..1000 within this image) for the exact center of: {description}."
        )
    };
    let body = json!({
        "model": model,
        "temperature": 0.0,
        "max_tokens": 32,
        "messages": [
            {
                "role": "user",
                "content": [
                    { "type": "text", "text": prompt },
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": format!("data:image/jpeg;base64,{}", B64.encode(crop_jpeg))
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

    let Ok(resp) = req.send().await else {
        return RefineParse::Invalid;
    };
    if !resp.status().is_success() {
        return RefineParse::Invalid;
    }
    let Ok(val) = resp.json::<Value>().await else {
        return RefineParse::Invalid;
    };
    let Some(content) = val
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
    else {
        return RefineParse::Invalid;
    };
    parse_refine_response(content)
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
    // Stage 2a: tight ~16%x20% crop zoomed 2x (~1-2px accuracy, 0ms penalty when target is inside)
    let (crop_jpeg, x0, y0, crop_w, crop_h) = build_zoom_crop_jpeg_scaled(
        &frame.rgb,
        frame.width,
        frame.height,
        rough_x,
        rough_y,
        0.16,
        0.20,
        2.0,
    )?;

    match query_crop_refine(client, endpoint, model, api_key, &crop_jpeg, description, true).await {
        RefineParse::Found(cnx, cny) => Some(map_crop_norm_to_screen_norm(
            cnx,
            cny,
            x0,
            y0,
            crop_w,
            crop_h,
            frame.width,
            frame.height,
        )),
        RefineParse::NotFound => {
            // Stage 2b: target fell outside tight crop — expand to wider 42%x48% crop (~1.25x)
            info!(
                target = %description,
                "Target not in tight zoom crop; expanding to wider 42%x48% crop"
            );
            let (wide_jpeg, wx0, wy0, wcw, wch) = build_zoom_crop_jpeg_scaled(
                &frame.rgb,
                frame.width,
                frame.height,
                rough_x,
                rough_y,
                0.42,
                0.48,
                1.25,
            )?;
            match query_crop_refine(client, endpoint, model, api_key, &wide_jpeg, description, false).await {
                RefineParse::Found(wnx, wny) => Some(map_crop_norm_to_screen_norm(
                    wnx,
                    wny,
                    wx0,
                    wy0,
                    wcw,
                    wch,
                    frame.width,
                    frame.height,
                )),
                _ => None,
            }
        }
        RefineParse::Invalid => None,
    }
}

/// Stamp a high-contrast magenta '+' crosshair at `(norm_x, norm_y)` onto the outgoing follow-up
/// JPEG (never displayed on the user's real screen) so the VLM can visually see where its last
/// click landed and self-correct if it missed.
fn stamp_click_crosshair_on_jpeg(jpeg: &[u8], norm_x: f64, norm_y: f64) -> Option<Vec<u8>> {
    let mut rgb = image::load_from_memory_with_format(jpeg, ImageFormat::Jpeg)
        .ok()?
        .to_rgb8();
    let (w, h) = (rgb.width() as i32, rgb.height() as i32);
    let cx = ((norm_x.clamp(0.0, 1000.0) / 1000.0) * (w as f64)).round() as i32;
    let cy = ((norm_y.clamp(0.0, 1000.0) / 1000.0) * (h as f64)).round() as i32;

    let set_px = |img: &mut RgbImage, px: i32, py: i32, col: [u8; 3]| {
        if px >= 0 && py >= 0 && px < w && py < h {
            img.put_pixel(px as u32, py as u32, image::Rgb(col));
        }
    };

    // Dark outline first for contrast on bright white web pages
    for d in -11..=11 {
        for t in -2..=2 {
            set_px(&mut rgb, cx + d, cy + t, [15, 15, 25]);
            set_px(&mut rgb, cx + t, cy + d, [15, 15, 25]);
        }
    }
    // Bright magenta '+' core
    for d in -10..=10 {
        for t in -1..=1 {
            set_px(&mut rgb, cx + d, cy + t, [255, 43, 214]);
            set_px(&mut rgb, cx + t, cy + d, [255, 43, 214]);
        }
    }

    let mut out = Vec::with_capacity(jpeg.len() + 2048);
    let mut enc = JpegEncoder::new_with_quality(&mut out, 85);
    enc.encode(rgb.as_raw(), rgb.width(), rgb.height(), ExtendedColorType::Rgb8)
        .ok()?;
    Some(out)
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
        let (jpeg, x0, y0, cw, ch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 500.0, 500.0, 0.16, 0.20, 2.0).unwrap();
        assert!(!jpeg.is_empty());
        let (sx, sy) = map_crop_norm_to_screen_norm(500.0, 500.0, x0, y0, cw, ch, 1280, 720);
        assert!((sx - 500.0).abs() < 2.0, "sx={sx}");
        assert!((sy - 500.0).abs() < 2.0, "sy={sy}");

        // Wider 42%x48% fallback crop also maps cleanly back to screen coordinates
        let (wide_jpeg, wx0, wy0, wcw, wch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 200.0, 800.0, 0.42, 0.48, 1.25).unwrap();
        assert!(!wide_jpeg.is_empty());
        assert!(wcw > cw && wch > ch);
        let (wsx, wsy) = map_crop_norm_to_screen_norm(500.0, 500.0, wx0, wy0, wcw, wch, 1280, 720);
        assert!((wsx - 200.0).abs() < 60.0);
        assert!((wsy - 800.0).abs() < 60.0);
    }

    #[test]
    fn parses_refined_xy_and_not_found_responses() {
        assert_eq!(
            parse_refine_response(r#"{"x": 656, "y": 324}"#),
            RefineParse::Found(656.0, 324.0)
        );
        assert_eq!(
            parse_refine_response("```json\n{\"x\": 12, \"y\": 998}\n```"),
            RefineParse::Found(12.0, 998.0)
        );
        assert_eq!(
            parse_refine_response(r#"{"found": false}"#),
            RefineParse::NotFound
        );
        assert_eq!(
            parse_refine_response(r#"{"x": 1500, "y": 10}"#),
            RefineParse::Invalid
        );
    }

    #[test]
    fn stamps_magenta_crosshair_on_followup_jpeg() {
        let img = RgbImage::from_pixel(200, 100, image::Rgb([30, 30, 30]));
        let mut raw_jpeg = Vec::new();
        JpegEncoder::new_with_quality(&mut raw_jpeg, 90)
            .encode(img.as_raw(), 200, 100, ExtendedColorType::Rgb8)
            .unwrap();
        let stamped = stamp_click_crosshair_on_jpeg(&raw_jpeg, 500.0, 500.0).unwrap();
        let decoded = image::load_from_memory_with_format(&stamped, ImageFormat::Jpeg)
            .unwrap()
            .to_rgb8();
        let p = decoded.get_pixel(100, 50);
        // Bright magenta has high R & B and low G
        assert!(p[0] > 180 && p[2] > 150 && p[1] < 100, "pixel={p:?}");
    }
}
