use crate::apps::AppCatalog;
use crate::brain::http_vlm::{self, HttpVlmHandle};
use crate::brain::realtime_ws::{self, RealtimeWsHandle};
use crate::brain::tools::action_tool_name;
use crate::brain::{BrainEvent, DesktopAction, NormPoint};
use crate::capture::{CaptureControl, spawn_pipewire_capture};
use crate::config::{BrainProvider, Config};
use crate::fastpath::FastPathRouter;
use crate::voice::{VoiceControl, VoiceEvent, spawn_voice_pipeline, which_exists};
use crate::overlay::{Annotation, HudMood, OverlayCmd, OverlayHandle, OverlayUiEvent, spawn_overlay};
use crate::portal::DesktopPortal;
use crate::safety::{BudgetEvent, SafetyGuard, SafetyVerdict, redact_secrets, sanitize_typed_text};
use crate::triggers::{
    AcousticDetector, TriggerKind, TriggerRule, TriggerStore, build_trigger_action,
};
use anyhow::{Result, anyhow};
use serde_json::json;
use std::collections::HashMap;
use std::process::Stdio;
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

#[derive(Clone)]
enum BrainHandle {
    Realtime(RealtimeWsHandle),
    HttpVlm(HttpVlmHandle),
}

impl BrainHandle {
    async fn send_video_frame(&self, frame: crate::capture::CapturedFrame) -> Result<()> {
        match self {
            Self::Realtime(g) => g.send_video_frame(frame.jpeg_bytes).await,
            Self::HttpVlm(l) => {
                l.update_frame(frame.jpeg_bytes, frame.clean_rgb, frame.width, frame.height)
                    .await;
                Ok(())
            }
        }
    }

    async fn send_audio_pcm16k(&self, pcm: Vec<u8>) -> Result<()> {
        match self {
            Self::Realtime(g) => g.send_audio_pcm16k(pcm).await,
            Self::HttpVlm(_) => Ok(()),
        }
    }

    fn supports_realtime_text(&self) -> bool {
        matches!(self, Self::Realtime(_))
    }

    async fn send_realtime_text(&self, text: String) -> Result<()> {
        match self {
            Self::Realtime(g) => g.send_realtime_text(text).await,
            Self::HttpVlm(_) => Ok(()),
        }
    }

    async fn send_user_turn(&self, text: String) -> Result<()> {
        match self {
            Self::Realtime(g) => g.send_user_turn(text).await,
            Self::HttpVlm(l) => l.send_user_turn(text).await,
        }
    }

    async fn send_tool_response(
        &self,
        call_id: String,
        name: String,
        result: serde_json::Value,
    ) -> Result<()> {
        match self {
            Self::Realtime(g) => g.send_tool_response(call_id, name, result).await,
            Self::HttpVlm(l) => l.send_tool_response(call_id, name, result).await,
        }
    }

    async fn close(&self) {
        match self {
            Self::Realtime(g) => g.close().await,
            Self::HttpVlm(l) => l.close().await,
        }
    }
}

struct PendingConfirm {
    call_id: String,
    action: DesktopAction,
    reason: String,
    is_budget_pause: bool,
}

pub async fn run_session(cfg: Config) -> Result<()> {
    if let Some(warn_msg) = cfg.check_config_permissions() {
        warn!("{warn_msg}");
    }

    // 0. Scan all installed Linux applications ONCE at startup (APT, Snap, Flatpak, user .desktop)
    let app_catalog = AppCatalog::scan();
    let mut triggers = TriggerStore::load();
    let mut acoustic_detector = AcousticDetector::new();
    let mut fastpath = FastPathRouter::new();
    let mut startup_context = app_catalog.prompt_summary();
    let saved_triggers_summary = triggers.prompt_summary();
    if !saved_triggers_summary.is_empty() {
        startup_context.push_str("\n\nACTIVE SAVED TRIGGERS:\n");
        startup_context.push_str(&saved_triggers_summary);
    }
    println!(
        "Indexed {} installed desktop apps ({} saved triggers) at startup.",
        app_catalog.len(),
        triggers.list().len()
    );

    // 1. Connect combined XDG RemoteDesktop + ScreenCast portal (asks permission once, saves restore token)
    let (mut portal, pw_stream) = DesktopPortal::connect(cfg.action_speed).await?;
    let (screen_w, screen_h) = portal.dimensions();

    // 2. Start live PipeWire video capture + perceptual dHash frame diffing
    let (mut frame_rx, capture_ctrl) = spawn_pipewire_capture(pw_stream, cfg.capture.clone())?;

    // 3. Connect to selected Brain provider (Realtime WebSocket OR HTTP Vision-Language Model)
    let (brain, mut brain_rx, active_model_label) = match cfg.provider {
        BrainProvider::Gemini => {
            let api_key = cfg.resolve_gemini_api_key().ok_or_else(|| {
                anyhow!(
                    "No API key found for realtime WebSocket provider. Set GEMINI_API_KEY or switch to `--provider local`."
                )
            })?;
            let (g, rx) = realtime_ws::connect(
                &cfg.gemini,
                &api_key,
                &cfg.custom_instructions,
                &startup_context,
                screen_w,
                screen_h,
            )
            .await?;
            (BrainHandle::Realtime(g), rx, cfg.gemini.model.clone())
        }
        BrainProvider::Local => {
            let (l, rx) = http_vlm::connect_http_vlm(
                cfg.local_brain.clone(),
                cfg.custom_instructions.clone(),
                startup_context.clone(),
                screen_w,
                screen_h,
            )?;
            let lbl = format!("{} @ {}", cfg.local_brain.model, cfg.local_brain.base_url);
            (BrainHandle::HttpVlm(l), rx, lbl)
        }
    };

    // 4. Spawn transparent click-through overlay + floating top-center command pill
    let (overlay, mut ui_rx) = if cfg.overlay.enabled {
        match spawn_overlay(cfg.overlay.clone()) {
            Ok((h, rx)) => (Some(h), Some(rx)),
            Err(err) => {
                warn!("Overlay unavailable ({err}); continuing in terminal-only mode");
                (None, None)
            }
        }
    } else {
        (None, None)
    };

    // 5. Start voice pipeline (Whisper GPU, Sherpa CPU, Hex /streams, or Direct PipeWire mic)
    let voice_ctrl = VoiceControl::new(false);
    let mut voice_rx = match spawn_voice_pipeline(cfg.voice_source, &cfg.whisper_url, voice_ctrl.clone()).await {
        Ok(rx) => Some(rx),
        Err(err) => {
            warn!("Voice pipeline unavailable ({err}); continuing with keyboard input");
            None
        }
    };

    // 6. Optional audio playback worker for Gemini Live 24 kHz PCM replies
    let audio_player = if cfg.gemini.play_audio_replies {
        spawn_audio_player_24k()
    } else {
        None
    };

    // 7. Interactive stdin line reader (lets users type prompts or y/n confirmations in terminal too)
    let (stdin_tx, mut stdin_rx) = mpsc::channel::<String>(16);
    tokio::spawn(async move {
        let mut lines = BufReader::new(tokio::io::stdin()).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            if stdin_tx.send(line).await.is_err() {
                break;
            }
        }
    });

    let mut safety = SafetyGuard::new(cfg.safety.clone(), cfg.budget.clone());
    let mut pending_confirm: Option<PendingConfirm> = None;
    let mut acting = false;
    let mut last_hex_stable = String::new();
    let mut heard_buf = String::new();
    let mut turn_reply_buf = String::new();
    let mut last_agent_action_at = Instant::now() - Duration::from_secs(60);
    let mut last_audio_reply_at = Instant::now() - Duration::from_secs(60);
    let mut recent_actions: HashMap<String, Instant> = HashMap::new();

    if let Some(ov) = &overlay {
        ov.set_status(
            HudMood::Listening,
            "Live — speak or click pill to type (Esc×2 stops)",
        );
    }
    println!(
        "Open Skydive live ({screen_w}x{screen_h}, model: {active_model_label}). Type commands here or in the top capsule. Ctrl+C to quit."
    );

    let mut sigint = std::pin::pin!(tokio::signal::ctrl_c());

    loop {
        tokio::select! {
            _ = &mut sigint => {
                info!("Ctrl+C received; shutting down cleanly");
                break;
            }

            // Live desktop video frames -> Gemini Live WebSocket
            maybe_frame = frame_rx.recv() => {
                let Some(frame) = maybe_frame else {
                    warn!("Screen capture ended");
                    break;
                };
                if pending_confirm.is_some() {
                    continue;
                }
                if let Some(budget_ev) = safety.record_frame_sent() {
                    match budget_ev {
                        BudgetEvent::Notice { percent, frames } => {
                            let msg = format!("Session budget: {percent}% ({frames} frames streamed)");
                            info!("{msg}");
                            if let Some(ov) = &overlay {
                                ov.set_status(HudMood::Listening, msg);
                            }
                        }
                        BudgetEvent::PauseAtHalf { percent, frames } => {
                            let msg = format!("50% budget reached ({percent}%, {frames} frames). Continue?");
                            warn!("{msg}");
                            capture_ctrl.set_paused(true);
                            voice_ctrl.set_muted(true);
                            pending_confirm = Some(PendingConfirm {
                                call_id: String::new(),
                                action: DesktopAction::Wait { ms: 0 },
                                reason: msg.clone(),
                                is_budget_pause: true,
                            });
                            if let Some(ov) = &overlay {
                                ov.send(OverlayCmd::SetMuted(true));
                                ov.send(OverlayCmd::ShowConfirm { prompt: msg.clone() });
                            }
                            println!("[BUDGET PAUSE] {msg} (click ALLOW or type 'y'/'n')");
                            continue;
                        }
                        BudgetEvent::LimitReached { frames } => {
                            let msg = format!("Session frame budget reached ({frames} frames). Stopping.");
                            warn!("{msg}");
                            println!("{msg}");
                            break;
                        }
                    }
                }
                debug!(seq = frame.seq, bytes = frame.jpeg_bytes.len(), diff = frame.diff_bits, "Streaming desktop frame");
                if let Err(err) = brain.send_video_frame(frame).await {
                    warn!("Frame send failed: {}", redact_secrets(&err.to_string()));
                    break;
                }
            }

            // Voice input (Hex local streaming STT or Direct Mic PCM)
            maybe_voice = recv_opt(&mut voice_rx) => {
                let Some(ev) = maybe_voice else {
                    voice_rx = None;
                    continue;
                };
                if pending_confirm.is_some() {
                    continue;
                }
                match ev {
                    VoiceEvent::BackendChanged(label) => {
                        info!(voice = %label, "Voice backend ready");
                        if let Some(ov) = &overlay {
                            ov.set_status(HudMood::Listening, format!("{label} — ready"));
                        }
                    }
                    VoiceEvent::Partial { stable, tentative } => {
                        let combined = format!("{stable}{tentative}");
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetTranscriptPreview(combined.clone()));
                        }
                        // Speculative fast-path: fire obvious local commands mid-sentence!
                        if let Some((fp_label, fp_action)) =
                            fastpath.match_speculative(&stable, &app_catalog)
                        {
                            println!("\n[FastPath] {fp_label}");
                            if let Some(ov) = &overlay {
                                ov.set_status(HudMood::Acting, fp_label);
                            }
                            let _ = execute_action(
                                &mut portal,
                                &app_catalog,
                                &mut triggers,
                                &mut safety,
                                overlay.as_ref(),
                                &capture_ctrl,
                                &fp_action,
                            )
                            .await;
                        }
                        // Stream newly committed stable words into Gemini Live (only for realtime streaming brains;
                        // local HTTP brains receive the complete utterance on Segment/Final).
                        if brain.supports_realtime_text()
                            && stable.len() > last_hex_stable.len()
                            && stable.starts_with(&last_hex_stable)
                        {
                            let delta = stable[last_hex_stable.len()..].trim().to_string();
                            if !delta.is_empty() {
                                capture_ctrl.force_next_frame();
                                let _ = brain.send_realtime_text(delta).await;
                            }
                            last_hex_stable = stable;
                        }
                    }
                    VoiceEvent::Segment { text } | VoiceEvent::Final { text } => {
                        let Some(sanitized) = crate::fastpath::sanitize_spoken_input(&text) else {
                            debug!(raw = %text, "Ignored pure filler / non-command chatter");
                            if let Some(ov) = &overlay {
                                ov.set_status(HudMood::Listening, "Ready");
                            }
                            fastpath.reset_utterance();
                            last_hex_stable.clear();
                            continue;
                        };
                        let clean = sanitized.trim();
                        if !clean.is_empty() {
                            println!("[Voice] {clean}");
                            safety.reset_turn_counter();
                            capture_ctrl.force_next_frame();

                            // 1. Check custom on-the-fly spoken phrase triggers locally (<10 ms)
                            if let Some(rule) = triggers.match_phrase(clean) {
                                println!("[Phrase Trigger FIRED] {}", rule.label);
                                if let Some(ov) = &overlay {
                                    ov.set_status(HudMood::Acting, format!("Trigger → {}", rule.label));
                                }
                                match execute_action(
                                    &mut portal,
                                    &app_catalog,
                                    &mut triggers,
                                    &mut safety,
                                    overlay.as_ref(),
                                    &capture_ctrl,
                                    &rule.action,
                                )
                                .await
                                {
                                    Ok(detail) => {
                                        println!("[Trigger OK] {detail}");
                                        if let Some(ov) = &overlay {
                                            ov.set_status(HudMood::Listening, format!("Trigger: {}", rule.label));
                                        }
                                    }
                                    Err(err) => println!(
                                        "[Trigger ERR] {}",
                                        redact_secrets(&err.to_string())
                                    ),
                                }
                                fastpath.reset_utterance();
                                last_hex_stable.clear();
                                continue;
                            }

                            // 2. Speculative fast-path: fire instant local commands (<20 ms)
                            let mut handled_by_fastpath = false;
                            if let Some((fp_label, fp_action)) =
                                fastpath.match_speculative(clean, &app_catalog)
                            {
                                println!("[FastPath] {fp_label}");
                                if let Some(ov) = &overlay {
                                    ov.set_status(HudMood::Acting, fp_label.clone());
                                }
                                let _ = execute_action(
                                    &mut portal,
                                    &app_catalog,
                                    &mut triggers,
                                    &mut safety,
                                    overlay.as_ref(),
                                    &capture_ctrl,
                                    &fp_action,
                                )
                                .await;
                                let lower_clean = clean.to_lowercase();
                                let is_compound = lower_clean.contains(" and ")
                                    || lower_clean.contains(" then ")
                                    || lower_clean.contains(" to ")
                                    || lower_clean.contains(" search ")
                                    || lower_clean.contains(" play ")
                                    || lower_clean.contains(" when i ");
                                if !is_compound {
                                    handled_by_fastpath = true;
                                    if let Some(ov) = &overlay {
                                        ov.set_status(HudMood::Listening, fp_label);
                                    }
                                }
                            }
                            fastpath.reset_utterance();
                            if handled_by_fastpath {
                                last_hex_stable.clear();
                                continue;
                            }
                            let to_send = if brain.supports_realtime_text()
                                && !last_hex_stable.is_empty()
                                && clean.starts_with(&last_hex_stable)
                            {
                                clean[last_hex_stable.len()..].trim().to_string()
                            } else {
                                clean.to_string()
                            };
                            last_hex_stable.clear();
                            if !to_send.is_empty() {
                                turn_reply_buf.clear();
                                if let Some(ov) = &overlay {
                                    ov.set_status(HudMood::Acting, format!("Thinking: {to_send}"));
                                }
                                let _ = brain.send_user_turn(to_send).await;
                            }
                        }
                    }
                    VoiceEvent::RawAudioPcm16k { pcm, rms_norm } => {
                        // Local <50us acoustic gesture detector (finger snap / double snap / clap)
                        let now = Instant::now();
                        if triggers.has_acoustic_rules() {
                            if let Some(gesture) = acoustic_detector.process_chunk(
                                &pcm,
                                now,
                                triggers.has_double_snap_rule(),
                            ) {
                                if let Some(rule) = triggers.match_acoustic(gesture) {
                                    println!("\n[Trigger FIRED: {gesture:?}] {}", rule.label);
                                    if let Some(ov) = &overlay {
                                        ov.set_status(
                                            HudMood::Acting,
                                            format!("{gesture:?} → {}", rule.label),
                                        );
                                    }
                                    match execute_action(
                                        &mut portal,
                                        &app_catalog,
                                        &mut triggers,
                                        &mut safety,
                                        overlay.as_ref(),
                                        &capture_ctrl,
                                        &rule.action,
                                    )
                                    .await
                                    {
                                        Ok(detail) => println!("[Trigger OK] {detail}"),
                                        Err(err) => println!(
                                            "[Trigger ERR] {}",
                                            redact_secrets(&err.to_string())
                                        ),
                                    }
                                    continue;
                                }
                            }
                        }

                        // Echo suppression when --speak is playing Gemini audio on laptop speakers
                        if audio_player.is_some()
                            && last_audio_reply_at.elapsed() < Duration::from_millis(350)
                        {
                            if let Some(ov) = &overlay {
                                ov.send(OverlayCmd::SetMicLevel(0.0));
                            }
                            continue;
                        }

                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetMicLevel(rms_norm));
                        }
                        let _ = brain.send_audio_pcm16k(pcm).await;
                    }
                    VoiceEvent::LocalAcousticPcm { pcm, rms_norm } => {
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetMicLevel(rms_norm));
                        }
                        // Run local <50us acoustic gesture detector (snap/double-snap/clap) in 40ms slices
                        // without uploading raw audio to the cloud (Hex handles STT locally!).
                        if triggers.has_acoustic_rules() {
                            let now = Instant::now();
                            for slice in pcm.chunks(1280) {
                                if let Some(gesture) = acoustic_detector.process_chunk(
                                    slice,
                                    now,
                                    triggers.has_double_snap_rule(),
                                ) {
                                    if let Some(rule) = triggers.match_acoustic(gesture) {
                                        println!("\n[Trigger FIRED: {gesture:?}] {}", rule.label);
                                        if let Some(ov) = &overlay {
                                            ov.set_status(
                                                HudMood::Acting,
                                                format!("{gesture:?} → {}", rule.label),
                                            );
                                        }
                                        match execute_action(
                                            &mut portal,
                                            &app_catalog,
                                            &mut triggers,
                                            &mut safety,
                                            overlay.as_ref(),
                                            &capture_ctrl,
                                            &rule.action,
                                        )
                                        .await
                                        {
                                            Ok(detail) => println!("[Trigger OK] {detail}"),
                                            Err(err) => println!(
                                                "[Trigger ERR] {}",
                                                redact_secrets(&err.to_string())
                                            ),
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                    VoiceEvent::MicLevel(lvl) => {
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetMicLevel(lvl));
                        }
                    }
                    VoiceEvent::StatusHint(hint) => {
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetTranscriptPreview(hint));
                        }
                    }
                }
            }

            // Gemini Live responses & tool calls
            maybe_brain = brain_rx.recv() => {
                let Some(ev) = maybe_brain else {
                    info!("Gemini Live stream closed");
                    break;
                };
                match ev {
                    BrainEvent::Ready => {
                        capture_ctrl.force_next_frame();
                    }
                    BrainEvent::InputTranscriptDelta(text) => {
                        heard_buf.push_str(&text);
                        if heard_buf.len() > 140 {
                            let tail: String = heard_buf.chars().rev().take(90).collect::<String>().chars().rev().collect();
                            heard_buf = tail;
                        }
                        print!("\r[Heard] {}   ", heard_buf.trim());
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetTranscriptPreview(format!("Heard: {}", heard_buf.trim())));
                        }
                        // Check custom spoken phrase triggers immediately
                        if let Some(rule) = triggers.match_phrase(&heard_buf) {
                            println!("\n[Phrase Trigger FIRED] {}", rule.label);
                            if let Some(ov) = &overlay {
                                ov.set_status(HudMood::Acting, format!("Trigger → {}", rule.label));
                            }
                            match execute_action(
                                &mut portal,
                                &app_catalog,
                                &mut triggers,
                                &mut safety,
                                overlay.as_ref(),
                                &capture_ctrl,
                                &rule.action,
                            )
                            .await
                            {
                                Ok(detail) => println!("[Trigger OK] {detail}"),
                                Err(err) => println!("[Trigger ERR] {}", redact_secrets(&err.to_string())),
                            }
                        }
                    }
                    BrainEvent::TextDelta(text) => {
                        if !heard_buf.is_empty() {
                            println!();
                            heard_buf.clear();
                        }
                        print!("{text}");
                        let _ = std::io::Write::flush(&mut std::io::stdout());
                        if !turn_reply_buf.is_empty() && !text.starts_with(' ') {
                            turn_reply_buf.push(' ');
                        }
                        turn_reply_buf.push_str(text.trim());
                        if let Some(ov) = &overlay {
                            ov.set_status(
                                if acting { HudMood::Acting } else { HudMood::Listening },
                                turn_reply_buf.trim(),
                            );
                        }
                    }
                    BrainEvent::AudioPcm24k(pcm) => {
                        if let Some(player) = &audio_player {
                            last_audio_reply_at = Instant::now();
                            let _ = player.try_send(pcm);
                        }
                    }
                    BrainEvent::Interrupted => {
                        acting = false;
                        turn_reply_buf.clear();
                        safety.clear_synthetic_cursor();
                        if let Some(ov) = &overlay {
                            ov.set_status(HudMood::Listening, "Interrupted — listening");
                        }
                    }
                    BrainEvent::TurnComplete => {
                        println!();
                        acting = false;
                        safety.clear_synthetic_cursor();
                        safety.reset_turn_counter();
                        if let Some(ov) = &overlay {
                            if pending_confirm.is_none() {
                                let final_status = turn_reply_buf.trim();
                                if final_status.is_empty() {
                                    ov.set_status(HudMood::Listening, "Ready");
                                } else {
                                    ov.set_status(HudMood::Listening, final_status);
                                }
                            }
                        }
                        turn_reply_buf.clear();
                    }
                    BrainEvent::GoAway { reason } => {
                        warn!("Gemini Live GoAway received ({reason}) — session nearing 10m connection window");
                        if let Some(ov) = &overlay {
                            ov.set_status(HudMood::Paused, format!("Server reconnect soon ({reason})"));
                        }
                    }
                    BrainEvent::Usage { total_tokens } => {
                        safety.record_tokens(total_tokens);
                    }
                    BrainEvent::Error(err) => {
                        warn!("Gemini Live error: {}", redact_secrets(&err));
                        break;
                    }
                    BrainEvent::ToolCall { call_id, action } => {
                        let label = action.short_label();
                        let tool_name = action_tool_name(&action).to_string();

                        match safety.check_action(&action) {
                            SafetyVerdict::Block { reason } => {
                                warn!("Blocked unsafe action ({label}): {reason}");
                                let _ = brain.send_tool_response(
                                    call_id,
                                    tool_name,
                                    json!({ "ok": false, "blocked": true, "reason": reason }),
                                ).await;
                            }
                            SafetyVerdict::RequireConfirmation { reason } => {
                                warn!("Safety gate paused action ({label}): {reason}");
                                acting = false;
                                capture_ctrl.set_paused(true);
                                pending_confirm = Some(PendingConfirm {
                                    call_id,
                                    action,
                                    reason: reason.clone(),
                                    is_budget_pause: false,
                                });
                                if let Some(ov) = &overlay {
                                    ov.send(OverlayCmd::ShowConfirm {
                                        prompt: format!("Confirm: {reason}"),
                                    });
                                }
                                println!("\n[CONFIRM REQUIRED] {reason}\nClick ALLOW/DENY on the top bar or type 'y' / 'n':");
                            }
                            SafetyVerdict::Allow => {
                                // Deduplicate rapid repeated calls from Gemini Live (e.g. double open_url / launch_app)
                                if let Some(dedup_key) = action_dedup_key(&action) {
                                    let now = Instant::now();
                                    if let Some(prev) = recent_actions.get(&dedup_key) {
                                        if now.duration_since(*prev) < Duration::from_secs(3) {
                                            info!("Deduplicated repeated action within 3s: {label}");
                                            let _ = brain
                                                .send_tool_response(
                                                    call_id,
                                                    tool_name,
                                                    json!({ "ok": true, "deduplicated": true, "detail": "already executed moments ago" }),
                                                )
                                                .await;
                                            continue;
                                        }
                                    }
                                    recent_actions.insert(dedup_key, now);
                                }

                                acting = true;
                                println!("\n[Action] {label}");
                                if let Some(ov) = &overlay {
                                    ov.set_status(HudMood::Acting, label.clone());
                                }
                                let res = execute_action(
                                    &mut portal,
                                    &app_catalog,
                                    &mut triggers,
                                    &mut safety,
                                    overlay.as_ref(),
                                    &capture_ctrl,
                                    &action,
                                ).await;
                                last_agent_action_at = Instant::now();
                                let payload = match res {
                                    Ok(msg) => {
                                        println!("[Action OK] {msg}");
                                        json!({ "ok": true, "detail": msg })
                                    }
                                    Err(err) => {
                                        let clean = redact_secrets(&err.to_string());
                                        warn!("Action failed ({label}): {clean}");
                                        println!("[Action ERR] {label}: {clean}");
                                        json!({ "ok": false, "error": clean })
                                    }
                                };
                                let _ = brain.send_tool_response(call_id, tool_name, payload).await;
                            }
                        }
                    }
                }
            }

            // Floating HUD pill events (click Stop, Toggle Mic, Submit Text, Allow/Deny, Esc×2, Mouse Takeover)
            maybe_ui = recv_unbounded_opt(&mut ui_rx) => {
                let Some(ui_ev) = maybe_ui else {
                    ui_rx = None;
                    continue;
                };
                match ui_ev {
                    OverlayUiEvent::SubmitText(text) => {
                        let clean = text.trim().to_string();
                        if !clean.is_empty() {
                            println!("[You] {clean}");
                            safety.reset_turn_counter();
                            capture_ctrl.force_next_frame();
                            turn_reply_buf.clear();
                            if let Some(ov) = &overlay {
                                ov.set_status(HudMood::Acting, format!("Thinking: {clean}"));
                            }
                            let _ = brain.send_user_turn(clean).await;
                        }
                    }
                    OverlayUiEvent::ToggleMute => {
                        let now_muted = voice_ctrl.toggle_mute();
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::SetMuted(now_muted));
                        }
                    }
                    OverlayUiEvent::ClearClicked => {
                        info!("Cleared screen annotations");
                    }
                    OverlayUiEvent::StopClicked | OverlayUiEvent::DoubleEscape => {
                        info!("Emergency stop triggered by user");
                        acting = false;
                        safety.clear_synthetic_cursor();
                        if let Some(pending) = pending_confirm.take() {
                            if !pending.is_budget_pause {
                                let name = action_tool_name(&pending.action).to_string();
                                let _ = brain.send_tool_response(
                                    pending.call_id,
                                    name,
                                    json!({ "ok": false, "cancelled_by_user": true }),
                                ).await;
                            }
                        }
                        capture_ctrl.set_paused(false);
                        if let Some(ov) = &overlay {
                            ov.send(OverlayCmd::HideConfirm);
                            ov.clear_annotations();
                            ov.set_status(HudMood::Paused, "Stopped — speak or type to resume");
                        }
                        let _ = brain.send_user_turn("STOP immediately. Cancel the current task and wait for my next instruction.".to_string()).await;
                    }
                    OverlayUiEvent::ConfirmDecision(approved) => {
                        handle_confirm_decision(
                            approved,
                            &mut pending_confirm,
                            &mut portal,
                            &app_catalog,
                            &mut triggers,
                            &mut safety,
                            &brain,
                            overlay.as_ref(),
                            &capture_ctrl,
                            &voice_ctrl,
                            &mut acting,
                        ).await;
                    }
                    OverlayUiEvent::PointerMoved { x, y } => {
                        // Human priority: if user physically moves mouse shortly after agent moved it, yield!
                        if acting && last_agent_action_at.elapsed() > Duration::from_millis(250) {
                            if safety.check_human_takeover(x as f64, y as f64) {
                                info!(x, y, "Human pointer movement detected — yielding control");
                                acting = false;
                                safety.clear_synthetic_cursor();
                                if let Some(ov) = &overlay {
                                    ov.set_status(HudMood::Paused, "You took control — paused");
                                }
                                let _ = brain.send_realtime_text(
                                    "[System: The user moved their mouse to take over control. Pause desktop actions until the user instructs you again.]".to_string()
                                ).await;
                            }
                        }
                    }
                    OverlayUiEvent::Closed => {
                        break;
                    }
                }
            }

            // Terminal stdin commands (fallback for typing or y/n confirm)
            maybe_line = stdin_rx.recv() => {
                let Some(line) = maybe_line else {
                    continue;
                };
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if pending_confirm.is_some() {
                    let approved = matches!(trimmed.to_lowercase().as_str(), "y" | "yes" | "allow");
                    handle_confirm_decision(
                        approved,
                        &mut pending_confirm,
                        &mut portal,
                        &app_catalog,
                        &mut triggers,
                        &mut safety,
                        &brain,
                        overlay.as_ref(),
                        &capture_ctrl,
                        &voice_ctrl,
                        &mut acting,
                    ).await;
                    continue;
                }
                if trimmed.eq_ignore_ascii_case("/quit") || trimmed.eq_ignore_ascii_case("/exit") {
                    break;
                }
                if trimmed.eq_ignore_ascii_case("/clear") {
                    if let Some(ov) = &overlay {
                        ov.clear_annotations();
                    }
                    continue;
                }
                safety.reset_turn_counter();
                capture_ctrl.force_next_frame();
                let _ = brain.send_user_turn(trimmed.to_string()).await;
            }
        }
    }

    // Clean, leak-free shutdown
    brain.close().await;
    if let Some(ov) = overlay {
        ov.send(OverlayCmd::Quit);
    }
    let _ = portal.close().await;
    info!(
        frames = safety.frames_sent(),
        tokens = safety.total_tokens(),
        "Open Skydive session ended cleanly"
    );
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn handle_confirm_decision(
    approved: bool,
    pending_confirm: &mut Option<PendingConfirm>,
    portal: &mut DesktopPortal,
    app_catalog: &AppCatalog,
    triggers: &mut TriggerStore,
    safety: &mut SafetyGuard,
    brain: &BrainHandle,
    overlay: Option<&OverlayHandle>,
    capture_ctrl: &CaptureControl,
    voice_ctrl: &VoiceControl,
    acting: &mut bool,
) {
    let Some(pending) = pending_confirm.take() else {
        return;
    };
    if let Some(ov) = overlay {
        ov.send(OverlayCmd::HideConfirm);
    }

    if pending.is_budget_pause {
        if approved {
            safety.approve_past_fifty_percent();
            capture_ctrl.set_paused(false);
            voice_ctrl.set_muted(false);
            if let Some(ov) = overlay {
                ov.send(OverlayCmd::SetMuted(false));
                ov.set_status(HudMood::Listening, "Budget approved — continuing");
            }
        } else {
            if let Some(ov) = overlay {
                ov.set_status(HudMood::Paused, "Paused at 50% budget");
            }
        }
        return;
    }

    capture_ctrl.set_paused(false);
    let tool_name = action_tool_name(&pending.action).to_string();
    if approved {
        info!("User approved sensitive action: {}", pending.reason);
        *acting = true;
        let res = execute_action(portal, app_catalog, triggers, safety, overlay, capture_ctrl, &pending.action).await;
        let payload = match res {
            Ok(msg) => json!({ "ok": true, "user_confirmed": true, "detail": msg }),
            Err(err) => json!({ "ok": false, "error": redact_secrets(&err.to_string()) }),
        };
        let _ = brain
            .send_tool_response(pending.call_id, tool_name, payload)
            .await;
    } else {
        info!("User denied sensitive action: {}", pending.reason);
        if let Some(ov) = overlay {
            ov.set_status(HudMood::Listening, "Action denied by user");
        }
        let _ = brain
            .send_tool_response(
                pending.call_id,
                tool_name,
                json!({ "ok": false, "denied_by_user": true }),
            )
            .await;
    }
}

async fn execute_action(
    portal: &mut DesktopPortal,
    app_catalog: &AppCatalog,
    triggers: &mut TriggerStore,
    safety: &mut SafetyGuard,
    overlay: Option<&OverlayHandle>,
    capture_ctrl: &CaptureControl,
    action: &DesktopAction,
) -> Result<String> {
    match action {
        DesktopAction::Click {
            x,
            y,
            button,
            double,
            description,
            ..
        } => {
            let (px, py) = portal
                .click_norm(NormPoint { x: *x, y: *y }, *button, *double)
                .await?;
            if let Some(ov) = overlay {
                ov.emit_click_ripple(*x as f32, *y as f32, *double);
            }
            safety.record_synthetic_cursor(px, py);
            capture_ctrl.force_next_frame();
            let verb = if *double { "double-clicked" } else { "clicked" };
            Ok(format!("{verb} {description} at ({px:.0}, {py:.0})"))
        }
        DesktopAction::MoveMouse { x, y } => {
            let (px, py) = portal.move_mouse_norm(NormPoint { x: *x, y: *y }).await?;
            safety.record_synthetic_cursor(px, py);
            Ok(format!("moved to ({px:.0}, {py:.0})"))
        }
        DesktopAction::Drag {
            from_x,
            from_y,
            to_x,
            to_y,
            ..
        } => {
            portal
                .drag_norm(
                    NormPoint {
                        x: *from_x,
                        y: *from_y,
                    },
                    NormPoint { x: *to_x, y: *to_y },
                )
                .await?;
            let (px, py) = portal.last_cursor();
            safety.record_synthetic_cursor(px, py);
            capture_ctrl.force_next_frame();
            Ok("drag completed".to_string())
        }
        DesktopAction::Scroll {
            x,
            y,
            delta_x,
            delta_y,
        } => {
            portal
                .scroll_norm(NormPoint { x: *x, y: *y }, *delta_x, *delta_y)
                .await?;
            capture_ctrl.force_next_frame();
            Ok(format!("scrolled dx={delta_x} dy={delta_y}"))
        }
        DesktopAction::TypeText {
            text,
            x,
            y,
            clear_first,
            press_enter,
            ..
        } => {
            if let (Some(tx), Some(ty)) = (x, y) {
                let (px, py) = portal
                    .click_norm(NormPoint { x: *tx, y: *ty }, crate::brain::MouseButton::Left, false)
                    .await?;
                if let Some(ov) = overlay {
                    ov.emit_click_ripple(*tx as f32, *ty as f32, false);
                }
                safety.record_synthetic_cursor(px, py);
                tokio::time::sleep(Duration::from_millis(60)).await;
            }
            if *clear_first {
                portal.press_key_combo("ctrl+a").await?;
                tokio::time::sleep(Duration::from_millis(30)).await;
                portal.press_key_combo("BackSpace").await?;
                tokio::time::sleep(Duration::from_millis(30)).await;
            }
            let clean = sanitize_typed_text(text);
            portal.type_text(&clean, *press_enter).await?;
            capture_ctrl.force_next_frame();
            Ok(format!("typed {} chars", clean.chars().count()))
        }
        DesktopAction::PressKey { keys, .. } => {
            portal.press_key_combo(keys).await?;
            capture_ctrl.force_next_frame();
            Ok(format!("pressed {keys}"))
        }
        DesktopAction::AnnotateCircle {
            x,
            y,
            radius,
            label,
        } => {
            if let Some(ov) = overlay {
                ov.add_annotation(Annotation::Circle {
                    x: *x as f32,
                    y: *y as f32,
                    radius: *radius as f32,
                    label: label.clone(),
                });
            }
            Ok("circle drawn".to_string())
        }
        DesktopAction::AnnotateArrow {
            from_x,
            from_y,
            to_x,
            to_y,
            label,
        } => {
            if let Some(ov) = overlay {
                ov.add_annotation(Annotation::Arrow {
                    from_x: *from_x as f32,
                    from_y: *from_y as f32,
                    to_x: *to_x as f32,
                    to_y: *to_y as f32,
                    label: label.clone(),
                });
            }
            Ok("arrow drawn".to_string())
        }
        DesktopAction::AnnotateBox {
            x,
            y,
            width,
            height,
            label,
        } => {
            if let Some(ov) = overlay {
                ov.add_annotation(Annotation::Box {
                    x: *x as f32,
                    y: *y as f32,
                    width: *width as f32,
                    height: *height as f32,
                    label: label.clone(),
                });
            }
            Ok("box drawn".to_string())
        }
        DesktopAction::AnnotateNote { x, y, text } => {
            if let Some(ov) = overlay {
                ov.add_annotation(Annotation::Note {
                    x: *x as f32,
                    y: *y as f32,
                    text: text.clone(),
                });
            }
            Ok("note shown".to_string())
        }
        DesktopAction::ClearAnnotations => {
            if let Some(ov) = overlay {
                ov.clear_annotations();
            }
            Ok("annotations cleared".to_string())
        }
        DesktopAction::LaunchApp { app } => {
            let launched = app_catalog.launch(app)?;
            tokio::time::sleep(Duration::from_millis(300)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("launched {launched}"))
        }
        DesktopAction::CloseApp { app } => {
            let closed = close_linux_app(app_catalog, app)?;
            tokio::time::sleep(Duration::from_millis(250)).await;
            capture_ctrl.force_next_frame();
            Ok(closed)
        }
        DesktopAction::OpenUrl { url } => {
            open_linux_url(url)?;
            tokio::time::sleep(Duration::from_millis(300)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("opened {url}"))
        }
        DesktopAction::OpenFolder { path } => {
            let opened = open_linux_folder(path)?;
            tokio::time::sleep(Duration::from_millis(250)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("opened folder {opened}"))
        }
        DesktopAction::OpenFile { path } => {
            let opened = open_linux_file(path)?;
            tokio::time::sleep(Duration::from_millis(350)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("opened file {opened}"))
        }
        DesktopAction::ShowDesktop => {
            portal.press_key_combo("super+d").await?;
            tokio::time::sleep(Duration::from_millis(250)).await;
            capture_ctrl.force_next_frame();
            Ok("showing desktop".to_string())
        }
        DesktopAction::VolumeChange { delta_percent } => {
            adjust_linux_volume(*delta_percent)?;
            Ok(format!("adjusted volume by {delta_percent}%"))
        }
        DesktopAction::VolumeMute { mute } => {
            set_linux_mute(*mute)?;
            Ok(if *mute {
                "muted system audio".to_string()
            } else {
                "unmuted system audio".to_string()
            })
        }
        DesktopAction::ListWindows => gnome_window_bridge_list().await,
        DesktopAction::FocusWindow { window_id } => {
            gnome_window_bridge_op("FocusWindow", *window_id).await?;
            tokio::time::sleep(Duration::from_millis(200)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("focused window #{window_id}"))
        }
        DesktopAction::CloseWindow { window_id } => {
            gnome_window_bridge_op("CloseWindow", *window_id).await?;
            tokio::time::sleep(Duration::from_millis(250)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("closed window #{window_id}"))
        }
        DesktopAction::MinimizeWindow { window_id } => {
            gnome_window_bridge_op("MinimizeWindow", *window_id).await?;
            tokio::time::sleep(Duration::from_millis(200)).await;
            capture_ctrl.force_next_frame();
            Ok(format!("minimized window #{window_id}"))
        }
        DesktopAction::AddTrigger {
            trigger_type,
            phrase,
            action_kind,
            target,
            label,
        } => {
            let kind = match trigger_type.trim().to_lowercase().as_str() {
                "snap" | "finger_snap" => TriggerKind::Snap,
                "double_snap" | "double-snap" => TriggerKind::DoubleSnap,
                "clap" => TriggerKind::Clap,
                "phrase" | "voice" => TriggerKind::Phrase,
                other => return Err(anyhow!("Unknown trigger_type '{other}'")),
            };
            let bound_action = build_trigger_action(action_kind, target)?;
            let nice_label = label
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| bound_action.short_label());
            let next_num = triggers
                .list()
                .iter()
                .filter_map(|r| r.id.rsplit('_').next()?.parse::<usize>().ok())
                .max()
                .unwrap_or(0)
                + 1;
            let id = format!(
                "{}_{}",
                trigger_type.trim().to_lowercase(),
                next_num
            );
            let rule = TriggerRule {
                id: id.clone(),
                kind,
                phrase: phrase.clone(),
                label: nice_label.clone(),
                action: bound_action,
            };
            triggers.add_rule(rule)?;
            Ok(format!(
                "saved live trigger [{id}]: on {trigger_type} -> {nice_label}"
            ))
        }
        DesktopAction::ListTriggers => {
            let summary = triggers.prompt_summary();
            if summary.is_empty() {
                Ok("No active triggers configured.".to_string())
            } else {
                Ok(summary)
            }
        }
        DesktopAction::RemoveTrigger {
            id,
            trigger_type,
            all,
        } => {
            let kind = trigger_type.as_deref().and_then(|t| {
                match t.trim().to_lowercase().as_str() {
                    "snap" | "finger_snap" => Some(TriggerKind::Snap),
                    "double_snap" | "double-snap" => Some(TriggerKind::DoubleSnap),
                    "clap" => Some(TriggerKind::Clap),
                    "phrase" | "voice" => Some(TriggerKind::Phrase),
                    _ => None,
                }
            });
            let n = triggers.remove(id.as_deref(), kind, *all);
            Ok(format!("removed {n} trigger(s)"))
        }
        DesktopAction::Wait { ms } => {
            tokio::time::sleep(Duration::from_millis((*ms).min(5000))).await;
            capture_ctrl.force_next_frame();
            Ok(format!("waited {ms}ms"))
        }
        DesktopAction::TaskComplete { summary } => {
            if let Some(ov) = overlay {
                ov.set_status(HudMood::Listening, format!("Done: {summary}"));
            }
            Ok(summary.clone())
        }
    }
}

/// Gracefully close a specific user-owned running Linux application via SIGTERM (never touches
/// system processes, desktop compositors, shells, or open-skydive itself).
fn close_linux_app(app_catalog: &AppCatalog, raw: &str) -> Result<String> {
    use std::os::unix::fs::MetadataExt;
    let key = raw.trim().to_lowercase();
    if key.len() < 2 || key.len() > 80 {
        return Err(anyhow!("Invalid application name to close"));
    }

    // Never allow killing core desktop/session/agent processes
    const PROTECTED: &[&str] = &[
        "open-skydive",
        "gnome-shell",
        "mutter",
        "xwayland",
        "pipewire",
        "wireplumber",
        "systemd",
        "dbus-daemon",
        "xdg-desktop-portal",
        "bash",
        "zsh",
        "sh",
        "opencode",
        "gst-launch-1.0",
        "pw-record",
        "paplay",
    ];
    if PROTECTED.iter().any(|p| *p == key) {
        return Err(anyhow!("Refusing to close protected system process '{raw}'"));
    }

    let mut match_tokens: Vec<String> = vec![key.clone()];
    if let Some(entry) = app_catalog.find(&key) {
        if !entry.exec_bin.is_empty() && entry.exec_bin.len() >= 3 {
            match_tokens.push(entry.exec_bin.clone());
        }
        let stem_clean = entry.desktop_id.to_lowercase();
        if stem_clean.len() >= 3 {
            match_tokens.push(stem_clean);
        }
    }
    match key.as_str() {
        "docker" | "docker desktop" => match_tokens.push("docker-desktop".to_string()),
        "teams" | "microsoft teams" => match_tokens.push("teams-for-linux".to_string()),
        "files" | "file manager" => match_tokens.push("nautilus".to_string()),
        "settings" => match_tokens.push("gnome-control-center".to_string()),
        "chrome" | "google chrome" => match_tokens.push("chrome".to_string()),
        "brave" => match_tokens.push("brave".to_string()),
        "camera" | "webcam" => {
            match_tokens.push("cheese".to_string());
            match_tokens.push("snapshot".to_string());
        }
        _ => {}
    }

    let my_uid = unsafe { libc::geteuid() };
    let my_pid = std::process::id() as i32;
    let mut signaled: Vec<i32> = Vec::new();

    let Ok(proc_entries) = std::fs::read_dir("/proc") else {
        return Err(anyhow!("Could not read /proc"));
    };

    for entry in proc_entries.flatten() {
        let Ok(pid) = entry.file_name().to_string_lossy().parse::<i32>() else {
            continue;
        };
        if pid <= 1 || pid == my_pid {
            continue;
        }
        let path = entry.path();
        let Ok(meta) = std::fs::metadata(&path) else {
            continue;
        };
        // Only ever signal processes owned by the current user
        if meta.uid() != my_uid {
            continue;
        }

        let comm = std::fs::read_to_string(path.join("comm"))
            .unwrap_or_default()
            .trim()
            .to_lowercase();
        let cmdline_bytes = std::fs::read(path.join("cmdline")).unwrap_or_default();
        let cmdline = String::from_utf8_lossy(&cmdline_bytes)
            .replace('\0', " ")
            .to_lowercase();

        if PROTECTED
            .iter()
            .any(|p| comm == *p || cmdline.contains(&format!("/{p}")))
        {
            continue;
        }

        let matched = match_tokens.iter().any(|tok| {
            comm == *tok
                || comm.contains(tok.as_str())
                || cmdline.contains(&format!("/{tok}"))
                || cmdline.starts_with(tok.as_str())
        });

        if matched {
            let rc = unsafe { libc::kill(pid, libc::SIGTERM) };
            if rc == 0 {
                signaled.push(pid);
            }
        }
    }

    if signaled.is_empty() {
        return Err(anyhow!("No running user process found matching '{raw}'"));
    }

    Ok(format!(
        "sent graceful close (SIGTERM) to {} process(es) for '{raw}'",
        signaled.len()
    ))
}

fn action_dedup_key(action: &DesktopAction) -> Option<String> {
    match action {
        DesktopAction::LaunchApp { app } => Some(format!("launch:{}", app.trim().to_lowercase())),
        DesktopAction::CloseApp { app } => Some(format!("close_app:{}", app.trim().to_lowercase())),
        DesktopAction::OpenUrl { url } => Some(format!("open_url:{}", url.trim())),
        DesktopAction::OpenFolder { path } => Some(format!("open_folder:{}", path.trim().to_lowercase())),
        DesktopAction::OpenFile { path } => Some(format!("open_file:{}", path.trim().to_lowercase())),
        DesktopAction::CloseWindow { window_id } => Some(format!("close_win:{window_id}")),
        _ => None,
    }
}

async fn gnome_window_bridge_list() -> Result<String> {
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.openskydive.WindowBridge",
            "--object-path",
            "/org/openskydive/WindowBridge",
            "--method",
            "org.openskydive.WindowBridge.ListWindows",
        ])
        .stdin(Stdio::null())
        .output()
        .await?;
    if !out.status.success() {
        return Err(anyhow!(
            "Window bridge extension not active yet (run `open-skydive setup` and log out/in once, or use ctrl+shift+w / clicking X to close a single window)"
        ));
    }
    Ok(String::from_utf8_lossy(&out.stdout).trim().to_string())
}

async fn gnome_window_bridge_op(method: &str, window_id: u32) -> Result<()> {
    let fq = format!("org.openskydive.WindowBridge.{method}");
    let id_str = window_id.to_string();
    let out = Command::new("gdbus")
        .args([
            "call",
            "--session",
            "--dest",
            "org.openskydive.WindowBridge",
            "--object-path",
            "/org/openskydive/WindowBridge",
            "--method",
            &fq,
            &id_str,
        ])
        .stdin(Stdio::null())
        .output()
        .await?;
    if !out.status.success() {
        return Err(anyhow!(
            "Window bridge extension not active yet (log out/in once after `open-skydive setup`)"
        ));
    }
    let stdout = String::from_utf8_lossy(&out.stdout);
    if stdout.contains("false") {
        return Err(anyhow!("Window #{window_id} no longer exists"));
    }
    Ok(())
}

/// Open an existing directory under the user's home directory in the file manager.
fn open_linux_folder(raw: &str) -> Result<String> {
    let home = dirs::home_dir().ok_or_else(|| anyhow!("Could not resolve home directory"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 260 {
        return Err(anyhow!("Invalid folder path"));
    }

    let candidate = match trimmed.to_lowercase().as_str() {
        "home" | "~" => home.clone(),
        "desktop" => home.join("Desktop"),
        "downloads" => home.join("Downloads"),
        "documents" => home.join("Documents"),
        "pictures" => home.join("Pictures"),
        "videos" => home.join("Videos"),
        "music" => home.join("Music"),
        _ => {
            if let Some(rest) = trimmed.strip_prefix("~/") {
                home.join(rest)
            } else if trimmed.starts_with('/') {
                std::path::PathBuf::from(trimmed)
            } else {
                home.join(trimmed)
            }
        }
    };

    let canon_home = home.canonicalize().unwrap_or(home);
    let canon_target = candidate
        .canonicalize()
        .map_err(|_| anyhow!("Folder not found: {trimmed}"))?;
    if !canon_target.is_dir() {
        return Err(anyhow!("Path is not a directory: {trimmed}"));
    }
    if !canon_target.starts_with(&canon_home) {
        return Err(anyhow!(
            "Refused opening directory outside user home directory"
        ));
    }

    std::process::Command::new("xdg-open")
        .arg(&canon_target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(canon_target.display().to_string())
}

/// Safely open/play a non-executable user file (video, audio, PDF, image, doc) inside `$HOME`
/// with its default Linux desktop app via `xdg-open` (never invokes a shell or executables).
fn open_linux_file(raw: &str) -> Result<String> {
    use std::os::unix::fs::PermissionsExt;
    let home = dirs::home_dir().ok_or_else(|| anyhow!("Could not resolve user home directory"))?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.len() > 300 {
        return Err(anyhow!("Invalid file path"));
    }

    let candidate = if let Some(rest) = trimmed.strip_prefix("~/") {
        home.join(rest)
    } else if trimmed.starts_with('/') {
        std::path::PathBuf::from(trimmed)
    } else {
        home.join(trimmed)
    };

    let canon_home = home.canonicalize().unwrap_or(home);
    let canon_target = candidate
        .canonicalize()
        .map_err(|_| anyhow!("File not found: {trimmed}"))?;
    if !canon_target.is_file() {
        return Err(anyhow!("Path is not a regular file: {trimmed}"));
    }
    if !canon_target.starts_with(&canon_home) {
        return Err(anyhow!("Refused opening file outside user home directory"));
    }
    let ext = canon_target
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_lowercase();
    if matches!(ext.as_str(), "sh" | "bash" | "zsh" | "desktop" | "run" | "bin" | "appimage") {
        return Err(anyhow!("Refused opening script/executable file: {trimmed}"));
    }
    let mode = std::fs::metadata(&canon_target)?.permissions().mode();
    if mode & 0o111 != 0 {
        return Err(anyhow!("Refused opening executable file: {trimmed}"));
    }

    std::process::Command::new("xdg-open")
        .arg(&canon_target)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(canon_target.display().to_string())
}

/// Adjust default PipeWire/PulseAudio sink volume without invoking a shell.
fn adjust_linux_volume(delta_percent: i32) -> Result<()> {
    let clamped = delta_percent.clamp(-50, 50);
    if which_exists("wpctl") {
        let arg = if clamped >= 0 {
            format!("{}%+", clamped)
        } else {
            format!("{}%-", clamped.abs())
        };
        std::process::Command::new("wpctl")
            .args(["set-volume", "-l", "1.0", "@DEFAULT_AUDIO_SINK@", &arg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        return Ok(());
    }
    if which_exists("pactl") {
        let arg = if clamped >= 0 {
            format!("+{clamped}%")
        } else {
            format!("{clamped}%")
        };
        std::process::Command::new("pactl")
            .args(["set-sink-volume", "@DEFAULT_SINK@", &arg])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        return Ok(());
    }
    Err(anyhow!("Neither wpctl nor pactl found for volume control"))
}

fn set_linux_mute(mute: bool) -> Result<()> {
    if which_exists("wpctl") {
        std::process::Command::new("wpctl")
            .args(["set-mute", "@DEFAULT_AUDIO_SINK@", if mute { "1" } else { "0" }])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        return Ok(());
    }
    if which_exists("pactl") {
        std::process::Command::new("pactl")
            .args(["set-sink-mute", "@DEFAULT_SINK@", if mute { "1" } else { "0" }])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .status()?;
        return Ok(());
    }
    Err(anyhow!("Neither wpctl nor pactl found for mute control"))
}

/// Open an http:// or https:// URL in the default browser via `xdg-open` (strict scheme check).
fn open_linux_url(raw: &str) -> Result<()> {
    let url = raw.trim();
    if !(url.starts_with("https://") || url.starts_with("http://")) {
        return Err(anyhow!(
            "Refused non-HTTP(S) URL scheme in open_url"
        ));
    }
    if url.len() > 2048 || url.chars().any(|c| c.is_control() || c.is_whitespace()) {
        return Err(anyhow!("Invalid URL characters or length"));
    }
    std::process::Command::new("xdg-open")
        .arg(url)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()?;
    Ok(())
}

/// Optional 24 kHz mono s16le PCM playback via `paplay --raw` or `aplay -t raw` for spoken replies.
fn spawn_audio_player_24k() -> Option<mpsc::Sender<Vec<u8>>> {
    let mut child = if which_exists("paplay") {
        Command::new("paplay")
            .args([
                "--raw",
                "--rate=24000",
                "--channels=1",
                "--format=s16le",
                "--latency-msec=40",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()?
    } else if which_exists("aplay") {
        Command::new("aplay")
            .args(["-q", "-t", "raw", "-f", "S16_LE", "-r", "24000", "-c", "1"])
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true)
            .spawn()
            .ok()?
    } else {
        warn!("Neither paplay nor aplay found for --speak audio playback");
        return None;
    };

    info!("Spoken audio reply playback active (24 kHz PCM)");
    let mut stdin = child.stdin.take()?;
    let (tx, mut rx) = mpsc::channel::<Vec<u8>>(64);
    tokio::spawn(async move {
        while let Some(pcm) = rx.recv().await {
            if stdin.write_all(&pcm).await.is_err() {
                break;
            }
        }
        let _ = child.kill().await;
    });
    Some(tx)
}

async fn recv_opt<T>(rx: &mut Option<mpsc::Receiver<T>>) -> Option<T> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

async fn recv_unbounded_opt<T>(rx: &mut Option<mpsc::UnboundedReceiver<T>>) -> Option<T> {
    match rx {
        Some(r) => r.recv().await,
        None => std::future::pending().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_url_rejects_non_http_schemes() {
        assert!(open_linux_url("file:///etc/passwd").is_err());
        assert!(open_linux_url("javascript:alert(1)").is_err());
        assert!(open_linux_url("https://example.com; rm -rf /").is_err());
    }

    #[test]
    fn close_app_refuses_protected_processes() {
        let catalog = AppCatalog::scan();
        assert!(close_linux_app(&catalog, "gnome-shell").is_err());
        assert!(close_linux_app(&catalog, "open-skydive").is_err());
    }

    #[test]
    fn open_folder_blocks_outside_home() {
        assert!(open_linux_folder("/etc").is_err());
        assert!(open_linux_folder("../../etc").is_err());
    }

    #[test]
    fn open_file_blocks_outside_home_and_scripts() {
        assert!(open_linux_file("/etc/passwd").is_err());
        assert!(open_linux_file("~/nonexistent-test-file-12345.mp4").is_err());
    }
}
