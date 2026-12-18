#![cfg_attr(not(debug_assertions), windows_subsystem = "windows")]

mod core;

use core::{CmdResult, ConfigPatch, ConfigView};
use serde::{Deserialize, Serialize};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::{Arc, Mutex};
use tauri::{AppHandle, Emitter, Manager, State};

#[derive(Default)]
struct EngineHandle {
    child: Option<Child>,
    stdin: Option<ChildStdin>,
}

#[derive(Clone, Default)]
struct AppState {
    engine: Arc<Mutex<EngineHandle>>,
}

#[derive(Debug, Clone, Deserialize, Default)]
#[serde(rename_all = "camelCase")]
struct StartOpts {
    #[serde(default)]
    speak: bool,
    #[serde(default)]
    voice: Option<String>,
    #[serde(default)]
    speed: Option<String>,
    #[serde(default)]
    no_overlay: bool,
}

#[derive(Debug, Clone, Serialize)]
struct EngineStatus {
    running: bool,
    binary: String,
}

#[derive(Debug, Clone, Serialize)]
struct EngineStatePayload {
    running: bool,
}

#[derive(Debug, Clone, Serialize)]
struct EngineLogPayload {
    stream: String,
    line: String,
}

#[derive(Debug, Clone, Serialize)]
struct SimpleResult {
    ok: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

fn kill_engine(state: &Arc<Mutex<EngineHandle>>) {
    if let Ok(mut guard) = state.lock() {
        guard.stdin = None;
        if let Some(mut child) = guard.child.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[tauri::command]
fn engine_start(
    app: AppHandle,
    state: State<'_, AppState>,
    opts: Option<StartOpts>,
) -> SimpleResult {
    let opts = opts.unwrap_or_default();
    let engine_arc = Arc::clone(&state.engine);

    {
        let guard = match engine_arc.lock() {
            Ok(g) => g,
            Err(_) => {
                return SimpleResult {
                    ok: false,
                    error: Some("Internal state lock error".into()),
                };
            }
        };
        if guard.child.is_some() {
            return SimpleResult {
                ok: true,
                error: None,
            };
        }
    }

    let bin = core::resolve_engine_binary();
    let mut args = vec!["run".to_string()];
    if opts.speak {
        args.push("--speak".to_string());
    }
    if let Some(v) = opts.voice {
        if matches!(
            v.as_str(),
            "whisper" | "sherpa" | "auto" | "earlybird" | "hex" | "directmic" | "disabled"
        ) {
            args.push("--voice".to_string());
            args.push(v);
        }
    }
    if let Some(s) = opts.speed {
        if matches!(s.as_str(), "deliberate" | "balanced" | "fast") {
            args.push("--speed".to_string());
            args.push(s);
        }
    }
    if opts.no_overlay {
        args.push("--no-overlay".to_string());
    }

    let mut child = match Command::new(&bin)
        .args(&args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(err) => {
            let msg = format!("Failed starting engine ({}): {err}", bin.display());
            let _ = app.emit(
                "engine:log",
                EngineLogPayload {
                    stream: "stderr".into(),
                    line: msg.clone(),
                },
            );
            return SimpleResult {
                ok: false,
                error: Some(msg),
            };
        }
    };

    let stdin = child.stdin.take();
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();

    if let Ok(mut guard) = engine_arc.lock() {
        guard.child = Some(child);
        guard.stdin = stdin;
    }

    let _ = app.emit("engine:state", EngineStatePayload { running: true });

    if let Some(out) = stdout {
        let app_out = app.clone();
        let eng_out = Arc::clone(&engine_arc);
        std::thread::spawn(move || {
            for line in BufReader::new(out).lines().map_while(Result::ok) {
                let clean = line.trim().to_string();
                if !clean.is_empty() {
                    let _ = app_out.emit(
                        "engine:log",
                        EngineLogPayload {
                            stream: "stdout".into(),
                            line: clean,
                        },
                    );
                }
            }
            if let Ok(mut guard) = eng_out.lock() {
                if let Some(mut c) = guard.child.take() {
                    let _ = c.wait();
                }
                guard.stdin = None;
            }
            let _ = app_out.emit("engine:state", EngineStatePayload { running: false });
        });
    }

    if let Some(err) = stderr {
        let app_err = app.clone();
        std::thread::spawn(move || {
            for line in BufReader::new(err).lines().map_while(Result::ok) {
                let clean = line.trim().to_string();
                if !clean.is_empty() {
                    let _ = app_err.emit(
                        "engine:log",
                        EngineLogPayload {
                            stream: "stderr".into(),
                            line: clean,
                        },
                    );
                }
            }
        });
    }

    SimpleResult {
        ok: true,
        error: None,
    }
}

#[tauri::command]
fn engine_stop(app: AppHandle, state: State<'_, AppState>) -> SimpleResult {
    kill_engine(&state.engine);
    let _ = app.emit("engine:state", EngineStatePayload { running: false });
    SimpleResult {
        ok: true,
        error: None,
    }
}

#[tauri::command]
fn engine_status(state: State<'_, AppState>) -> EngineStatus {
    let running = state
        .engine
        .lock()
        .map(|g| g.child.is_some())
        .unwrap_or(false);
    EngineStatus {
        running,
        binary: core::resolve_engine_binary().to_string_lossy().to_string(),
    }
}

#[tauri::command]
fn engine_send_text(state: State<'_, AppState>, text: String) -> SimpleResult {
    let clean = text.replace(['\r', '\n'], " ").trim().to_string();
    if clean.is_empty() {
        return SimpleResult {
            ok: false,
            error: Some("Empty text".into()),
        };
    }
    if let Ok(mut guard) = state.engine.lock() {
        if let Some(stdin) = guard.stdin.as_mut() {
            if writeln!(stdin, "{clean}").is_ok() && stdin.flush().is_ok() {
                return SimpleResult {
                    ok: true,
                    error: None,
                };
            }
        }
    }
    SimpleResult {
        ok: false,
        error: Some("Session not running".into()),
    }
}

#[tauri::command]
fn system_doctor() -> CmdResult {
    let bin = core::resolve_engine_binary();
    core::exec_binary(&bin, &["doctor"])
}

#[tauri::command]
fn system_setup() -> CmdResult {
    let bin = core::resolve_engine_binary();
    core::exec_binary(&bin, &["setup"])
}

#[tauri::command]
fn system_reset_portal() -> CmdResult {
    let bin = core::resolve_engine_binary();
    core::exec_binary(&bin, &["reset-portal"])
}

#[tauri::command]
fn hex_status() -> CmdResult {
    let bin = core::resolve_engine_binary();
    core::exec_binary(&bin, &["hex-status"])
}

#[tauri::command]
fn hex_start() -> CmdResult {
    let target = dirs::home_dir()
        .map(|h| h.join(".local").join("bin").join("hex"))
        .filter(|p| p.is_file())
        .unwrap_or_else(|| std::path::PathBuf::from("hex"));
    core::exec_binary(&target, &["start"])
}

#[tauri::command]
fn config_read() -> ConfigView {
    core::read_config_view()
}

#[tauri::command]
fn config_save(patch: ConfigPatch) -> Result<ConfigView, String> {
    core::save_config_patch(patch)
}

#[tauri::command]
fn triggers_list() -> Vec<serde_json::Value> {
    core::list_triggers()
}

#[tauri::command]
fn triggers_delete(id: String) -> Vec<serde_json::Value> {
    core::delete_trigger(&id)
}

fn main() {
    let state = AppState::default();
    let cleanup_engine = Arc::clone(&state.engine);

    tauri::Builder::default()
        .manage(state)
        .invoke_handler(tauri::generate_handler![
            engine_start,
            engine_stop,
            engine_status,
            engine_send_text,
            system_doctor,
            system_setup,
            system_reset_portal,
            hex_status,
            hex_start,
            config_read,
            config_save,
            triggers_list,
            triggers_delete,
        ])
        .on_window_event(move |window, event| {
            if let tauri::WindowEvent::Destroyed = event {
                if window.label() == "main" {
                    kill_engine(&cleanup_engine);
                }
            }
        })
        .run(tauri::generate_context!())
        .expect("error while running Open Skydive Tauri v2 desktop app");
}
