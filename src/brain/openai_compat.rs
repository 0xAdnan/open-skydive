use crate::brain::BrainEvent;
use crate::brain::gemini_live::action_tool_name;
use crate::config::LocalBrainConfig;
use crate::safety::redact_secrets;
use anyhow::{Result, anyhow};
use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use reqwest::Client;
use serde_json::{Value, json};
use std::time::Duration;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// Fully local / OpenAI-compatible vision+tool-calling brain adapter.
/// Works 100% offline on GPU laptops with Ollama (`http://127.0.0.1:11434/v1`, e.g. `qwen3-vl:8b`),
/// vLLM, llama.cpp server, LM Studio — or remotely over HTTPS with OpenRouter / OpenAI.
enum LocalOutgoing {
    LatestFrame(Vec<u8>),
    UserTurn(String),
    ToolResponse {
        call_id: String,
        name: String,
        result: Value,
    },
    Close,
}

#[derive(Clone)]
pub struct LocalBrainHandle {
    tx: mpsc::Sender<LocalOutgoing>,
}

impl LocalBrainHandle {
    pub async fn update_frame(&self, jpeg: Vec<u8>) {
        let _ = self.tx.try_send(LocalOutgoing::LatestFrame(jpeg));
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

    let endpoint = format!("{}/chat/completions", cfg.base_url.trim_end_matches('/'));
    let model = cfg.model.clone();
    let api_key = cfg.resolve_api_key();

    info!(endpoint = %endpoint, model = %model, "Starting OpenAI-compatible / Local GPU VLM brain");

    let client = Client::builder()
        .timeout(Duration::from_secs(60))
        .build()?;

    let mut sys = format!(
        "You are Open Skydive, a fast local Linux desktop co-pilot watching the user's {screen_width}x{screen_height} desktop.\n\
        Every image has a faint cyan 0..1000 coordinate ruler grid (lines every 100 units, labeled along top X and left Y edges). Read exact (x, y) coordinates from the ruler before clicking.\n\
        Use `launch_app`, `close_app`, `list_windows`, `focus_window`, `close_window`, `minimize_window`, `open_folder`, `open_url`, `volume_change`, `volume_mute`, `add_trigger`, `click`, `type_text`, `press_key`, `scroll`, `annotate_circle`, `annotate_box`, `annotate_note`, `clear_annotations`.\n\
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
        let mut latest_jpeg: Option<Vec<u8>> = None;
        let mut history: Vec<Value> = vec![json!({ "role": "system", "content": sys })];
        let mut pending_tool_calls: usize = 0;

        while let Some(msg) = out_rx.recv().await {
            match msg {
                LocalOutgoing::LatestFrame(jpeg) => {
                    latest_jpeg = Some(jpeg);
                }
                LocalOutgoing::Close => break,
                LocalOutgoing::UserTurn(text) => {
                    let content = if let Some(ref jpeg) = latest_jpeg {
                        json!([
                            { "type": "text", "text": text },
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": format!("data:image/jpeg;base64,{}", B64.encode(jpeg))
                                }
                            }
                        ])
                    } else {
                        json!(text)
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
                    )
                    .await;
                }
                LocalOutgoing::ToolResponse {
                    call_id,
                    name,
                    result,
                } => {
                    history.push(json!({
                        "role": "tool",
                        "tool_call_id": call_id,
                        "name": name,
                        "content": result.to_string(),
                    }));
                    pending_tool_calls = pending_tool_calls.saturating_sub(1);
                    if pending_tool_calls == 0 {
                        // Attach freshest frame as a follow-up observation if available
                        if let Some(ref jpeg) = latest_jpeg {
                            history.push(json!({
                                "role": "user",
                                "content": [
                                    { "type": "text", "text": "[Updated desktop frame after action. Continue if more steps are needed, otherwise summarize briefly.]" },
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
                        pending_tool_calls = run_completion_step(
                            &client,
                            &endpoint,
                            &model,
                            api_key.as_deref(),
                            &mut history,
                            &ev_tx,
                        )
                        .await;
                    }
                }
            }
        }
    });

    Ok((LocalBrainHandle { tx: out_tx }, ev_rx))
}

async fn run_completion_step(
    client: &Client,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    history: &mut Vec<Value>,
    ev_tx: &mpsc::Sender<BrainEvent>,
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
                Ok(action) => {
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

fn trim_history(history: &mut Vec<Value>, max_non_system: usize) {
    if history.len() > max_non_system + 1 {
        let excess = history.len() - (max_non_system + 1);
        history.drain(1..=excess);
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
}
