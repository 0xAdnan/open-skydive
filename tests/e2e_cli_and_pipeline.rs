use open_skydive::apps::AppCatalog;
use open_skydive::brain::http_vlm::connect_http_vlm;
use open_skydive::brain::{BrainEvent, DesktopAction};
use open_skydive::config::LocalBrainConfig;
use open_skydive::fastpath::{FastPathRouter, sanitize_spoken_input};
use open_skydive::safety::SafetyGuard;
use open_skydive::stt_http::{clean_whisper_transcript, encode_wav_16k_mono};
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt;
use std::process::Command;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpListener;

/// Read one full HTTP/1.1 request (headers + Content-Length body) from a loopback socket.
async fn read_http_request(stream: &mut tokio::net::TcpStream) -> (String, Vec<u8>) {
    let mut buf = Vec::with_capacity(64 * 1024);
    let mut tmp = [0u8; 8192];
    let header_end;
    loop {
        let n = stream.read(&mut tmp).await.expect("read header");
        assert!(n > 0, "unexpected EOF reading headers");
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            header_end = pos + 4;
            break;
        }
    }
    let headers = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let content_len = headers
        .lines()
        .find_map(|l| {
            let lower = l.to_ascii_lowercase();
            lower
                .strip_prefix("content-length:")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);

    while buf.len() < header_end + content_len {
        let n = stream.read(&mut tmp).await.expect("read body");
        if n == 0 {
            break;
        }
        buf.extend_from_slice(&tmp[..n]);
    }
    let body = buf[header_end..header_end + content_len].to_vec();
    (headers, body)
}

async fn write_json_response(stream: &mut tokio::net::TcpStream, body: &Value) {
    let payload = body.to_string();
    let resp = format!(
        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    stream.write_all(resp.as_bytes()).await.unwrap();
    let _ = stream.shutdown().await;
}

fn make_test_jpeg(w: u32, h: u32) -> (Vec<u8>, Arc<Vec<u8>>) {
    let rgb = vec![60u8; (w as usize) * (h as usize) * 3];
    let mut jpeg = Vec::new();
    image::codecs::jpeg::JpegEncoder::new_with_quality(&mut jpeg, 80)
        .encode(&rgb, w, h, image::ExtendedColorType::Rgb8)
        .unwrap();
    (jpeg, Arc::new(rgb))
}

#[test]
fn e2e_cli_subcommands_and_secure_config_init() {
    let bin = env!("CARGO_BIN_EXE_open-skydive");
    let unique = format!(
        "open-skydive-e2e-{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    );
    let tmp_root = std::env::temp_dir().join(unique);
    let cfg_home = tmp_root.join("config");
    let data_home = tmp_root.join("data");
    std::fs::create_dir_all(&cfg_home).unwrap();
    std::fs::create_dir_all(&data_home).unwrap();

    // 1. --help lists all expected flags including --base-url, --model, --voice, --whisper-url
    let help = Command::new(bin).args(["run", "--help"]).output().unwrap();
    assert!(help.status.success());
    let help_txt = String::from_utf8_lossy(&help.stdout);
    assert!(help_txt.contains("--base-url"));
    assert!(help_txt.contains("--model"));
    assert!(help_txt.contains("--voice"));
    assert!(help_txt.contains("--whisper-url"));

    // 2. config init writes valid 0600 TOML into isolated XDG_CONFIG_HOME
    let init = Command::new(bin)
        .args(["config", "init"])
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .unwrap();
    assert!(
        init.status.success(),
        "config init failed: {}",
        String::from_utf8_lossy(&init.stderr)
    );

    let cfg_file = cfg_home.join("open-skydive").join("config.toml");
    assert!(cfg_file.is_file(), "config.toml should exist");
    let mode = std::fs::metadata(&cfg_file).unwrap().permissions().mode() & 0o777;
    assert_eq!(mode, 0o600, "config.toml must be owner-only 0600");

    let raw = std::fs::read_to_string(&cfg_file).unwrap();
    let parsed: open_skydive::config::Config = toml::from_str(&raw).expect("valid config TOML");
    assert_eq!(parsed.whisper_url, "http://127.0.0.1:11436/inference");
    assert!(parsed.local_brain.zoom_refine);

    // 3. config path prints the exact isolated path
    let path_out = Command::new(bin)
        .args(["config", "path"])
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .unwrap();
    assert!(path_out.status.success());
    assert_eq!(
        String::from_utf8_lossy(&path_out.stdout).trim(),
        cfg_file.to_string_lossy()
    );

    // 4. doctor runs cleanly and checks desktop/capture/mic/security
    let doc = Command::new(bin)
        .args(["doctor"])
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .unwrap();
    assert!(doc.status.success());
    let doc_txt = String::from_utf8_lossy(&doc.stdout);
    assert!(doc_txt.contains("System Doctor"));
    assert!(doc_txt.contains("[Capture]"));
    assert!(doc_txt.contains("[Mic]"));
    assert!(doc_txt.contains("[Security]"));

    // 5. reset-portal succeeds even when no token exists
    let rp = Command::new(bin)
        .args(["reset-portal"])
        .env("XDG_CONFIG_HOME", &cfg_home)
        .env("XDG_DATA_HOME", &data_home)
        .output()
        .unwrap();
    assert!(rp.status.success());

    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[tokio::test]
async fn e2e_http_vlm_zoom_refine_wider_fallback_and_magenta_crosshair() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_count = Arc::new(AtomicUsize::new(0));
    let req_count_srv = Arc::clone(&req_count);

    // Mock HTTP VLM server exercising:
    // Req 1 (Pass 1): returns rough click(x=200, y=50, description="red close X button")
    // Req 2 (Pass 2a tight crop): returns {"found": false} to trigger wider 42%x48% fallback!
    // Req 3 (Pass 2b wide crop): returns {"x": 250, "y": 100}
    // Req 4 (Follow-up after click): verifies magenta '+' crosshair note + image, replies "Done"
    tokio::spawn(async move {
        for expected_step in 1..=4 {
            let (mut stream, _) = listener.accept().await.unwrap();
            let (_headers, body_bytes) = read_http_request(&mut stream).await;
            let body: Value = serde_json::from_slice(&body_bytes).unwrap();
            let step = req_count_srv.fetch_add(1, Ordering::SeqCst) + 1;
            assert_eq!(step, expected_step);

            let resp = match step {
                1 => {
                    // Verify tools include double_click, open_file, show_desktop, add_trigger
                    let tools = body["tools"].as_array().expect("tools array");
                    let names: Vec<&str> = tools
                        .iter()
                        .filter_map(|t| t["function"]["name"].as_str())
                        .collect();
                    assert!(names.contains(&"double_click"));
                    assert!(names.contains(&"open_file"));
                    assert!(names.contains(&"show_desktop"));
                    assert!(names.contains(&"add_trigger"));
                    json!({
                        "choices": [{
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [{
                                    "id": "call_click_1",
                                    "type": "function",
                                    "function": {
                                        "name": "click",
                                        "arguments": "{\"x\":200,\"y\":50,\"description\":\"red close X button\"}"
                                    }
                                }]
                            }
                        }]
                    })
                }
                2 => {
                    // Tight crop must allow {"found": false}
                    let txt = body["messages"][0]["content"][0]["text"].as_str().unwrap();
                    assert!(txt.contains("found"));
                    json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "{\"found\":false}" }
                        }]
                    })
                }
                3 => {
                    // Wider crop fallback
                    let txt = body["messages"][0]["content"][0]["text"].as_str().unwrap();
                    assert!(txt.contains("wider zoomed crop"));
                    json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "{\"x\":250,\"y\":100}" }
                        }]
                    })
                }
                4 => {
                    // Post-click follow-up observation must mention the magenta '+' marker
                    let msgs = body["messages"].as_array().unwrap();
                    let last = msgs.last().unwrap();
                    let obs_txt = last["content"][0]["text"].as_str().unwrap();
                    assert!(
                        obs_txt.contains("magenta '+'"),
                        "expected magenta '+' note in follow-up: {obs_txt}"
                    );
                    json!({
                        "choices": [{
                            "message": { "role": "assistant", "content": "Closed the tab." }
                        }]
                    })
                }
                _ => unreachable!(),
            };
            write_json_response(&mut stream, &resp).await;
        }
    });

    let cfg = LocalBrainConfig {
        base_url: format!("http://{addr}/v1"),
        model: "test-vlm".to_string(),
        api_key: None,
        zoom_refine: true,
    };
    let (handle, mut rx) =
        connect_http_vlm(cfg, String::new(), String::new(), 1920, 1080).unwrap();

    // Expect Ready
    assert!(matches!(rx.recv().await, Some(BrainEvent::Ready)));

    let (jpeg1, rgb1) = make_test_jpeg(1280, 720);
    handle.update_frame(jpeg1, rgb1, 1280, 720).await;
    handle.send_user_turn("Close the YouTube tab".to_string()).await.unwrap();

    // Expect refined ToolCall (NOT raw 200, 50 — shifted by wide crop x=250, y=100!)
    let ev = tokio::time::timeout(Duration::from_secs(5), rx.recv())
        .await
        .unwrap()
        .unwrap();
    let call_id = match ev {
        BrainEvent::ToolCall {
            call_id,
            action: DesktopAction::Click { x, y, .. },
        } => {
            assert!(
                (x - 200.0).abs() > 10.0,
                "expected x to be refined away from rough 200.0, got {x}"
            );
            assert!(y >= 0.0 && y <= 1000.0);
            call_id
        }
        other => panic!("expected refined Click ToolCall, got {other:?}"),
    };

    // Push a fresh post-click frame and send tool response
    let (jpeg2, rgb2) = make_test_jpeg(1280, 720);
    handle.update_frame(jpeg2, rgb2, 1280, 720).await;
    handle
        .send_tool_response(
            call_id,
            "click".to_string(),
            json!({"ok": true, "detail": "clicked red close X button at (200, 50)"}),
        )
        .await
        .unwrap();

    let mut saw_reply = false;
    let mut saw_complete = false;
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(5), rx.recv()).await {
        match ev {
            BrainEvent::TextDelta(t) if t.contains("Closed the tab") => saw_reply = true,
            BrainEvent::TurnComplete => {
                saw_complete = true;
                break;
            }
            _ => {}
        }
    }
    assert!(saw_reply, "expected follow-up text reply");
    assert!(saw_complete, "expected TurnComplete");
    assert_eq!(req_count.load(Ordering::SeqCst), 4);
    handle.close().await;
}

#[tokio::test]
async fn e2e_http_vlm_one_shot_action_skips_wasteful_second_roundtrip() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let req_count = Arc::new(AtomicUsize::new(0));
    let req_count_srv = Arc::clone(&req_count);

    tokio::spawn(async move {
        if let Ok((mut stream, _)) = listener.accept().await {
            let _ = read_http_request(&mut stream).await;
            req_count_srv.fetch_add(1, Ordering::SeqCst);
            let resp = json!({
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "Opening demo video.",
                        "tool_calls": [{
                            "id": "call_open_1",
                            "type": "function",
                            "function": {
                                "name": "open_file",
                                "arguments": "{\"path\":\"Desktop/demo.mp4\"}"
                            }
                        }]
                    }
                }]
            });
            write_json_response(&mut stream, &resp).await;
        }
    });

    let cfg = LocalBrainConfig {
        base_url: format!("http://{addr}/v1"),
        model: "test-vlm".to_string(),
        api_key: None,
        zoom_refine: true,
    };
    let (handle, mut rx) =
        connect_http_vlm(cfg, String::new(), String::new(), 1920, 1080).unwrap();
    assert!(matches!(rx.recv().await, Some(BrainEvent::Ready)));

    let (jpeg, rgb) = make_test_jpeg(640, 360);
    handle.update_frame(jpeg, rgb, 640, 360).await;
    handle.send_user_turn("Play demo.mp4".to_string()).await.unwrap();

    let mut call_id = String::new();
    while let Ok(Some(ev)) = tokio::time::timeout(Duration::from_secs(3), rx.recv()).await {
        if let BrainEvent::ToolCall {
            call_id: cid,
            action: DesktopAction::OpenFile { path },
        } = ev
        {
            assert_eq!(path, "Desktop/demo.mp4");
            call_id = cid;
            break;
        }
    }
    assert!(!call_id.is_empty());

    handle
        .send_tool_response(call_id, "open_file".to_string(), json!({"ok": true}))
        .await
        .unwrap();

    let done = tokio::time::timeout(Duration::from_secs(2), rx.recv())
        .await
        .unwrap();
    assert!(matches!(done, Some(BrainEvent::TurnComplete)));
    assert_eq!(
        req_count.load(Ordering::SeqCst),
        1,
        "one-shot open_file must complete in exactly 1 VLM request"
    );
    handle.close().await;
}

#[tokio::test]
async fn e2e_whisper_http_server_upload_and_noise_filtering() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        for reply in [
            r#"{"text":" [BLANK_AUDIO] \n"}"#,
            r#"{"text":" Um, hey, like, close this tab please.\n"}"#,
        ] {
            let (mut stream, _) = listener.accept().await.unwrap();
            let (headers, body) = read_http_request(&mut stream).await;
            assert!(headers.to_ascii_lowercase().contains("multipart/form-data"));
            assert!(
                body.windows(4).any(|w| w == b"RIFF") && body.windows(4).any(|w| w == b"WAVE"),
                "multipart body must contain valid WAV audio"
            );
            let val: Value = serde_json::from_str(reply).unwrap();
            write_json_response(&mut stream, &val).await;
        }
    });

    let client = reqwest::Client::new();
    let wav = encode_wav_16k_mono(&vec![0u8; 3200]);
    let url = format!("http://{addr}/inference");
    let make_body = || {
        let mut b = Vec::new();
        b.extend_from_slice(
            b"----E2E\r\nContent-Disposition: form-data; name=\"file\"; filename=\"a.wav\"\r\nContent-Type: audio/wav\r\n\r\n",
        );
        b.extend_from_slice(&wav);
        b.extend_from_slice(b"\r\n----E2E--\r\n");
        b
    };

    // 1. Blank audio filtered out
    let r1: Value = client
        .post(&url)
        .header("Content-Type", "multipart/form-data; boundary=--E2E")
        .body(make_body())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    assert_eq!(clean_whisper_transcript(r1["text"].as_str().unwrap()), None);

    // 2. Noisy command cleaned -> hits <20ms local fast-path (Ctrl+W)!
    let r2: Value = client
        .post(&url)
        .header("Content-Type", "multipart/form-data; boundary=--E2E")
        .body(make_body())
        .send()
        .await
        .unwrap()
        .json()
        .await
        .unwrap();
    let cleaned_whisper = clean_whisper_transcript(r2["text"].as_str().unwrap()).unwrap();
    let sanitized = sanitize_spoken_input(&cleaned_whisper).unwrap();
    assert_eq!(sanitized, "close this tab please.");

    let apps = AppCatalog::scan();
    let mut fp = FastPathRouter::new();
    let t0 = Instant::now();
    let act = fp.match_speculative(&sanitized, &apps);
    assert!(t0.elapsed() < Duration::from_millis(5));
    assert!(matches!(
        act,
        Some((_, DesktopAction::PressKey { ref keys, .. })) if keys == "ctrl+w"
    ));
}

#[test]
fn e2e_filler_filtering_and_fastpath_throughput_sla() {
    let apps = AppCatalog::scan();
    let mut fp = FastPathRouter::new();
    let mut guard = SafetyGuard::new(Default::default(), Default::default());

    let chatter = [
        "um",
        "uh huh",
        "hmm...",
        "okay",
        "yeah alright",
        "never mind",
        "wait a second",
        "so yeah",
    ];
    for phrase in chatter {
        assert_eq!(
            sanitize_spoken_input(phrase),
            None,
            "chatter '{phrase}' must be dropped before reaching VLM"
        );
    }

    let t0 = Instant::now();
    for _ in 0..500 {
        fp.reset_utterance();
        let clean = sanitize_spoken_input("um hey basically uh open Brave please").unwrap();
        let (_, action) = fp.match_speculative(&clean, &apps).expect("fast-path hit");
        assert!(matches!(
            guard.check_action(&action),
            open_skydive::safety::SafetyVerdict::Allow
        ));
    }
    let elapsed_ms = t0.elapsed().as_millis();
    assert!(
        elapsed_ms < 250,
        "500 sanitize + fastpath + safety cycles took {elapsed_ms}ms (expected <250ms)"
    );
}
