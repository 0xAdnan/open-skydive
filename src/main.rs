mod a11y;
mod apps;
mod brain;
mod capture;
mod config;
mod engine;
mod fastpath;
mod overlay;
mod portal;
mod safety;
mod stt_http;
mod stt_local;
mod triggers;
mod voice;

use anyhow::Result;
use clap::{Parser, Subcommand, ValueEnum};
use config::{ActionSpeed, BrainProvider, Config, VoiceSource};
use overlay::{Annotation, HudMood, OverlayCmd, OverlayUiEvent};
use std::time::Duration;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    name = "open-skydive",
    version,
    about = "Open-source real-time voice + live-video AI computer-use assistant for Linux (with Hex integration)"
)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Start a live Open Skydive desktop session (Portal ScreenCast + RemoteDesktop + Gemini Live or Local GPU VLM + Earlybird/Hex/Mic + Frosted HUD)
    Run {
        /// Brain provider: gemini (cloud live WebSocket) or local (Ollama/vLLM OpenAI-compatible VLM)
        #[arg(long, value_enum)]
        provider: Option<ProviderArg>,
        /// Override model ID (e.g. gemini-4-live or qwen3-vl:8b for local Ollama/vLLM)
        #[arg(long)]
        model: Option<String>,
        /// Override local/OpenAI-compatible base URL (e.g. http://127.0.0.1:11434/v1)
        #[arg(long)]
        base_url: Option<String>,
        /// Cursor and typing speed preset
        #[arg(long, value_enum)]
        speed: Option<SpeedArg>,
        /// Voice input source
        #[arg(long, value_enum)]
        voice: Option<VoiceArg>,
        /// Override Whisper.cpp HTTP `/inference` URL (used with `--voice whisper`)
        #[arg(long)]
        whisper_url: Option<String>,
        /// Disable the floating top-center HUD pill and transparent overlay canvas
        #[arg(long)]
        no_overlay: bool,
        /// Play Gemini's spoken audio replies out loud via PipeWire/PulseAudio
        #[arg(long)]
        speak: bool,
    },
    /// Verify Linux Wayland/X11 portals, PipeWire/GStreamer, microphone, Hex local API, overlay display, and API key
    Doctor,
    /// Preview the floating Skydive command pill and click-through desktop annotations without an API key
    OverlayDemo {
        /// Duration in seconds before auto-closing (0 = stay open until STOP or Esc×2)
        #[arg(long, default_value_t = 0)]
        seconds: u64,
    },
    /// Check connection status to Anomaly/OpenCode Hex local streaming STT API
    HexStatus,
    /// Clear the saved XDG RemoteDesktop restore token so the system permission dialog appears again
    ResetPortal,
    /// One-command Linux desktop setup (enables accessibility, installs GNOME Window Bridge extension & app launcher)
    Setup,
    /// Pre-download the embedded CPU-native Sherpa-ONNX streaming speech model (~25 MB, zero GPU needed)
    DownloadStt,
    /// Manage ~/.config/open-skydive/config.toml
    Config {
        #[command(subcommand)]
        action: ConfigAction,
    },
}

#[derive(Subcommand)]
enum ConfigAction {
    /// Write a documented default config.toml with owner-only (0600) permissions
    Init {
        #[arg(long)]
        force: bool,
    },
    /// Print the active config file path
    Path,
}

#[derive(Clone, Copy, ValueEnum)]
enum SpeedArg {
    Deliberate,
    Balanced,
    Fast,
}

impl From<SpeedArg> for ActionSpeed {
    fn from(v: SpeedArg) -> Self {
        match v {
            SpeedArg::Deliberate => ActionSpeed::Deliberate,
            SpeedArg::Balanced => ActionSpeed::Balanced,
            SpeedArg::Fast => ActionSpeed::Fast,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum ProviderArg {
    Gemini,
    Local,
}

impl From<ProviderArg> for BrainProvider {
    fn from(v: ProviderArg) -> Self {
        match v {
            ProviderArg::Gemini => BrainProvider::Gemini,
            ProviderArg::Local => BrainProvider::Local,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum VoiceArg {
    Whisper,
    Sherpa,
    Auto,
    Earlybird,
    Hex,
    DirectMic,
    Disabled,
}

impl From<VoiceArg> for VoiceSource {
    fn from(v: VoiceArg) -> Self {
        match v {
            VoiceArg::Whisper => VoiceSource::Whisper,
            VoiceArg::Sherpa => VoiceSource::Sherpa,
            VoiceArg::Auto => VoiceSource::Auto,
            VoiceArg::Earlybird => VoiceSource::Earlybird,
            VoiceArg::Hex => VoiceSource::Hex,
            VoiceArg::DirectMic => VoiceSource::DirectMic,
            VoiceArg::Disabled => VoiceSource::Disabled,
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    // Install aws-lc-rs crypto provider for rustls before any TLS connections
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();

    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    tracing_subscriber::fmt().with_env_filter(filter).init();

    let cli = Cli::parse();

    match cli.command {
        Commands::Run {
            provider,
            model,
            base_url,
            speed,
            voice,
            whisper_url,
            no_overlay,
            speak,
        } => {
            let mut cfg = Config::load()?;
            if let Some(p) = provider {
                cfg.provider = p.into();
            }
            if let Some(m) = model {
                match cfg.provider {
                    BrainProvider::Gemini => cfg.gemini.model = m,
                    BrainProvider::Local => cfg.local_brain.model = m,
                }
            }
            if let Some(u) = base_url {
                cfg.local_brain.base_url = u;
            }
            if let Some(s) = speed {
                cfg.action_speed = s.into();
            }
            if let Some(v) = voice {
                cfg.voice_source = v.into();
            }
            if let Some(wu) = whisper_url {
                cfg.whisper_url = wu;
            }
            if no_overlay {
                cfg.overlay.enabled = false;
            }
            if speak {
                cfg.gemini.play_audio_replies = true;
            }
            engine::run_session(cfg).await?;
        }
        Commands::Doctor => {
            run_doctor().await?;
        }
        Commands::OverlayDemo { seconds } => {
            run_overlay_demo(seconds).await?;
        }
        Commands::HexStatus => {
            let status = voice::detect_hex_status().await;
            println!("Discovery path : {}", status.discovery_path.display());
            println!("Hex running    : {}", status.running);
            println!("Live /streams  : {}", status.streams_supported);
            println!("Details        : {}", status.detail);
        }
        Commands::ResetPortal => {
            portal::clear_restore_token();
            println!("Cleared saved XDG portal restore token.");
        }
        Commands::Setup => {
            run_setup()?;
        }
        Commands::DownloadStt => {
            let paths = stt_local::ensure_model_downloaded().await?;
            let _rec = stt_local::build_recognizer(&paths)?;
            println!(
                "Sherpa-ONNX local CPU streaming model verified and ready at {}",
                paths.dir.display()
            );
        }
        Commands::Config { action } => match action {
            ConfigAction::Init { force } => {
                let path = Config::write_default(force)?;
                println!("Wrote config (mode 0600): {}", path.display());
            }
            ConfigAction::Path => {
                println!("{}", Config::config_path()?.display());
            }
        },
    }

    Ok(())
}

fn run_setup() -> Result<()> {
    const EXT_METADATA: &str =
        include_str!("../packaging/gnome-extension/open-skydive@open-skydive.org/metadata.json");
    const EXT_JS: &str =
        include_str!("../packaging/gnome-extension/open-skydive@open-skydive.org/extension.js");
    const DESKTOP_ENTRY: &str = include_str!("../packaging/open-skydive.desktop");

    let cfg_path = Config::write_default(false)?;
    println!("[1/4] Config ready (0600): {}", cfg_path.display());

    // Enable GNOME toolkit accessibility (needed for AT-SPI semantic inspection)
    if voice::which_exists("gsettings") {
        let _ = std::process::Command::new("gsettings")
            .args([
                "set",
                "org.gnome.desktop.interface",
                "toolkit-accessibility",
                "true",
            ])
            .status();
        println!("[2/4] Enabled GNOME toolkit-accessibility");
    }

    // Install GNOME Shell window bridge extension (exact list/focus/close/minimize per window)
    if let Some(data_dir) = dirs::data_local_dir() {
        let ext_dir = data_dir
            .join("gnome-shell")
            .join("extensions")
            .join("open-skydive@open-skydive.org");
        std::fs::create_dir_all(&ext_dir)?;
        std::fs::write(ext_dir.join("metadata.json"), EXT_METADATA)?;
        std::fs::write(ext_dir.join("extension.js"), EXT_JS)?;
        if voice::which_exists("gnome-extensions") {
            let _ = std::process::Command::new("gnome-extensions")
                .args(["enable", "open-skydive@open-skydive.org"])
                .status();
        }
        println!("[3/4] Installed GNOME Window Bridge extension at {}", ext_dir.display());
        println!("      (Log out and back in once on Wayland for GNOME Shell to activate the extension)");

        // Install desktop launcher entry so Open Skydive appears in Applications
        let apps_dir = data_dir.join("applications");
        std::fs::create_dir_all(&apps_dir)?;
        let desktop_path = apps_dir.join("open-skydive.desktop");
        std::fs::write(&desktop_path, DESKTOP_ENTRY)?;
        println!("[4/4] Installed desktop launcher at {}", desktop_path.display());
    }

    println!("\nSetup complete! Run `open-skydive run --speak` to launch.");
    Ok(())
}

async fn run_doctor() -> Result<()> {
    let cfg = Config::load()?;
    println!("Open Skydive — System Doctor\n");

    let session_type = std::env::var("XDG_SESSION_TYPE").unwrap_or_else(|_| "unknown".into());
    let desktop = std::env::var("XDG_CURRENT_DESKTOP").unwrap_or_else(|_| "unknown".into());
    let wayland = std::env::var("WAYLAND_DISPLAY").unwrap_or_else(|_| "(unset)".into());
    let x11 = std::env::var("DISPLAY").unwrap_or_else(|_| "(unset)".into());

    println!("[Desktop]   session={session_type}  desktop={desktop}");
    println!("[Displays]  WAYLAND_DISPLAY={wayland}  DISPLAY={x11}");

    // Check XDG Portal reachability
    match ashpd::desktop::remote_desktop::RemoteDesktop::new().await {
        Ok(rd) => println!("[Portal]    OK — org.freedesktop.portal.RemoteDesktop v{}", rd.version()),
        Err(e) => println!("[Portal]    MISSING — RemoteDesktop portal unavailable ({e})"),
    }

    // Check GStreamer + pipewiresrc
    let gst_ok = voice::which_exists("gst-launch-1.0");
    println!(
        "[Capture]   {} — gst-launch-1.0 (PipeWire live video)",
        if gst_ok { "OK" } else { "MISSING (install gstreamer1.0-tools gstreamer1.0-pipewire)" }
    );

    // Check mic tools
    let mic_tool = if voice::which_exists("pw-record") {
        "OK — pw-record (PipeWire native 16kHz PCM)"
    } else if voice::which_exists("parec") {
        "OK — parec (PulseAudio compat 16kHz PCM)"
    } else {
        "MISSING — install pipewire-audio-client-libraries or pulseaudio-utils"
    };
    println!("[Mic]       {mic_tool}");

    // Check Hex local streaming STT
    let hex_st = voice::detect_hex_status().await;
    println!(
        "[Hex STT]   {} — {}",
        if hex_st.streams_supported { "OK" } else { "OPTIONAL" },
        hex_st.detail
    );

    // Check Gemini API key (never print key value!)
    let key_present = cfg.resolve_gemini_api_key().is_some();
    println!(
        "[API Key]   {} — {}",
        if key_present { "OK" } else { "NOT SET" },
        if key_present {
            "GEMINI_API_KEY configured (redacted)"
        } else {
            "Set GEMINI_API_KEY in environment before running `open-skydive run`"
        }
    );

    if let Some(perm_warn) = cfg.check_config_permissions() {
        println!("[Security]  WARNING — {perm_warn}");
    } else {
        println!("[Security]  OK — config permissions clean");
    }

    println!("\nConfig path : {}", Config::config_path()?.display());
    println!("Portal token: {}", Config::portal_token_path()?.display());
    Ok(())
}

async fn run_overlay_demo(seconds: u64) -> Result<()> {
    let cfg = Config::load()?;
    let (ov, mut ui_rx) = overlay::spawn_overlay(cfg.overlay)?;

    ov.set_status(
        HudMood::Listening,
        "Demo mode — click pill to type, MIC previews safety gate, STOP / Esc×2 exits",
    );
    ov.emit_click_ripple(240.0, 260.0, true);
    ov.add_annotation(Annotation::Circle {
        x: 240.0,
        y: 260.0,
        radius: 34.0,
        label: Some("Click-through circle (apps underneath still receive clicks)".to_string()),
    });
    ov.add_annotation(Annotation::Arrow {
        from_x: 520.0,
        from_y: 420.0,
        to_x: 340.0,
        to_y: 295.0,
        label: Some("Guided pointer".to_string()),
    });
    ov.add_annotation(Annotation::Box {
        x: 560.0,
        y: 520.0,
        width: 240.0,
        height: 110.0,
        label: Some("Highlighted UI region".to_string()),
    });
    ov.add_annotation(Annotation::Note {
        x: 120.0,
        y: 720.0,
        text: "Open Skydive — Pure-Rust transparent Linux overlay".to_string(),
    });

    println!("Overlay demo active! Press STOP, Esc×2, or Ctrl+C to exit.");

    let sleep_fut = async {
        if seconds > 0 {
            tokio::time::sleep(Duration::from_secs(seconds)).await;
        } else {
            std::future::pending::<()>().await;
        }
    };
    tokio::pin!(sleep_fut);
    let mut sigint = std::pin::pin!(tokio::signal::ctrl_c());

    loop {
        tokio::select! {
            _ = &mut sleep_fut => break,
            _ = &mut sigint => break,
            ev = ui_rx.recv() => {
                match ev {
                    Some(OverlayUiEvent::StopClicked)
                    | Some(OverlayUiEvent::DoubleEscape)
                    | Some(OverlayUiEvent::Closed)
                    | None => break,
                    Some(OverlayUiEvent::SubmitText(t)) => {
                        println!("Pill input submitted: {t}");
                        ov.set_status(HudMood::Listening, format!("Received: {t}"));
                    }
                    Some(OverlayUiEvent::ToggleMute) => {
                        ov.send(OverlayCmd::ShowConfirm {
                            prompt: "Demo safety gate: Send email to team@example.com?".to_string(),
                        });
                    }
                    Some(OverlayUiEvent::ConfirmDecision(ok)) => {
                        ov.send(OverlayCmd::HideConfirm);
                        ov.set_status(
                            HudMood::Listening,
                            if ok { "Allowed!" } else { "Denied!" },
                        );
                    }
                    _ => {}
                }
            }
        }
    }

    ov.send(OverlayCmd::Quit);
    Ok(())
}
