use crate::config::OverlayConfig;
use anyhow::{Context, Result, anyhow};
use fontdue::{Font, FontSettings};
use std::f32::consts::TAU;
use std::fs;
use std::sync::mpsc as std_mpsc;
use std::thread;
use std::time::{Duration, Instant};
use tiny_skia::{
    Color, FillRule, LineCap, LineJoin, Paint, PathBuilder, Pixmap, Rect, Stroke, Transform,
};
use tokio::sync::mpsc as tokio_mpsc;
use tracing::{debug, info, warn};
use x11rb::connection::Connection;
use x11rb::protocol::Event;
use x11rb::protocol::shape::{self, ConnectionExt as ShapeExt};
use x11rb::protocol::xproto::*;
use x11rb::rust_connection::RustConnection;
use x11rb::wrapper::ConnectionExt as WrapperExt;

const MAX_ANNOTATIONS: usize = 32;
const MAX_RIPPLES: usize = 16;
const PILL_WIDTH: u16 = 540;
const PILL_HEIGHT_NORMAL: u16 = 64;
const PILL_HEIGHT_CONFIRM: u16 = 124;

#[derive(Debug, Clone)]
pub enum Annotation {
    Circle {
        x: f32,
        y: f32,
        radius: f32,
        label: Option<String>,
    },
    Arrow {
        from_x: f32,
        from_y: f32,
        to_x: f32,
        to_y: f32,
        label: Option<String>,
    },
    Box {
        x: f32,
        y: f32,
        width: f32,
        height: f32,
        label: Option<String>,
    },
    Note {
        x: f32,
        y: f32,
        text: String,
    },
}

#[derive(Debug, Clone)]
struct TimedAnnotation {
    kind: Annotation,
    created_at: Instant,
}

#[derive(Debug, Clone)]
struct ClickRipple {
    x: f32,
    y: f32,
    double: bool,
    created_at: Instant,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HudMood {
    Idle,
    Listening,
    Acting,
    Confirm,
    Paused,
}

#[derive(Debug, Clone)]
pub enum OverlayCmd {
    SetStatus { mood: HudMood, text: String },
    SetTranscriptPreview(String),
    SetMicLevel(f32),
    SetMuted(bool),
    AddAnnotation(Annotation),
    ClickRipple { x: f32, y: f32, double: bool },
    ClearAnnotations,
    ShowConfirm { prompt: String },
    HideConfirm,
    Quit,
}

#[allow(dead_code)]
#[derive(Debug, Clone)]
pub enum OverlayUiEvent {
    SubmitText(String),
    ToggleMute,
    StopClicked,
    QuitClicked,
    ClearClicked,
    ConfirmDecision(bool),
    DoubleEscape,
    PointerMoved { x: i16, y: i16 },
    Closed,
}

#[derive(Clone)]
pub struct OverlayHandle {
    tx: std_mpsc::Sender<OverlayCmd>,
}

impl OverlayHandle {
    pub fn send(&self, cmd: OverlayCmd) {
        let _ = self.tx.send(cmd);
    }

    pub fn set_status(&self, mood: HudMood, text: impl Into<String>) {
        self.send(OverlayCmd::SetStatus {
            mood,
            text: text.into(),
        });
    }

    pub fn add_annotation(&self, ann: Annotation) {
        self.send(OverlayCmd::AddAnnotation(ann));
    }

    pub fn emit_click_ripple(&self, x: f32, y: f32, double: bool) {
        self.send(OverlayCmd::ClickRipple { x, y, double });
    }

    pub fn clear_annotations(&self) {
        self.send(OverlayCmd::ClearAnnotations);
    }
}

/// Spawn the pure-Rust 60 FPS X11/XWayland transparent click-through overlay canvas and
/// glassmorphic top-center Skydive command pill.
pub fn spawn_overlay(
    cfg: OverlayConfig,
) -> Result<(OverlayHandle, tokio_mpsc::UnboundedReceiver<OverlayUiEvent>)> {
    let (cmd_tx, cmd_rx) = std_mpsc::channel::<OverlayCmd>();
    let (ui_tx, ui_rx) = tokio_mpsc::unbounded_channel::<OverlayUiEvent>();
    let (init_tx, init_rx) = std_mpsc::sync_channel::<Result<()>>(1);

    thread::Builder::new()
        .name("open-skydive-overlay".to_string())
        .spawn(move || {
            if let Err(err) = run_overlay_loop(cfg, cmd_rx, ui_tx.clone(), init_tx) {
                warn!("Overlay thread exited: {err}");
            }
            let _ = ui_tx.send(OverlayUiEvent::Closed);
        })
        .context("Failed to spawn overlay thread")?;

    init_rx
        .recv()
        .context("Overlay thread terminated during initialization")??;

    Ok((OverlayHandle { tx: cmd_tx }, ui_rx))
}

struct Palette {
    accent: Color,
    bg: Color,
    text: Color,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HoverTarget {
    None,
    Pause,
    Quit,
    Allow,
    Deny,
}

fn parse_hex_color(hex: &str, fallback: (u8, u8, u8), alpha: u8) -> Color {
    let s = hex.trim().trim_start_matches('#');
    if s.len() == 6 {
        if let (Ok(r), Ok(g), Ok(b)) = (
            u8::from_str_radix(&s[0..2], 16),
            u8::from_str_radix(&s[2..4], 16),
            u8::from_str_radix(&s[4..6], 16),
        ) {
            return Color::from_rgba8(r, g, b, alpha);
        }
    }
    Color::from_rgba8(fallback.0, fallback.1, fallback.2, alpha)
}

fn load_system_font() -> Option<Font> {
    const CANDIDATES: &[&str] = &[
        "/usr/share/fonts/truetype/ubuntu/Ubuntu-R.ttf",
        "/usr/share/fonts/truetype/ubuntu/UbuntuSans-Regular.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
    ];
    for path in CANDIDATES {
        if let Ok(bytes) = fs::read(path) {
            if let Ok(font) = Font::from_bytes(bytes, FontSettings::default()) {
                debug!(path, "Loaded system font for overlay");
                return Some(font);
            }
        }
    }
    warn!("No system TTF font found; overlay will draw shapes without text");
    None
}

fn find_argb32_visual(screen: &Screen) -> Option<(u8, Visualid)> {
    for depth in &screen.allowed_depths {
        if depth.depth == 32 {
            for vis in &depth.visuals {
                if vis.class == VisualClass::TRUE_COLOR {
                    return Some((32, vis.visual_id));
                }
            }
        }
    }
    None
}

fn run_overlay_loop(
    cfg: OverlayConfig,
    cmd_rx: std_mpsc::Receiver<OverlayCmd>,
    ui_tx: tokio_mpsc::UnboundedSender<OverlayUiEvent>,
    init_tx: std_mpsc::SyncSender<Result<()>>,
) -> Result<()> {
    let (conn, screen_num) = match RustConnection::connect(None) {
        Ok(c) => c,
        Err(err) => {
            let e = anyhow!("Could not connect to X11/XWayland display (is DISPLAY set?): {err}");
            let _ = init_tx.send(Err(anyhow!("{e}")));
            return Err(e);
        }
    };

    let screen = &conn.setup().roots[screen_num];
    let root = screen.root;
    let screen_w = screen.width_in_pixels;
    let screen_h = screen.height_in_pixels;

    let (depth, visual_id) =
        find_argb32_visual(screen).unwrap_or((screen.root_depth, screen.root_visual));

    let colormap = conn.generate_id()?;
    conn.create_colormap(ColormapAlloc::NONE, colormap, root, visual_id)?;

    // 1. Full-screen transparent CLICK-THROUGH annotation & ripple canvas
    let canvas_win = conn.generate_id()?;
    let canvas_aux = CreateWindowAux::new()
        .background_pixel(0)
        .border_pixel(0)
        .colormap(colormap)
        .override_redirect(1)
        .event_mask(EventMask::EXPOSURE);
    conn.create_window(
        depth,
        canvas_win,
        root,
        0,
        0,
        screen_w,
        screen_h,
        0,
        WindowClass::INPUT_OUTPUT,
        visual_id,
        &canvas_aux,
    )?;

    let _ = conn.shape_rectangles(
        shape::SO::SET,
        shape::SK::INPUT,
        ClipOrdering::UNSORTED,
        canvas_win,
        0,
        0,
        &[],
    );

    // 2. Top-center Skydive floating orb + frosted glass text pill
    let pill_win = conn.generate_id()?;
    let pill_x = ((screen_w.saturating_sub(PILL_WIDTH)) / 2) as i16;
    let pill_y: i16 = 8;
    let pill_aux = CreateWindowAux::new()
        .background_pixel(0)
        .border_pixel(0)
        .colormap(colormap)
        .override_redirect(1)
        .event_mask(
            EventMask::EXPOSURE
                | EventMask::BUTTON_PRESS
                | EventMask::BUTTON_RELEASE
                | EventMask::POINTER_MOTION
                | EventMask::LEAVE_WINDOW
                | EventMask::KEY_PRESS,
        );
    conn.create_window(
        depth,
        pill_win,
        root,
        pill_x,
        pill_y,
        PILL_WIDTH,
        PILL_HEIGHT_NORMAL,
        0,
        WindowClass::INPUT_OUTPUT,
        visual_id,
        &pill_aux,
    )?;

    set_dock_above_atoms(&conn, canvas_win)?;
    set_dock_above_atoms(&conn, pill_win)?;

    let canvas_gc = conn.generate_id()?;
    conn.create_gc(canvas_gc, canvas_win, &CreateGCAux::new())?;
    let pill_gc = conn.generate_id()?;
    conn.create_gc(pill_gc, pill_win, &CreateGCAux::new())?;

    // Keep full-screen canvas_win UNMAPPED whenever there are no active annotations/ripples so
    // it can NEVER intercept mouse clicks on native Wayland apps.
    let mut canvas_mapped = false;
    conn.map_window(pill_win)?;
    conn.flush()?;

    let _ = init_tx.send(Ok(()));
    info!(
        screen_w,
        screen_h, depth, "Open Skydive 60 FPS overlay + floating command pill active"
    );

    let font = load_system_font();
    let palette = Palette {
        accent: parse_hex_color(&cfg.accent_hex, (56, 189, 248), 255),
        bg: parse_hex_color(&cfg.bg_hex, (15, 23, 42), 232),
        text: parse_hex_color(&cfg.text_hex, (248, 250, 252), 255),
    };

    let started_at = Instant::now();
    let mut annotations: Vec<TimedAnnotation> = Vec::new();
    let mut ripples: Vec<ClickRipple> = Vec::new();
    let mut mood = HudMood::Idle;
    let mut status_text = "Ready — speak or click pill to type".to_string();
    let mut input_text = String::new();
    let mut input_focused = false;
    let mut muted = false;
    let mut mic_level: f32 = 0.0;
    let mut confirm_prompt: Option<String> = None;
    let mut pill_h = PILL_HEIGHT_NORMAL;
    let mut pill_pos = (pill_x, pill_y);
    let mut dragging: Option<(i16, i16)> = None;
    let mut hover = HoverTarget::None;
    let mut last_escape: Option<Instant> = None;
    let mut last_pointer = (0i16, 0i16);
    let mut dirty_canvas = true;
    let mut dirty_pill = true;

    loop {
        let now = Instant::now();
        let elapsed_s = now.duration_since(started_at).as_secs_f32();

        // Drain commands from async engine
        while let Ok(cmd) = cmd_rx.try_recv() {
            match cmd {
                OverlayCmd::SetStatus { mood: m, text } => {
                    mood = m;
                    status_text = text.chars().take(120).collect();
                    dirty_pill = true;
                }
                OverlayCmd::SetTranscriptPreview(t) => {
                    if !input_focused {
                        status_text = t.chars().take(120).collect();
                        dirty_pill = true;
                    }
                }
                OverlayCmd::SetMicLevel(lvl) => {
                    // Smooth exponential attack/release for organic meter movement
                    let clamped = lvl.clamp(0.0, 1.0);
                    mic_level = if clamped > mic_level {
                        mic_level * 0.35 + clamped * 0.65
                    } else {
                        mic_level * 0.78 + clamped * 0.22
                    };
                    dirty_pill = true;
                }
                OverlayCmd::SetMuted(m) => {
                    muted = m;
                    if m {
                        mic_level = 0.0;
                    }
                    dirty_pill = true;
                }
                OverlayCmd::AddAnnotation(ann) => {
                    if annotations.len() >= MAX_ANNOTATIONS {
                        annotations.remove(0);
                    }
                    annotations.push(TimedAnnotation {
                        kind: ann,
                        created_at: now,
                    });
                    dirty_canvas = true;
                }
                OverlayCmd::ClickRipple { x, y, double } => {
                    if ripples.len() >= MAX_RIPPLES {
                        ripples.remove(0);
                    }
                    ripples.push(ClickRipple {
                        x,
                        y,
                        double,
                        created_at: now,
                    });
                    dirty_canvas = true;
                }
                OverlayCmd::ClearAnnotations => {
                    annotations.clear();
                    dirty_canvas = true;
                }
                OverlayCmd::ShowConfirm { prompt } => {
                    confirm_prompt = Some(prompt.chars().take(140).collect());
                    mood = HudMood::Confirm;
                    pill_h = PILL_HEIGHT_CONFIRM;
                    let _ = conn.configure_window(
                        pill_win,
                        &ConfigureWindowAux::new().height(pill_h as u32),
                    );
                    dirty_pill = true;
                }
                OverlayCmd::HideConfirm => {
                    confirm_prompt = None;
                    pill_h = PILL_HEIGHT_NORMAL;
                    let _ = conn.configure_window(
                        pill_win,
                        &ConfigureWindowAux::new().height(pill_h as u32),
                    );
                    dirty_pill = true;
                }
                OverlayCmd::Quit => {
                    let _ = conn.destroy_window(canvas_win);
                    let _ = conn.destroy_window(pill_win);
                    let _ = conn.flush();
                    return Ok(());
                }
            }
        }

        // Expire finished click ripples (> 620 ms)
        let prev_ripples = ripples.len();
        ripples.retain(|r| now.duration_since(r.created_at).as_secs_f32() < 0.62);
        if !ripples.is_empty() || ripples.len() != prev_ripples {
            dirty_canvas = true;
        }

        // Keep redrawing canvas smoothly while annotations are animating in or pulsing
        if !annotations.is_empty() {
            let any_animating = annotations.iter().any(|a| {
                now.duration_since(a.created_at).as_secs_f32() < 0.45
                    || matches!(a.kind, Annotation::Circle { .. })
            });
            if any_animating {
                dirty_canvas = true;
            }
        }

        // Keep redrawing pill smoothly for live voice waveform / acting spinner / breathing glow
        if matches!(mood, HudMood::Listening | HudMood::Acting | HudMood::Confirm) {
            dirty_pill = true;
        }

        // Poll X11 events non-blockingly
        while let Some(ev) = conn.poll_for_event()? {
            match ev {
                Event::Expose(e) => {
                    if e.window == canvas_win {
                        dirty_canvas = true;
                    } else if e.window == pill_win {
                        dirty_pill = true;
                    }
                }
                Event::LeaveNotify(e) if e.event == pill_win => {
                    if hover != HoverTarget::None {
                        hover = HoverTarget::None;
                        dirty_pill = true;
                    }
                }
                Event::ButtonPress(e) if e.event == pill_win => {
                    let hit = hit_test_pill(e.event_x, e.event_y, confirm_prompt.is_some());
                    match hit {
                        HoverTarget::Allow => {
                            let _ = ui_tx.send(OverlayUiEvent::ConfirmDecision(true));
                        }
                        HoverTarget::Deny => {
                            let _ = ui_tx.send(OverlayUiEvent::ConfirmDecision(false));
                        }
                        HoverTarget::Pause => {
                            let _ = ui_tx.send(OverlayUiEvent::ToggleMute);
                        }
                        HoverTarget::Quit => {
                            let _ = ui_tx.send(OverlayUiEvent::QuitClicked);
                        }
                        HoverTarget::None => {
                            if e.event_x <= 60 && e.event_y < 64 {
                                // Drag the capsule by its left waveform handle
                                dragging = Some((e.root_x - pill_pos.0, e.root_y - pill_pos.1));
                            } else if e.event_y < 64 {
                                input_focused = true;
                                let _ = conn.set_input_focus(
                                    InputFocus::POINTER_ROOT,
                                    pill_win,
                                    x11rb::CURRENT_TIME,
                                );
                                dirty_pill = true;
                            }
                        }
                    }
                }
                Event::ButtonRelease(_) => {
                    dragging = None;
                }
                Event::MotionNotify(e) if e.event == pill_win => {
                    if let Some((dx, dy)) = dragging {
                        let nx = (e.root_x - dx).clamp(0, (screen_w as i16) - (PILL_WIDTH as i16));
                        let ny = (e.root_y - dy).clamp(0, (screen_h as i16) - (pill_h as i16));
                        pill_pos = (nx, ny);
                        let _ = conn.configure_window(
                            pill_win,
                            &ConfigureWindowAux::new().x(nx as i32).y(ny as i32),
                        );
                    } else {
                        let new_hover = hit_test_pill(e.event_x, e.event_y, confirm_prompt.is_some());
                        if new_hover != hover {
                            hover = new_hover;
                            dirty_pill = true;
                        }
                    }
                }
                Event::KeyPress(e) if e.event == pill_win => match e.detail {
                    9 => {
                        if confirm_prompt.is_some() {
                            let _ = ui_tx.send(OverlayUiEvent::ConfirmDecision(false));
                        } else {
                            if let Some(prev) = last_escape {
                                if now.duration_since(prev) <= Duration::from_secs(1) {
                                    last_escape = None;
                                    let _ = ui_tx.send(OverlayUiEvent::DoubleEscape);
                                } else {
                                    last_escape = Some(now);
                                }
                            } else {
                                last_escape = Some(now);
                            }
                            input_text.clear();
                            input_focused = false;
                            dirty_pill = true;
                        }
                    }
                    36 => {
                        if confirm_prompt.is_some() {
                            let _ = ui_tx.send(OverlayUiEvent::ConfirmDecision(true));
                        } else if !input_text.trim().is_empty() {
                            let submitted = std::mem::take(&mut input_text);
                            input_focused = false;
                            let _ = ui_tx.send(OverlayUiEvent::SubmitText(submitted));
                            dirty_pill = true;
                        }
                    }
                    22 => {
                        input_text.pop();
                        dirty_pill = true;
                    }
                    code => {
                        let shift = e.state.contains(KeyButMask::SHIFT);
                        if let Some(ch) = x11_keycode_to_ascii(code, shift) {
                            if input_text.len() < 160 {
                                input_text.push(ch);
                                dirty_pill = true;
                            }
                        }
                    }
                },
                _ => {}
            }
        }

        // Poll pointer position for human mouse-takeover detection
        if let Ok(cookie) = conn.query_pointer(root) {
            if let Ok(reply) = cookie.reply() {
                let pos = (reply.root_x, reply.root_y);
                if pos != last_pointer {
                    last_pointer = pos;
                    let _ = ui_tx.send(OverlayUiEvent::PointerMoved { x: pos.0, y: pos.1 });
                }
            }
        }

        let should_map_canvas = !annotations.is_empty() || !ripples.is_empty();
        if should_map_canvas && !canvas_mapped {
            let _ = conn.map_window(canvas_win);
            canvas_mapped = true;
            dirty_canvas = true;
        } else if !should_map_canvas && canvas_mapped {
            let _ = conn.unmap_window(canvas_win);
            canvas_mapped = false;
            dirty_canvas = false;
        }

        if dirty_canvas && canvas_mapped {
            render_annotations(
                &conn,
                canvas_win,
                canvas_gc,
                depth,
                screen_w,
                screen_h,
                &annotations,
                &ripples,
                now,
                elapsed_s,
                &palette,
                font.as_ref(),
            )?;
            dirty_canvas = false;
        }

        if dirty_pill {
            render_pill(
                &conn,
                pill_win,
                pill_gc,
                depth,
                PILL_WIDTH,
                pill_h,
                mood,
                &status_text,
                input_text.as_str(),
                input_focused,
                muted,
                mic_level,
                confirm_prompt.as_deref(),
                hover,
                elapsed_s,
                &palette,
                font.as_ref(),
            )?;
            dirty_pill = false;
        }

        conn.flush()?;
        // ~60 FPS when animating, low CPU sleep when calm
        thread::sleep(Duration::from_millis(16));
    }
}

fn hit_test_pill(x: i16, y: i16, has_confirm: bool) -> HoverTarget {
    let w = PILL_WIDTH as i16;
    if has_confirm && y >= 66 {
        if x >= w - 186 && x < w - 98 {
            return HoverTarget::Allow;
        }
        if x >= w - 92 && x <= w - 14 {
            return HoverTarget::Deny;
        }
        return HoverTarget::None;
    }
    if (12..=48).contains(&y) {
        // Rightmost circular Quit (×) button
        if x >= w - 45 && x <= w - 11 {
            return HoverTarget::Quit;
        }
        // Circular Pause / Resume (⏸ / ▶) button to the left of Quit
        if x >= w - 85 && x <= w - 51 {
            return HoverTarget::Pause;
        }
    }
    HoverTarget::None
}

fn set_dock_above_atoms(conn: &RustConnection, win: Window) -> Result<()> {
    let wm_type = conn.intern_atom(false, b"_NET_WM_WINDOW_TYPE")?.reply()?.atom;
    let wm_type_dock = conn
        .intern_atom(false, b"_NET_WM_WINDOW_TYPE_DOCK")?
        .reply()?
        .atom;
    let wm_state = conn.intern_atom(false, b"_NET_WM_STATE")?.reply()?.atom;
    let wm_above = conn
        .intern_atom(false, b"_NET_WM_STATE_ABOVE")?
        .reply()?
        .atom;
    let wm_sticky = conn
        .intern_atom(false, b"_NET_WM_STATE_STICKY")?
        .reply()?
        .atom;

    conn.change_property32(PropMode::REPLACE, win, wm_type, AtomEnum::ATOM, &[wm_type_dock])?;
    conn.change_property32(
        PropMode::REPLACE,
        win,
        wm_state,
        AtomEnum::ATOM,
        &[wm_above, wm_sticky],
    )?;
    Ok(())
}

#[inline]
fn ease_out_cubic(t: f32) -> f32 {
    let c = t.clamp(0.0, 1.0);
    1.0 - (1.0 - c).powi(3)
}

#[allow(clippy::too_many_arguments)]
fn render_annotations(
    conn: &RustConnection,
    win: Window,
    gc: Gcontext,
    depth: u8,
    w: u16,
    h: u16,
    annotations: &[TimedAnnotation],
    ripples: &[ClickRipple],
    now: Instant,
    elapsed_s: f32,
    palette: &Palette,
    font: Option<&Font>,
) -> Result<()> {
    let mut pixmap =
        Pixmap::new(w as u32, h as u32).ok_or_else(|| anyhow!("Invalid canvas size"))?;
    let wf = w as f32;
    let hf = h as f32;

    // 1. Render animated Skydive click ripples
    for rip in ripples {
        let age = now.duration_since(rip.created_at).as_secs_f32();
        let p = (age / 0.58).clamp(0.0, 1.0);
        let eased = ease_out_cubic(p);
        let cx = (rip.x / 1000.0) * wf;
        let cy = (rip.y / 1000.0) * hf;

        let alpha = ((1.0 - p) * 230.0) as u8;
        let r1 = 8.0 + eased * 42.0;
        draw_circle_stroke(
            &mut pixmap,
            cx,
            cy,
            r1,
            with_alpha(palette.accent, alpha),
            3.5 * (1.0 - 0.5 * p),
        );
        // Inner bright flash dot
        let dot_alpha = ((1.0 - (p * 1.8).min(1.0)) * 220.0) as u8;
        if dot_alpha > 4 {
            draw_circle_fill(
                &mut pixmap,
                cx,
                cy,
                5.5 * (1.0 - 0.4 * p),
                with_alpha(palette.text, dot_alpha),
            );
        }
        // Second delayed concentric wave for double-click
        if rip.double && age > 0.11 {
            let p2 = ((age - 0.11) / 0.48).clamp(0.0, 1.0);
            let e2 = ease_out_cubic(p2);
            let a2 = ((1.0 - p2) * 210.0) as u8;
            draw_circle_stroke(
                &mut pixmap,
                cx,
                cy,
                6.0 + e2 * 52.0,
                with_alpha(palette.accent, a2),
                2.5,
            );
        }
    }

    // 2. Render animated annotations (smooth draw-in + breathing halo)
    for timed in annotations {
        let age = now.duration_since(timed.created_at).as_secs_f32();
        match &timed.kind {
            Annotation::Circle {
                x,
                y,
                radius,
                label,
            } => {
                let cx = (*x / 1000.0) * wf;
                let cy = (*y / 1000.0) * hf;
                let r = ((*radius / 1000.0) * wf.min(hf)).max(16.0);
                let sweep = ease_out_cubic(age / 0.34);
                let pulse = ((elapsed_s * 3.2).sin() * 0.5 + 0.5) * 5.0;

                // Soft breathing outer halo
                draw_arc_stroke(
                    &mut pixmap,
                    cx,
                    cy,
                    r + 3.0 + pulse,
                    sweep,
                    with_alpha(palette.accent, (65.0 - pulse * 5.0).max(20.0) as u8),
                    8.0,
                );
                // Crisp swept ring
                draw_arc_stroke(&mut pixmap, cx, cy, r, sweep, palette.accent, 3.8);

                if let Some(lbl) = label {
                    let note_p = ease_out_cubic((age - 0.08) / 0.24);
                    draw_note_badge(
                        &mut pixmap,
                        cx + r + 12.0,
                        cy - 18.0 + (1.0 - note_p) * 8.0,
                        lbl,
                        palette,
                        font,
                        note_p,
                    );
                }
            }
            Annotation::Arrow {
                from_x,
                from_y,
                to_x,
                to_y,
                label,
            } => {
                let x1 = (*from_x / 1000.0) * wf;
                let y1 = (*from_y / 1000.0) * hf;
                let x2 = (*to_x / 1000.0) * wf;
                let y2 = (*to_y / 1000.0) * hf;
                let p = ease_out_cubic(age / 0.30);
                let cur_x = x1 + (x2 - x1) * p;
                let cur_y = y1 + (y2 - y1) * p;
                draw_arrow(
                    &mut pixmap,
                    x1,
                    y1,
                    cur_x,
                    cur_y,
                    palette.accent,
                    ease_out_cubic((age - 0.16) / 0.16),
                );
                if let Some(lbl) = label {
                    let note_p = ease_out_cubic((age - 0.06) / 0.24);
                    draw_note_badge(
                        &mut pixmap,
                        x1 + 8.0,
                        y1 - 32.0 + (1.0 - note_p) * 8.0,
                        lbl,
                        palette,
                        font,
                        note_p,
                    );
                }
            }
            Annotation::Box {
                x,
                y,
                width,
                height,
                label,
            } => {
                let p = ease_out_cubic(age / 0.26);
                let base_x = (*x / 1000.0) * wf;
                let base_y = (*y / 1000.0) * hf;
                let base_w = ((*width / 1000.0) * wf).max(16.0);
                let base_h = ((*height / 1000.0) * hf).max(16.0);
                let scale = 0.94 + 0.06 * p;
                let rw = base_w * scale;
                let rh = base_h * scale;
                let rx = base_x + (base_w - rw) / 2.0;
                let ry = base_y + (base_h - rh) / 2.0;

                draw_rounded_rect_fill(
                    &mut pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    10.0,
                    with_alpha(palette.accent, (38.0 * p) as u8),
                );
                draw_rounded_rect_stroke(
                    &mut pixmap,
                    rx,
                    ry,
                    rw,
                    rh,
                    10.0,
                    with_alpha(palette.accent, (245.0 * p) as u8),
                    3.0,
                );
                if let Some(lbl) = label {
                    draw_note_badge(
                        &mut pixmap,
                        rx,
                        (ry - 38.0).max(8.0) + (1.0 - p) * 6.0,
                        lbl,
                        palette,
                        font,
                        p,
                    );
                }
            }
            Annotation::Note { x, y, text } => {
                let p = ease_out_cubic(age / 0.24);
                let nx = (*x / 1000.0) * wf;
                let ny = (*y / 1000.0) * hf + (1.0 - p) * 10.0;
                draw_note_badge(&mut pixmap, nx, ny, text, palette, font, p);
            }
        }
    }

    put_pixmap_bgra(conn, win, gc, depth, &pixmap)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn render_pill(
    conn: &RustConnection,
    win: Window,
    gc: Gcontext,
    depth: u8,
    w: u16,
    h: u16,
    mood: HudMood,
    status_text: &str,
    input_text: &str,
    input_focused: bool,
    muted: bool,
    mic_level: f32,
    confirm_prompt: Option<&str>,
    hover: HoverTarget,
    elapsed_s: f32,
    palette: &Palette,
    font: Option<&Font>,
) -> Result<()> {
    let mut pixmap = Pixmap::new(w as u32, h as u32).ok_or_else(|| anyhow!("Invalid pill size"))?;
    let wf = w as f32;

    // Sleek dark obsidian-glass floating capsule (524x52) matching Open Skydive's brand aesthetic:
    // layered ambient shadow, subtle top glass sheen, state-reactive luminous rim,
    // 5-bar live equalizer on the left, crisp light typography, and working Pause/Resume + Exit buttons.
    let pill_x = 8.0;
    let pill_y = 4.0;
    let pill_w = wf - 16.0;
    let pill_h = 52.0;
    let pill_r = 26.0;

    // Soft ambient drop shadow
    draw_rounded_rect_fill(
        &mut pixmap,
        pill_x,
        pill_y + 4.5,
        pill_w,
        pill_h,
        pill_r,
        Color::from_rgba8(2, 6, 16, 118),
    );
    draw_rounded_rect_fill(
        &mut pixmap,
        pill_x - 1.0,
        pill_y + 2.0,
        pill_w + 2.0,
        pill_h + 1.0,
        pill_r + 1.0,
        Color::from_rgba8(2, 6, 16, 64),
    );

    // Deep obsidian frosted glass body
    draw_rounded_rect_fill(
        &mut pixmap,
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        pill_r,
        Color::from_rgba8(11, 18, 34, 240),
    );
    // Subtle top specular glass sheen
    draw_rounded_rect_fill(
        &mut pixmap,
        pill_x + 2.0,
        pill_y + 1.5,
        pill_w - 4.0,
        pill_h * 0.44,
        pill_r - 2.0,
        Color::from_rgba8(255, 255, 255, 16),
    );

    // State-reactive outer luminous rim
    let pulse = (elapsed_s * 2.8).sin() * 0.5 + 0.5;
    let (rim_color, rim_w) = if input_focused {
        (Color::from_rgba8(56, 189, 248, 235), 1.8)
    } else if muted || mood == HudMood::Paused {
        (Color::from_rgba8(245, 158, 11, 175), 1.3)
    } else if mood == HudMood::Confirm {
        (Color::from_rgba8(249, 115, 22, 225), 1.6)
    } else if mood == HudMood::Acting {
        let a = (150.0 + pulse * 95.0) as u8;
        (Color::from_rgba8(129, 140, 248, a), 1.6)
    } else {
        let a = (95.0 + pulse * 55.0) as u8;
        (Color::from_rgba8(56, 189, 248, a), 1.2)
    };
    draw_rounded_rect_stroke(
        &mut pixmap,
        pill_x,
        pill_y,
        pill_w,
        pill_h,
        pill_r,
        rim_color,
        rim_w,
    );

    // 5-bar smooth animated voice equalizer (left drag handle)
    let meter_cy = pill_y + pill_h / 2.0;
    let amp = if muted { 0.0 } else { mic_level.clamp(0.0, 1.0) };
    let weights = [0.48f32, 0.85, 1.0, 0.78, 0.45];
    let meter_color = if input_focused {
        Color::from_rgba8(56, 189, 248, 245)
    } else if muted || mood == HudMood::Paused {
        Color::from_rgba8(245, 158, 11, 165)
    } else if mood == HudMood::Confirm {
        Color::from_rgba8(249, 115, 22, 240)
    } else if mood == HudMood::Acting {
        Color::from_rgba8(129, 140, 248, 250)
    } else {
        Color::from_rgba8(56, 189, 248, 240)
    };
    for (i, &k) in weights.iter().enumerate() {
        let bx = pill_x + 18.0 + (i as f32) * 5.6;
        let bh = if input_focused {
            if i == 2 { 16.0 } else { 4.0 }
        } else if muted || mood == HudMood::Paused {
            4.0
        } else if mood == HudMood::Acting {
            let wave = ((elapsed_s * 7.0 - (i as f32) * 0.7).sin() * 0.5 + 0.5).max(0.18);
            5.0 + wave * 15.0
        } else if amp > 0.03 {
            4.5 + amp * k * 18.0
        } else {
            let idle = (elapsed_s * 2.4 - (i as f32) * 0.65).sin() * 0.5 + 0.5;
            4.5 + idle * 5.0
        };
        draw_rounded_rect_fill(
            &mut pixmap,
            bx,
            meter_cy - bh / 2.0,
            3.2,
            bh,
            1.6,
            meter_color,
        );
    }

    // Crisp light single-line status / live transcript / typed prompt
    let blink_caret = if input_focused && ((elapsed_s * 2.0) as u32).is_multiple_of(2) {
        "|"
    } else {
        ""
    };
    let (display_str, text_color) = if input_focused || !input_text.is_empty() {
        (
            format!("{input_text}{blink_caret}"),
            Color::from_rgba8(248, 250, 252, 255),
        )
    } else if muted || mood == HudMood::Paused {
        (
            "Paused — click ▶ to resume".to_string(),
            Color::from_rgba8(253, 230, 138, 235),
        )
    } else {
        (
            status_text.to_string(),
            Color::from_rgba8(241, 245, 249, 245),
        )
    };
    if let Some(f) = font {
        draw_text(
            &mut pixmap,
            f,
            &truncate_chars(&display_str, 42),
            15.5,
            pill_x + 56.0,
            pill_y + 18.5,
            text_color,
        );
    }

    // Subtle vertical divider before action buttons
    draw_rounded_rect_fill(
        &mut pixmap,
        wf - 94.0,
        pill_y + 14.0,
        1.0,
        pill_h - 28.0,
        0.5,
        Color::from_rgba8(255, 255, 255, 26),
    );

    // 1. Circular Pause / Resume button (⏸ when active, ▶ when paused)
    let pause_cx = wf - 68.0;
    let pause_cy = pill_y + pill_h / 2.0;
    let pause_bg = if muted || mood == HudMood::Paused {
        if hover == HoverTarget::Pause {
            Color::from_rgba8(16, 185, 129, 245)
        } else {
            Color::from_rgba8(245, 158, 11, 225)
        }
    } else if hover == HoverTarget::Pause {
        Color::from_rgba8(56, 189, 248, 72)
    } else {
        Color::from_rgba8(255, 255, 255, 18)
    };
    draw_circle_fill(&mut pixmap, pause_cx, pause_cy, 15.0, pause_bg);
    if muted || mood == HudMood::Paused {
        // Play triangle ▶
        let mut pb = PathBuilder::new();
        pb.move_to(pause_cx - 3.5, pause_cy - 5.5);
        pb.line_to(pause_cx + 6.0, pause_cy);
        pb.line_to(pause_cx - 3.5, pause_cy + 5.5);
        pb.close();
        if let Some(path) = pb.finish() {
            let mut paint = Paint::default();
            paint.set_color(Color::from_rgba8(255, 255, 255, 255));
            paint.anti_alias = true;
            pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
        }
    } else {
        // Pause bars ⏸
        draw_rounded_rect_fill(
            &mut pixmap,
            pause_cx - 4.5,
            pause_cy - 5.5,
            3.2,
            11.0,
            1.4,
            Color::from_rgba8(241, 245, 249, 245),
        );
        draw_rounded_rect_fill(
            &mut pixmap,
            pause_cx + 1.3,
            pause_cy - 5.5,
            3.2,
            11.0,
            1.4,
            Color::from_rgba8(241, 245, 249, 245),
        );
    }

    // 2. Circular Quit / Exit button (×) — cleanly shuts down the app
    let quit_cx = wf - 28.0;
    let quit_cy = pill_y + pill_h / 2.0;
    let quit_bg = if hover == HoverTarget::Quit {
        Color::from_rgba8(239, 68, 68, 245)
    } else {
        Color::from_rgba8(255, 255, 255, 18)
    };
    draw_circle_fill(&mut pixmap, quit_cx, quit_cy, 15.0, quit_bg);
    let x_color = if hover == HoverTarget::Quit {
        Color::from_rgba8(255, 255, 255, 255)
    } else {
        Color::from_rgba8(226, 232, 240, 230)
    };
    let mut xstroke = Stroke::default();
    xstroke.width = 2.1;
    xstroke.line_cap = LineCap::Round;
    let mut xpaint = Paint::default();
    xpaint.set_color(x_color);
    xpaint.anti_alias = true;
    let mut pb1 = PathBuilder::new();
    pb1.move_to(quit_cx - 4.6, quit_cy - 4.6);
    pb1.line_to(quit_cx + 4.6, quit_cy + 4.6);
    if let Some(p) = pb1.finish() {
        pixmap.stroke_path(&p, &xpaint, &xstroke, Transform::identity(), None);
    }
    let mut pb2 = PathBuilder::new();
    pb2.move_to(quit_cx + 4.6, quit_cy - 4.6);
    pb2.line_to(quit_cx - 4.6, quit_cy + 4.6);
    if let Some(p) = pb2.finish() {
        pixmap.stroke_path(&p, &xpaint, &xstroke, Transform::identity(), None);
    }

    // Optional dark-glass confirmation card directly below when safety confirm is turned on
    if let Some(prompt) = confirm_prompt {
        let cy_bar = 66.0;
        draw_rounded_rect_fill(
            &mut pixmap,
            pill_x,
            cy_bar,
            pill_w,
            48.0,
            18.0,
            Color::from_rgba8(11, 18, 34, 244),
        );
        draw_rounded_rect_stroke(
            &mut pixmap,
            pill_x,
            cy_bar,
            pill_w,
            48.0,
            18.0,
            Color::from_rgba8(249, 115, 22, 190),
            1.2,
        );
        if let Some(f) = font {
            draw_text(
                &mut pixmap,
                f,
                &truncate_chars(prompt, 40),
                13.5,
                pill_x + 16.0,
                cy_bar + 17.0,
                Color::from_rgba8(248, 250, 252, 245),
            );
        }
        let allow_bg = if hover == HoverTarget::Allow {
            Color::from_rgba8(14, 165, 233, 255)
        } else {
            Color::from_rgba8(56, 189, 248, 235)
        };
        let deny_bg = if hover == HoverTarget::Deny {
            Color::from_rgba8(255, 255, 255, 42)
        } else {
            Color::from_rgba8(255, 255, 255, 20)
        };
        draw_button(
            &mut pixmap,
            wf - 186.0,
            cy_bar + 9.0,
            82.0,
            30.0,
            15.0,
            allow_bg,
            "Allow",
            Color::from_rgba8(11, 18, 34, 255),
            font,
        );
        draw_button(
            &mut pixmap,
            wf - 96.0,
            cy_bar + 9.0,
            76.0,
            30.0,
            15.0,
            deny_bg,
            "Cancel",
            Color::from_rgba8(241, 245, 249, 235),
            font,
        );
    }

    let _ = palette;
    put_pixmap_bgra(conn, win, gc, depth, &pixmap)?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn draw_button(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    bg: Color,
    label: &str,
    fg: Color,
    font: Option<&Font>,
) {
    draw_rounded_rect_fill(pixmap, x, y, w, h, r, bg);
    if let Some(f) = font {
        let tw = measure_text(f, label, 12.0);
        let tx = x + ((w - tw) / 2.0).max(4.0);
        draw_text(pixmap, f, label, 12.0, tx, y + (h / 2.0) - 6.0, fg);
    }
}

fn draw_note_badge(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    text: &str,
    palette: &Palette,
    font: Option<&Font>,
    alpha_scale: f32,
) {
    let a = alpha_scale.clamp(0.0, 1.0);
    if a <= 0.02 {
        return;
    }
    let clean = truncate_chars(text, 72);
    let tw = font.map(|f| measure_text(f, &clean, 14.5)).unwrap_or(140.0);
    let bw = (tw + 26.0).min(pixmap.width() as f32 - 16.0);
    let bh = 34.0;
    let bx = x.clamp(8.0, (pixmap.width() as f32 - bw - 8.0).max(8.0));
    let by = y.clamp(8.0, (pixmap.height() as f32 - bh - 8.0).max(8.0));

    // Soft drop shadow
    draw_rounded_rect_fill(
        pixmap,
        bx,
        by + 3.0,
        bw,
        bh,
        11.0,
        Color::from_rgba8(0, 0, 0, (90.0 * a) as u8),
    );
    draw_rounded_rect_fill(
        pixmap,
        bx,
        by,
        bw,
        bh,
        11.0,
        with_alpha(palette.bg, (232.0 * a) as u8),
    );
    draw_rounded_rect_stroke(
        pixmap,
        bx,
        by,
        bw,
        bh,
        11.0,
        with_alpha(palette.accent, (235.0 * a) as u8),
        1.6,
    );
    if let Some(f) = font {
        draw_text(
            pixmap,
            f,
            &clean,
            14.5,
            bx + 13.0,
            by + 10.0,
            with_alpha(palette.text, (255.0 * a) as u8),
        );
    }
}

fn draw_arrow(
    pixmap: &mut Pixmap,
    x1: f32,
    y1: f32,
    x2: f32,
    y2: f32,
    color: Color,
    head_scale: f32,
) {
    let mut pb = PathBuilder::new();
    pb.move_to(x1, y1);
    pb.line_to(x2, y2);
    let angle = (y2 - y1).atan2(x2 - x1);
    let head = 17.0 * head_scale.clamp(0.0, 1.0);
    if head > 1.0 {
        pb.move_to(x2, y2);
        pb.line_to(
            x2 - head * (angle - 0.45).cos(),
            y2 - head * (angle - 0.45).sin(),
        );
        pb.move_to(x2, y2);
        pb.line_to(
            x2 - head * (angle + 0.45).cos(),
            y2 - head * (angle + 0.45).sin(),
        );
    }

    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        let stroke = Stroke {
            width: 4.0,
            line_cap: LineCap::Round,
            line_join: LineJoin::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_arc_stroke(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r: f32,
    fraction: f32,
    color: Color,
    width: f32,
) {
    let f = fraction.clamp(0.0, 1.0);
    if f <= 0.01 {
        return;
    }
    if f >= 0.995 {
        draw_circle_stroke(pixmap, cx, cy, r, color, width);
        return;
    }
    draw_spinning_arc(pixmap, cx, cy, r, -TAU * 0.25, f * TAU, color, width);
}

#[allow(clippy::too_many_arguments)]
fn draw_spinning_arc(
    pixmap: &mut Pixmap,
    cx: f32,
    cy: f32,
    r: f32,
    start_rad: f32,
    sweep_rad: f32,
    color: Color,
    width: f32,
) {
    let steps = ((sweep_rad.abs() / TAU) * 48.0).ceil().max(6.0) as usize;
    let mut pb = PathBuilder::new();
    for i in 0..=steps {
        let a = start_rad + sweep_rad * ((i as f32) / (steps as f32));
        let x = cx + r * a.cos();
        let y = cy + r * a.sin();
        if i == 0 {
            pb.move_to(x, y);
        } else {
            pb.line_to(x, y);
        }
    }
    if let Some(path) = pb.finish() {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            line_cap: LineCap::Round,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_circle_stroke(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Color, width: f32) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn draw_circle_fill(pixmap: &mut Pixmap, cx: f32, cy: f32, r: f32, color: Color) {
    if let Some(path) = PathBuilder::from_circle(cx, cy, r) {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    }
}

fn rounded_rect_path(x: f32, y: f32, w: f32, h: f32, r: f32) -> Option<tiny_skia::Path> {
    let r = r.min(w / 2.0).min(h / 2.0);
    let mut pb = PathBuilder::new();
    pb.move_to(x + r, y);
    pb.line_to(x + w - r, y);
    pb.quad_to(x + w, y, x + w, y + r);
    pb.line_to(x + w, y + h - r);
    pb.quad_to(x + w, y + h, x + w - r, y + h);
    pb.line_to(x + r, y + h);
    pb.quad_to(x, y + h, x, y + h - r);
    pb.line_to(x, y + r);
    pb.quad_to(x, y, x + r, y);
    pb.close();
    pb.finish()
}

fn draw_rounded_rect_fill(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    color: Color,
) {
    if let Some(path) = rounded_rect_path(x, y, w, h, r) {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        pixmap.fill_path(&path, &paint, FillRule::Winding, Transform::identity(), None);
    } else if let Some(rect) = Rect::from_xywh(x, y, w, h) {
        let mut paint = Paint::default();
        paint.set_color(color);
        pixmap.fill_rect(rect, &paint, Transform::identity(), None);
    }
}

fn draw_rounded_rect_stroke(
    pixmap: &mut Pixmap,
    x: f32,
    y: f32,
    w: f32,
    h: f32,
    r: f32,
    color: Color,
    width: f32,
) {
    if let Some(path) = rounded_rect_path(x, y, w, h, r) {
        let mut paint = Paint::default();
        paint.set_color(color);
        paint.anti_alias = true;
        let stroke = Stroke {
            width,
            ..Stroke::default()
        };
        pixmap.stroke_path(&path, &paint, &stroke, Transform::identity(), None);
    }
}

fn measure_text(font: &Font, text: &str, px: f32) -> f32 {
    text.chars()
        .map(|ch| font.metrics(ch, px).advance_width)
        .sum()
}

fn draw_text(
    pixmap: &mut Pixmap,
    font: &Font,
    text: &str,
    px: f32,
    start_x: f32,
    baseline_top: f32,
    color: Color,
) {
    let pw = pixmap.width() as i32;
    let ph = pixmap.height() as i32;
    let data = pixmap.data_mut();
    let cr = (color.red() * 255.0) as u32;
    let cg = (color.green() * 255.0) as u32;
    let cb = (color.blue() * 255.0) as u32;
    let ca = (color.alpha() * 255.0) as u32;

    let mut pen_x = start_x;
    let baseline = baseline_top + px * 0.82;

    for ch in text.chars() {
        let (metrics, bitmap) = font.rasterize(ch, px);
        let gx0 = pen_x.round() as i32 + metrics.xmin;
        let gy0 = baseline.round() as i32 - metrics.height as i32 - metrics.ymin;

        for row in 0..metrics.height {
            let py = gy0 + row as i32;
            if py < 0 || py >= ph {
                continue;
            }
            for col in 0..metrics.width {
                let px_i = gx0 + col as i32;
                if px_i < 0 || px_i >= pw {
                    continue;
                }
                let cov = ((bitmap[row * metrics.width + col] as u32) * ca) / 255;
                if cov == 0 {
                    continue;
                }
                let idx = ((py * pw + px_i) as usize) * 4;
                let inv = 255 - cov;
                let sr = (cr * cov) / 255;
                let sg = (cg * cov) / 255;
                let sb = (cb * cov) / 255;
                data[idx] = (sr + ((data[idx] as u32 * inv) / 255)).min(255) as u8;
                data[idx + 1] = (sg + ((data[idx + 1] as u32 * inv) / 255)).min(255) as u8;
                data[idx + 2] = (sb + ((data[idx + 2] as u32 * inv) / 255)).min(255) as u8;
                data[idx + 3] = (cov + ((data[idx + 3] as u32 * inv) / 255)).min(255) as u8;
            }
        }
        pen_x += metrics.advance_width;
    }
}

fn put_pixmap_bgra(
    conn: &RustConnection,
    win: Window,
    gc: Gcontext,
    depth: u8,
    pixmap: &Pixmap,
) -> Result<()> {
    let w = pixmap.width() as usize;
    let h = pixmap.height() as usize;
    let src = pixmap.data();
    let mut bgra = vec![0u8; src.len()];
    for (dst_px, src_px) in bgra.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
        dst_px[0] = src_px[2];
        dst_px[1] = src_px[1];
        dst_px[2] = src_px[0];
        dst_px[3] = src_px[3];
    }

    let stripe_h = (64 * 1024 / (w * 4).max(1)).clamp(1, h);
    let mut y = 0usize;
    while y < h {
        let rows = (h - y).min(stripe_h);
        let start = y * w * 4;
        let end = (y + rows) * w * 4;
        conn.put_image(
            ImageFormat::Z_PIXMAP,
            win,
            gc,
            w as u16,
            rows as u16,
            0,
            y as i16,
            0,
            depth,
            &bgra[start..end],
        )?;
        y += rows;
    }
    Ok(())
}

fn with_alpha(c: Color, alpha: u8) -> Color {
    Color::from_rgba8(
        (c.red() * 255.0) as u8,
        (c.green() * 255.0) as u8,
        (c.blue() * 255.0) as u8,
        alpha,
    )
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut out: String = s.chars().take(max_chars).collect();
    if s.chars().count() > max_chars {
        out.push('…');
    }
    out
}

fn x11_keycode_to_ascii(code: u8, shift: bool) -> Option<char> {
    let (lo, hi) = match code {
        10 => ('1', '!'),
        11 => ('2', '@'),
        12 => ('3', '#'),
        13 => ('4', '$'),
        14 => ('5', '%'),
        15 => ('6', '^'),
        16 => ('7', '&'),
        17 => ('8', '*'),
        18 => ('9', '('),
        19 => ('0', ')'),
        20 => ('-', '_'),
        21 => ('=', '+'),
        24 => ('q', 'Q'),
        25 => ('w', 'W'),
        26 => ('e', 'E'),
        27 => ('r', 'R'),
        28 => ('t', 'T'),
        29 => ('y', 'Y'),
        30 => ('u', 'U'),
        31 => ('i', 'I'),
        32 => ('o', 'O'),
        33 => ('p', 'P'),
        34 => ('[', '{'),
        35 => (']', '}'),
        38 => ('a', 'A'),
        39 => ('s', 'S'),
        40 => ('d', 'D'),
        41 => ('f', 'F'),
        42 => ('g', 'G'),
        43 => ('h', 'H'),
        44 => ('j', 'J'),
        45 => ('k', 'K'),
        46 => ('l', 'L'),
        47 => (';', ':'),
        48 => ('\'', '"'),
        52 => ('z', 'Z'),
        53 => ('x', 'X'),
        54 => ('c', 'C'),
        55 => ('v', 'V'),
        56 => ('b', 'B'),
        57 => ('n', 'N'),
        58 => ('m', 'M'),
        59 => (',', '<'),
        60 => ('.', '>'),
        61 => ('/', '?'),
        65 => (' ', ' '),
        _ => return None,
    };
    Some(if shift { hi } else { lo })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pill_hit_test_distinguishes_pause_quit_and_confirm_buttons() {
        let w = PILL_WIDTH as i16;
        assert_eq!(hit_test_pill(w - 28, 30, false), HoverTarget::Quit);
        assert_eq!(hit_test_pill(w - 68, 30, false), HoverTarget::Pause);
        assert_eq!(hit_test_pill(200, 30, false), HoverTarget::None);
        assert_eq!(hit_test_pill(w - 140, 80, true), HoverTarget::Allow);
        assert_eq!(hit_test_pill(w - 50, 80, true), HoverTarget::Deny);
    }
}
