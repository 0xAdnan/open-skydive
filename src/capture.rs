use crate::config::CaptureConfig;
use crate::portal::PortalPipeWireStream;
use anyhow::{Context, Result, anyhow};
use image::codecs::jpeg::JpegEncoder;
use image::ExtendedColorType;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};
use tokio::io::AsyncReadExt;
use tokio::process::Command;
use tokio::sync::mpsc;
use tracing::{debug, info, warn};

/// A JPEG-encoded desktop frame ready to stream to Gemini Live, plus the clean un-ruled RGB buffer
/// used for high-precision 2-pass zoomed click refinement.
#[allow(dead_code)]
#[derive(Debug, Clone)]
pub struct CapturedFrame {
    pub jpeg_bytes: Vec<u8>,
    pub clean_rgb: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
    pub seq: u64,
    pub diff_bits: u32,
}

/// Handle to force an immediate frame emission (e.g. right after an action or user prompt)
/// even if the screen only changed subtly.
#[derive(Clone)]
pub struct CaptureControl {
    force_next: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

impl CaptureControl {
    pub fn force_next_frame(&self) {
        self.force_next.store(true, Ordering::SeqCst);
    }

    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::SeqCst);
    }

    pub fn is_paused(&self) -> bool {
        self.paused.load(Ordering::SeqCst)
    }
}

/// Spawns a live PipeWire video capture loop via GStreamer (`pipewiresrc`), downscaling
/// to `max_width` and skipping unchanged static frames via an ultra-fast 8x8 perceptual dHash.
pub fn spawn_pipewire_capture(
    stream: PortalPipeWireStream,
    cfg: CaptureConfig,
) -> Result<(mpsc::Receiver<CapturedFrame>, CaptureControl)> {
    let (tx, rx) = mpsc::channel::<CapturedFrame>(4);
    let control = CaptureControl {
        force_next: Arc::new(AtomicBool::new(true)),
        paused: Arc::new(AtomicBool::new(false)),
    };
    let control_clone = control.clone();

    let (target_w, target_h) = compute_scaled_size(stream.width, stream.height, cfg.max_width);
    let (fps_num, fps_den) = fps_to_fraction(cfg.max_fps);
    let frame_byte_len = (target_w as usize) * (target_h as usize) * 3;

    // Duplicate the PipeWire fd without FD_CLOEXEC so gst-launch-1.0 inherits it cleanly.
    // Wrapped in an RAII guard so it is always closed in the parent even if spawn() fails.
    struct RawFdGuard(i32);
    impl Drop for RawFdGuard {
        fn drop(&mut self) {
            if self.0 >= 0 {
                unsafe {
                    libc::close(self.0);
                }
            }
        }
    }

    let raw_child_fd = unsafe { libc::dup(stream.fd.as_raw_fd()) };
    if raw_child_fd < 0 {
        return Err(anyhow!("Failed to dup PipeWire file descriptor"));
    }
    let child_fd_guard = RawFdGuard(raw_child_fd);
    let child_fd = child_fd_guard.0;
    unsafe {
        let flags = libc::fcntl(child_fd, libc::F_GETFD);
        if flags >= 0 {
            libc::fcntl(child_fd, libc::F_SETFD, flags & !libc::FD_CLOEXEC);
        }
    }

    let node_id = stream.node_id;
    info!(
        node_id,
        src_w = stream.width,
        src_h = stream.height,
        target_w,
        target_h,
        fps = format!("{fps_num}/{fps_den}"),
        "Starting live PipeWire capture pipeline"
    );

    let mut std_cmd = std::process::Command::new("gst-launch-1.0");
    std_cmd
        .arg("-q")
        .arg("pipewiresrc")
        .arg(format!("fd={child_fd}"))
        .arg(format!("path={node_id}"))
        .arg("do-timestamp=true")
        .arg("keepalive-time=1000")
        .arg("!")
        .arg("videoconvert")
        .arg("!")
        .arg("videoscale")
        .arg("!")
        .arg(format!(
            "video/x-raw,format=RGB,width={target_w},height={target_h}"
        ))
        .arg("!")
        .arg("videorate")
        .arg("!")
        .arg(format!("video/x-raw,framerate={fps_num}/{fps_den}"))
        .arg("!")
        .arg("fdsink")
        .arg("fd=1")
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());

    // Keep child_fd open across exec; RAII guard closes parent copy right after spawn.
    unsafe {
        std_cmd.pre_exec(|| Ok(()));
    }

    let mut cmd: Command = std_cmd.into();
    cmd.kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .context("Failed to spawn gst-launch-1.0 (install gstreamer1.0-tools & gstreamer1.0-pipewire)")?;

    drop(child_fd_guard);

    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("gst-launch-1.0 stdout pipe unavailable"))?;

    tokio::spawn(async move {
        let _keep_portal_fd_alive = stream.fd;
        let mut raw_buf = vec![0u8; frame_byte_len];
        let mut prev_hash: Option<u64> = None;
        let mut last_sent = Instant::now() - Duration::from_secs(60);
        let heartbeat = Duration::from_secs(cfg.heartbeat_secs.max(1));
        let mut seq: u64 = 0;

        loop {
            if let Err(err) = stdout.read_exact(&mut raw_buf).await {
                warn!("PipeWire capture stream ended: {err}");
                break;
            }

            if control_clone.is_paused() {
                continue;
            }

            let hash = compute_dhash_rgb(&raw_buf, target_w, target_h);
            let diff_bits = prev_hash.map(|p| (p ^ hash).count_ones()).unwrap_or(64);
            let forced = control_clone.force_next.swap(false, Ordering::SeqCst);
            let heartbeat_due = last_sent.elapsed() >= heartbeat;

            if !forced && !heartbeat_due && diff_bits < cfg.diff_threshold {
                debug!(diff_bits, "Skipping unchanged static desktop frame");
                continue;
            }

            // Draw a faint 0..1000 coordinate ruler grid onto a copy of the RGB buffer sent ONLY to
            // the vision model (never shown on the user's actual desktop) so clicks land accurately.
            let mut annotated_rgb = raw_buf.clone();
            overlay_coordinate_ruler(&mut annotated_rgb, target_w, target_h);

            let mut jpeg_bytes = Vec::with_capacity(64 * 1024);
            let mut encoder = JpegEncoder::new_with_quality(&mut jpeg_bytes, cfg.jpeg_quality);
            if let Err(err) =
                encoder.encode(&annotated_rgb, target_w, target_h, ExtendedColorType::Rgb8)
            {
                warn!("JPEG encode failed: {err}");
                continue;
            }

            prev_hash = Some(hash);
            last_sent = Instant::now();
            seq += 1;

            let frame = CapturedFrame {
                jpeg_bytes,
                clean_rgb: Arc::new(raw_buf.clone()),
                width: target_w,
                height: target_h,
                seq,
                diff_bits,
            };

            if tx.send(frame).await.is_err() {
                break;
            }
        }

        let _ = child.kill().await;
    });

    Ok((rx, control))
}

fn compute_scaled_size(src_w: u32, src_h: u32, max_w: u32) -> (u32, u32) {
    if src_w <= max_w || max_w == 0 {
        // Ensure even dimensions for GStreamer videoscale friendliness
        return ((src_w & !1).max(2), (src_h & !1).max(2));
    }
    let scale = (max_w as f64) / (src_w as f64);
    let w = (max_w & !1).max(2);
    let h = (((src_h as f64) * scale).round() as u32 & !1).max(2);
    (w, h)
}

fn fps_to_fraction(fps: f32) -> (u32, u32) {
    let clamped = fps.clamp(0.25, 5.0);
    if clamped >= 1.0 {
        ((clamped.round() as u32).max(1), 1)
    } else {
        let den = (1.0 / clamped).round().max(1.0) as u32;
        (1, den)
    }
}

/// 64-bit difference hash (9x8 luminance grid) computed straight on raw RGB bytes in <50 µs.
pub fn compute_dhash_rgb(rgb: &[u8], width: u32, height: u32) -> u64 {
    let w = width as usize;
    let h = height as usize;
    if w < 9 || h < 8 || rgb.len() < w * h * 3 {
        return 0;
    }

    let mut hash: u64 = 0;
    let mut bit: u32 = 0;
    for row in 0..8 {
        let y = (row * h) / 8;
        let mut prev_luma = sample_luma(rgb, w, 0, y);
        for col in 1..9 {
            let x = (col * w) / 9;
            let luma = sample_luma(rgb, w, x, y);
            if luma > prev_luma {
                hash |= 1u64 << bit;
            }
            prev_luma = luma;
            bit += 1;
        }
    }
    hash
}

#[inline]
fn sample_luma(rgb: &[u8], width: usize, x: usize, y: usize) -> u32 {
    let idx = (y * width + x) * 3;
    let r = rgb[idx] as u32;
    let g = rgb[idx + 1] as u32;
    let b = rgb[idx + 2] as u32;
    (r * 77 + g * 150 + b * 29) >> 8
}

/// Draw a subtle 0..1000 coordinate grid (major lines every 100 units, fine hairlines every 50 units,
/// plus high-contrast edge labels on bottom/left/right so top-edge browser tabs are never obscured)
/// directly onto the RGB frame sent to the vision model. Never shown on the user's real monitor.
fn overlay_coordinate_ruler(rgb: &mut [u8], width: u32, height: u32) {
    let w = width as usize;
    let h = height as usize;
    if w < 100 || h < 100 || rgb.len() < w * h * 3 {
        return;
    }

    // Subtle 50-unit minor hairlines (50, 150, ..., 950) for fine button alignment
    for step in 0..10 {
        let half_x = ((step * 2 + 1) * w) / 20;
        let half_y = ((step * 2 + 1) * h) / 20;
        for y in (0..h).step_by(2) {
            blend_px(rgb, w, half_x, y, 56, 189, 248, 22);
        }
        for x in (0..w).step_by(2) {
            blend_px(rgb, w, x, half_y, 56, 189, 248, 22);
        }
    }

    // Major blended cyan gridlines every 100 normalized units (0..1000)
    for step in 1..10 {
        let gx = (step * w) / 10;
        let gy = (step * h) / 10;
        let is_major = step % 2 == 0;
        let alpha = if is_major { 64u16 } else { 38u16 };

        for y in 0..h {
            blend_px(rgb, w, gx, y, 56, 189, 248, alpha);
        }
        for x in 0..w {
            blend_px(rgb, w, x, gy, 56, 189, 248, alpha);
        }

        let label = format!("{}", step * 100);
        // Bottom edge X ruler badge (keeps top browser tab bar & close buttons 100% unobstructed!)
        draw_mini_label(rgb, w, h, gx.saturating_sub(11), h.saturating_sub(14), &label);
        // Left & right edge Y ruler badges so right-side targets don't require tracing across the screen
        draw_mini_label(rgb, w, h, 4, gy.saturating_sub(6), &label);
        draw_mini_label(rgb, w, h, w.saturating_sub(26), gy.saturating_sub(6), &label);
    }
}

#[inline]
fn blend_px(rgb: &mut [u8], w: usize, x: usize, y: usize, r: u16, g: u16, b: u16, alpha: u16) {
    let idx = (y * w + x) * 3;
    let inv = 255 - alpha;
    rgb[idx] = ((rgb[idx] as u16 * inv + r * alpha) / 255) as u8;
    rgb[idx + 1] = ((rgb[idx + 1] as u16 * inv + g * alpha) / 255) as u8;
    rgb[idx + 2] = ((rgb[idx + 2] as u16 * inv + b * alpha) / 255) as u8;
}

fn draw_mini_label(rgb: &mut [u8], w: usize, h: usize, x0: usize, y0: usize, text: &str) {
    let pad = 2usize;
    let char_w = 6usize;
    let bw = text.len() * char_w + pad * 2;
    let bh = 11usize;

    // Dark pill background for readability on both light and dark apps
    for dy in 0..bh {
        let y = y0 + dy;
        if y >= h {
            break;
        }
        for dx in 0..bw {
            let x = x0 + dx;
            if x >= w {
                break;
            }
            blend_px(rgb, w, x, y, 10, 15, 28, 210);
        }
    }

    for (ci, ch) in text.chars().enumerate() {
        let glyph = mini_digit_glyph(ch);
        let cx = x0 + pad + ci * char_w;
        for (row, bits) in glyph.iter().enumerate() {
            let y = y0 + pad + row;
            if y >= h {
                break;
            }
            for col in 0..5 {
                if (bits >> (4 - col)) & 1 == 1 {
                    let x = cx + col;
                    if x < w {
                        let idx = (y * w + x) * 3;
                        rgb[idx] = 125;
                        rgb[idx + 1] = 232;
                        rgb[idx + 2] = 255;
                    }
                }
            }
        }
    }
}

fn mini_digit_glyph(ch: char) -> [u8; 7] {
    match ch {
        '0' => [0x0e, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0e],
        '1' => [0x04, 0x0c, 0x04, 0x04, 0x04, 0x04, 0x0e],
        '2' => [0x0e, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1f],
        '3' => [0x0e, 0x11, 0x01, 0x06, 0x01, 0x11, 0x0e],
        '4' => [0x02, 0x06, 0x0a, 0x12, 0x1f, 0x02, 0x02],
        '5' => [0x1f, 0x10, 0x1e, 0x01, 0x01, 0x11, 0x0e],
        '6' => [0x06, 0x08, 0x10, 0x1e, 0x11, 0x11, 0x0e],
        '7' => [0x1f, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08],
        '8' => [0x0e, 0x11, 0x11, 0x0e, 0x11, 0x11, 0x0e],
        '9' => [0x0e, 0x11, 0x11, 0x0f, 0x01, 0x02, 0x0c],
        _ => [0; 7],
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_frames_have_zero_dhash_distance() {
        let frame = vec![120u8; 320 * 180 * 3];
        let h1 = compute_dhash_rgb(&frame, 320, 180);
        let h2 = compute_dhash_rgb(&frame, 320, 180);
        assert_eq!((h1 ^ h2).count_ones(), 0);
    }

    #[test]
    fn scaled_dimensions_preserve_aspect_and_evenness() {
        let (w, h) = compute_scaled_size(3840, 2160, 1280);
        assert_eq!(w, 1280);
        assert_eq!(h, 720);
    }

    #[test]
    fn coordinate_ruler_preserves_top_tab_bar_and_draws_bottom_labels() {
        let mut rgb = vec![30u8; 1280 * 720 * 3];
        let t0 = Instant::now();
        overlay_coordinate_ruler(&mut rgb, 1280, 720);
        let elapsed_ms = t0.elapsed().as_millis();
        // Top-edge pixel near x=120, y=6 should NOT be overwritten by a dark badge (keeps browser tab bar clear)
        let top_idx = (6 * 1280 + 120) * 3;
        assert_eq!(rgb[top_idx], 30);
        // Bottom-edge badge at x=128 (step 1 = 100), y=712 should differ from background
        let bot_idx = (712 * 1280 + 128) * 3;
        assert_ne!(rgb[bot_idx], 30);
        assert!(elapsed_ms < 250, "ruler overlay took {elapsed_ms}ms");
    }

    #[test]
    fn dhash_runs_fast_on_1280x720_frame() {
        let frame = vec![90u8; 1280 * 720 * 3];
        let t0 = Instant::now();
        for _ in 0..50 {
            let _ = compute_dhash_rgb(&frame, 1280, 720);
        }
        let elapsed_ms = t0.elapsed().as_millis();
        assert!(elapsed_ms < 50, "50 dHashes took {elapsed_ms}ms");
    }
}
