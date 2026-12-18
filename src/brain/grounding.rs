use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;
use image::codecs::jpeg::JpegEncoder;
use image::imageops::FilterType;
use image::{ExtendedColorType, ImageFormat, RgbImage};
use reqwest::Client;
use serde_json::{Value, json};
use std::sync::Arc;
use std::time::Duration;
use tracing::info;

/// Clean un-ruled desktop RGB frame used for zoomed crop-and-refine click grounding.
#[derive(Clone)]
pub struct CleanFrame {
    pub rgb: Arc<Vec<u8>>,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, PartialEq)]
pub enum RefineParse {
    Found(f64, f64),
    NotFound,
    Invalid,
}

/// Crop a local window of `(frac_w, frac_h)` around normalized `(norm_x, norm_y)` from the
/// un-ruled RGB frame, scale by `zoom_scale`, and return `(crop_jpeg, x0_px, y0_px, crop_w, crop_h)`.
pub fn build_zoom_crop_jpeg_scaled(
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
    let crop_w = ((frame_w as f64) * frac_w)
        .round()
        .clamp(160.0, frame_w as f64) as u32;
    let crop_h = ((frame_h as f64) * frac_h)
        .round()
        .clamp(120.0, frame_h as f64) as u32;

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
        sub[dst_off..dst_off + dst_stride].copy_from_slice(&rgb[src_off..src_off + dst_stride]);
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

/// Map normalized `0..1000` coordinates inside a crop back to full-screen `0..1000` coordinates.
pub fn map_crop_norm_to_screen_norm(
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

/// Parse `{"x":int,"y":int}` or `{"found":false}` from a stateless crop-refine VLM reply.
pub fn parse_refine_response(text: &str) -> RefineParse {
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

/// 2-pass visual click grounding: crops a tight 16%x20% 2x-zoomed window around Pass 1's rough
/// guess, automatically expanding to a wider 42%x48% crop if the target was not inside the tight box.
pub async fn refine_click_with_zoom_crop(
    client: &Client,
    endpoint: &str,
    model: &str,
    api_key: Option<&str>,
    frame: &CleanFrame,
    rough_x: f64,
    rough_y: f64,
    description: &str,
) -> Option<(f64, f64)> {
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
            match query_crop_refine(
                client,
                endpoint,
                model,
                api_key,
                &wide_jpeg,
                description,
                false,
            )
            .await
            {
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
pub fn stamp_click_crosshair_on_jpeg(jpeg: &[u8], norm_x: f64, norm_y: f64) -> Option<Vec<u8>> {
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

    for d in -11..=11 {
        for t in -2..=2 {
            set_px(&mut rgb, cx + d, cy + t, [15, 15, 25]);
            set_px(&mut rgb, cx + t, cy + d, [15, 15, 25]);
        }
    }
    for d in -10..=10 {
        for t in -1..=1 {
            set_px(&mut rgb, cx + d, cy + t, [255, 43, 214]);
            set_px(&mut rgb, cx + t, cy + d, [255, 43, 214]);
        }
    }

    let mut out = Vec::with_capacity(jpeg.len() + 2048);
    let mut enc = JpegEncoder::new_with_quality(&mut out, 85);
    enc.encode(
        rgb.as_raw(),
        rgb.width(),
        rgb.height(),
        ExtendedColorType::Rgb8,
    )
    .ok()?;
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    #[test]
    fn zoom_crop_maps_center_and_corners_accurately() {
        let rgb = vec![128u8; 1280 * 720 * 3];

        // Center crop round-trip
        let (jpeg, x0, y0, cw, ch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 500.0, 500.0, 0.16, 0.20, 2.0).unwrap();
        assert!(!jpeg.is_empty());
        let (sx, sy) = map_crop_norm_to_screen_norm(500.0, 500.0, x0, y0, cw, ch, 1280, 720);
        assert!((sx - 500.0).abs() < 2.0, "sx={sx}");
        assert!((sy - 500.0).abs() < 2.0, "sy={sy}");

        // Top-left corner clamping (0, 0) stays in bounds
        let (_, lx0, ly0, lcw, lch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 5.0, 5.0, 0.16, 0.20, 2.0).unwrap();
        assert_eq!(lx0, 0);
        assert_eq!(ly0, 0);
        let (lsx, lsy) = map_crop_norm_to_screen_norm(0.0, 0.0, lx0, ly0, lcw, lch, 1280, 720);
        assert_eq!((lsx, lsy), (0.0, 0.0));

        // Bottom-right corner clamping (1000, 1000) stays in bounds
        let (_, rx0, ry0, rcw, rch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 995.0, 995.0, 0.16, 0.20, 2.0).unwrap();
        assert_eq!(rx0 + rcw, 1280);
        assert_eq!(ry0 + rch, 720);
        let (rsx, rsy) = map_crop_norm_to_screen_norm(1000.0, 1000.0, rx0, ry0, rcw, rch, 1280, 720);
        assert!((rsx - 1000.0).abs() < 0.01);
        assert!((rsy - 1000.0).abs() < 0.01);

        // Wider 42%x48% fallback crop covers a substantially larger area
        let (wide_jpeg, _, _, wcw, wch) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 200.0, 800.0, 0.42, 0.48, 1.25).unwrap();
        assert!(!wide_jpeg.is_empty());
        assert!(wcw > cw && wch > ch);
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
        assert_eq!(parse_refine_response("no json here"), RefineParse::Invalid);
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
        assert!(p[0] > 180 && p[2] > 150 && p[1] < 100, "pixel={p:?}");
    }

    #[test]
    fn zoom_crop_and_crosshair_run_within_interactive_budget() {
        let rgb = vec![96u8; 1280 * 720 * 3];
        let t0 = Instant::now();
        let (crop_jpeg, ..) =
            build_zoom_crop_jpeg_scaled(&rgb, 1280, 720, 620.0, 140.0, 0.16, 0.20, 2.0).unwrap();
        let crop_ms = t0.elapsed().as_millis();

        let t1 = Instant::now();
        let stamped = stamp_click_crosshair_on_jpeg(&crop_jpeg, 500.0, 500.0).unwrap();
        let stamp_ms = t1.elapsed().as_millis();

        assert!(!stamped.is_empty());
        // Even in unoptimized debug test mode, crop + stamp must stay well under 250ms
        assert!(crop_ms < 250, "crop took {crop_ms}ms");
        assert!(stamp_ms < 250, "stamp took {stamp_ms}ms");
    }
}
