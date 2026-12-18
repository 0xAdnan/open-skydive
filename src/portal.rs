use crate::brain::{MouseButton, NormPoint};
use crate::config::{ActionSpeed, Config};
use anyhow::{Context, Result, anyhow};
use ashpd::desktop::remote_desktop::{
    Axis, DeviceType, KeyState, NotifyKeyboardKeycodeOptions, NotifyKeyboardKeysymOptions,
    NotifyPointerAxisDiscreteOptions, NotifyPointerButtonOptions,
    NotifyPointerMotionAbsoluteOptions, RemoteDesktop, SelectDevicesOptions, StartOptions,
};
use ashpd::desktop::screencast::{
    CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType,
};
use ashpd::desktop::{CreateSessionOptions, PersistMode, Session};
use std::fs;
use std::os::fd::OwnedFd;
use std::os::unix::fs::PermissionsExt;
use std::time::Duration;
use tokio::time::sleep;
use tracing::{debug, info, warn};

/// Metadata returned when the combined RemoteDesktop + ScreenCast portal starts.
pub struct PortalPipeWireStream {
    pub fd: OwnedFd,
    pub node_id: u32,
    pub width: u32,
    pub height: u32,
}

/// Pure-Rust Wayland/GNOME/KDE desktop input + screen-capture portal controller.
/// Uses a single combined XDG Desktop Portal session with a persisted restore token
/// so the user only approves permissions once (zero root / zero uinput required).
pub struct DesktopPortal {
    remote: RemoteDesktop,
    session: Session<RemoteDesktop>,
    stream_node_id: u32,
    width: u32,
    height: u32,
    last_cursor: (f64, f64),
    speed: ActionSpeed,
}

impl DesktopPortal {
    pub async fn connect(speed: ActionSpeed) -> Result<(Self, PortalPipeWireStream)> {
        let saved_token = load_restore_token();
        if saved_token.is_some() {
            match Self::connect_once(speed, saved_token.as_deref()).await {
                Ok(res) => return Ok(res),
                Err(err) => {
                    warn!("Saved portal token did not grant full control ({err}); clearing token and requesting fresh permission");
                    clear_restore_token();
                }
            }
        }
        Self::connect_once(speed, None).await
    }

    async fn connect_once(
        speed: ActionSpeed,
        restore_token: Option<&str>,
    ) -> Result<(Self, PortalPipeWireStream)> {
        let remote = RemoteDesktop::new()
            .await
            .context("Failed to connect to org.freedesktop.portal.RemoteDesktop")?;
        let screencast = Screencast::new()
            .await
            .context("Failed to connect to org.freedesktop.portal.ScreenCast")?;

        if restore_token.is_some() {
            info!("Found saved XDG portal restore token; attempting silent reconnect");
        } else {
            info!("Requesting desktop permission via XDG Portal — make sure 'Allow remote interaction' is ON in the dialog!");
        }

        let session = remote
            .create_session(CreateSessionOptions::default())
            .await
            .context("RemoteDesktop CreateSession failed")?;

        let mut dev_opts = SelectDevicesOptions::default()
            .set_devices(DeviceType::KEYBOARD | DeviceType::POINTER)
            .set_persist_mode(PersistMode::ExplicitlyRevoked);
        if let Some(tok) = restore_token {
            dev_opts = dev_opts.set_restore_token(tok);
        }

        remote
            .select_devices(&session, dev_opts)
            .await
            .context("RemoteDesktop SelectDevices failed")?
            .response()
            .context("RemoteDesktop SelectDevices response failed")?;

        // Note: In a combined RemoteDesktop + ScreenCast session, persistence is owned by
        // RemoteDesktop::select_devices. Passing persist_mode/restore_token to ScreenCast::select_sources
        // causes xdg-desktop-portal-gnome to return InvalidArgument ("Remote desktop sessions cannot persist").
        let cast_opts = SelectSourcesOptions::default()
            .set_sources(SourceType::MONITOR)
            .set_cursor_mode(CursorMode::EMBEDDED)
            .set_multiple(false);

        screencast
            .select_sources(&session, cast_opts)
            .await
            .context("ScreenCast SelectSources failed")?
            .response()
            .context("ScreenCast SelectSources response failed")?;

        let selected = remote
            .start(&session, None, StartOptions::default())
            .await
            .context("RemoteDesktop Start failed")?
            .response()
            .context("User cancelled or portal rejected desktop permission")?;

        let granted = selected.devices();
        let has_kbd = granted.contains(DeviceType::KEYBOARD);
        let has_ptr = granted.contains(DeviceType::POINTER);

        if !has_kbd || !has_ptr {
            let _ = session.close().await;
            return Err(anyhow!(
                "GNOME portal granted screen view only (keyboard={has_kbd}, pointer={has_ptr}). In the Ubuntu Share popup, switch ON 'Allow remote interaction' (keyboard & pointer) before clicking Share!"
            ));
        }

        // Only persist the restore token once FULL keyboard + pointer control is actually granted!
        if let Some(new_token) = selected.restore_token() {
            if let Err(err) = save_restore_token(new_token) {
                warn!("Could not persist portal restore token: {err}");
            }
        }

        let stream = selected
            .streams()
            .first()
            .ok_or_else(|| anyhow!("Portal returned no monitor streams"))?;

        let node_id = stream.pipe_wire_node_id();
        let (width, height) = stream
            .size()
            .map(|(w, h)| (w.max(1) as u32, h.max(1) as u32))
            .unwrap_or((1920, 1080));

        let pw_fd = screencast
            .open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default())
            .await
            .context("OpenPipeWireRemote failed")?;

        info!(
            node_id,
            width,
            height,
            keyboard_granted = has_kbd,
            pointer_granted = has_ptr,
            "Connected to XDG RemoteDesktop + ScreenCast portal with full input control"
        );

        let portal = Self {
            remote,
            session,
            stream_node_id: node_id,
            width,
            height,
            last_cursor: ((width as f64) / 2.0, (height as f64) / 2.0),
            speed,
        };

        let stream_info = PortalPipeWireStream {
            fd: pw_fd,
            node_id,
            width,
            height,
        };

        Ok((portal, stream_info))
    }

    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    #[allow(dead_code)]
    pub fn set_speed(&mut self, speed: ActionSpeed) {
        self.speed = speed;
    }

    pub fn last_cursor(&self) -> (f64, f64) {
        self.last_cursor
    }

    pub async fn move_mouse_norm(&mut self, pt: NormPoint) -> Result<(f64, f64)> {
        let (target_x, target_y) = pt.to_screen(self.width, self.height);
        self.move_mouse_px(target_x, target_y).await?;
        Ok((target_x, target_y))
    }

    pub async fn move_mouse_px(&mut self, target_x: f64, target_y: f64) -> Result<()> {
        let steps = self.speed.cursor_steps().max(1);
        let (start_x, start_y) = self.last_cursor;

        for i in 1..=steps {
            let t = (i as f64) / (steps as f64);
            // Smooth ease-out curve for Deliberate/Balanced modes
            let eased = 1.0 - (1.0 - t) * (1.0 - t);
            let x = start_x + (target_x - start_x) * eased;
            let y = start_y + (target_y - start_y) * eased;

            self.remote
                .notify_pointer_motion_absolute(
                    &self.session,
                    self.stream_node_id,
                    x,
                    y,
                    NotifyPointerMotionAbsoluteOptions::default(),
                )
                .await
                .context("NotifyPointerMotionAbsolute failed")?;

            if steps > 1 {
                sleep(Duration::from_millis(8)).await;
            }
        }

        self.last_cursor = (target_x, target_y);
        Ok(())
    }

    pub async fn click_norm(
        &mut self,
        pt: NormPoint,
        button: MouseButton,
        double: bool,
    ) -> Result<(f64, f64)> {
        let pos = self.move_mouse_norm(pt).await?;
        sleep(Duration::from_millis(self.speed.step_delay_ms() / 2)).await;

        let code = button.evdev_code();
        let count = if double { 2 } else { 1 };
        for i in 0..count {
            self.remote
                .notify_pointer_button(
                    &self.session,
                    code,
                    KeyState::Pressed,
                    NotifyPointerButtonOptions::default(),
                )
                .await?;
            sleep(Duration::from_millis(24)).await;
            self.remote
                .notify_pointer_button(
                    &self.session,
                    code,
                    KeyState::Released,
                    NotifyPointerButtonOptions::default(),
                )
                .await?;
            if i + 1 < count {
                sleep(Duration::from_millis(60)).await;
            }
        }
        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
        Ok(pos)
    }

    pub async fn drag_norm(&mut self, from: NormPoint, to: NormPoint) -> Result<()> {
        self.move_mouse_norm(from).await?;
        sleep(Duration::from_millis(40)).await;
        self.remote
            .notify_pointer_button(
                &self.session,
                MouseButton::Left.evdev_code(),
                KeyState::Pressed,
                NotifyPointerButtonOptions::default(),
            )
            .await?;
        sleep(Duration::from_millis(50)).await;
        self.move_mouse_norm(to).await?;
        sleep(Duration::from_millis(40)).await;
        self.remote
            .notify_pointer_button(
                &self.session,
                MouseButton::Left.evdev_code(),
                KeyState::Released,
                NotifyPointerButtonOptions::default(),
            )
            .await?;
        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
        Ok(())
    }

    pub async fn scroll_norm(&mut self, pt: NormPoint, delta_x: i32, delta_y: i32) -> Result<()> {
        self.move_mouse_norm(pt).await?;
        if delta_y != 0 {
            self.remote
                .notify_pointer_axis_discrete(
                    &self.session,
                    Axis::Vertical,
                    delta_y,
                    NotifyPointerAxisDiscreteOptions::default(),
                )
                .await?;
        }
        if delta_x != 0 {
            self.remote
                .notify_pointer_axis_discrete(
                    &self.session,
                    Axis::Horizontal,
                    delta_x,
                    NotifyPointerAxisDiscreteOptions::default(),
                )
                .await?;
        }
        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
        Ok(())
    }

    pub async fn type_text(&self, text: &str, press_enter: bool) -> Result<()> {
        // For longer text or multi-line strings, use Wayland wl-copy (stdin) + Ctrl+V for instant entry
        if text.chars().count() > 24 && crate::voice::which_exists("wl-copy") {
            if let Ok(mut child) = std::process::Command::new("wl-copy")
                .stdin(std::process::Stdio::piped())
                .stdout(std::process::Stdio::null())
                .stderr(std::process::Stdio::null())
                .spawn()
            {
                if let Some(mut stdin) = child.stdin.take() {
                    use std::io::Write;
                    if stdin.write_all(text.as_bytes()).is_ok() {
                        drop(stdin);
                        let _ = child.wait();
                        sleep(Duration::from_millis(30)).await;
                        self.press_key_combo("ctrl+v").await?;
                        if press_enter {
                            self.tap_keysym(0xff0d).await?;
                        }
                        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
                        return Ok(());
                    }
                }
            }
        }

        let delay = Duration::from_millis(self.speed.key_delay_ms());
        for ch in text.chars() {
            if let Some(keysym) = char_to_keysym(ch) {
                self.tap_keysym(keysym).await?;
                sleep(delay).await;
            } else {
                debug!("Skipping unmapped char in type_text: {ch:?}");
            }
        }
        if press_enter {
            self.tap_keysym(0xff0d).await?; // XK_Return
        }
        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
        Ok(())
    }

    pub async fn press_key_combo(&self, combo: &str) -> Result<()> {
        let parts: Vec<&str> = combo
            .split('+')
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();
        if parts.is_empty() {
            return Ok(());
        }

        // Prefer Linux Evdev keycodes for shortcuts so GNOME Mutter executes compositor-level
        // shortcuts like Super+H (minimize), Alt+F4 (close), Alt+Tab, and Super+Up reliably.
        let evdev_codes: Option<Vec<i32>> = parts.iter().map(|p| name_to_evdev_keycode(p)).collect();
        if let Some(codes) = evdev_codes {
            for &code in &codes {
                self.remote
                    .notify_keyboard_keycode(
                        &self.session,
                        code,
                        KeyState::Pressed,
                        NotifyKeyboardKeycodeOptions::default(),
                    )
                    .await
                    .with_context(|| format!("NotifyKeyboardKeycode press failed for '{combo}'"))?;
                sleep(Duration::from_millis(18)).await;
            }
            for &code in codes.iter().rev() {
                self.remote
                    .notify_keyboard_keycode(
                        &self.session,
                        code,
                        KeyState::Released,
                        NotifyKeyboardKeycodeOptions::default(),
                    )
                    .await
                    .with_context(|| format!("NotifyKeyboardKeycode release failed for '{combo}'"))?;
                sleep(Duration::from_millis(18)).await;
            }
            sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
            return Ok(());
        }

        // Fallback to X11 keysyms for keys without a direct evdev mapping
        let mut keysyms = Vec::with_capacity(parts.len());
        for part in &parts {
            let sym = name_to_keysym(part)
                .ok_or_else(|| anyhow!("Unknown key name in combo '{combo}': '{part}'"))?;
            keysyms.push(sym);
        }

        for &sym in &keysyms {
            self.remote
                .notify_keyboard_keysym(
                    &self.session,
                    sym,
                    KeyState::Pressed,
                    NotifyKeyboardKeysymOptions::default(),
                )
                .await
                .with_context(|| format!("NotifyKeyboardKeysym press failed for '{combo}'"))?;
            sleep(Duration::from_millis(15)).await;
        }
        for &sym in keysyms.iter().rev() {
            self.remote
                .notify_keyboard_keysym(
                    &self.session,
                    sym,
                    KeyState::Released,
                    NotifyKeyboardKeysymOptions::default(),
                )
                .await
                .with_context(|| format!("NotifyKeyboardKeysym release failed for '{combo}'"))?;
            sleep(Duration::from_millis(15)).await;
        }
        sleep(Duration::from_millis(self.speed.step_delay_ms())).await;
        Ok(())
    }

    async fn tap_keysym(&self, keysym: i32) -> Result<()> {
        self.remote
            .notify_keyboard_keysym(
                &self.session,
                keysym,
                KeyState::Pressed,
                NotifyKeyboardKeysymOptions::default(),
            )
            .await?;
        sleep(Duration::from_millis(8)).await;
        self.remote
            .notify_keyboard_keysym(
                &self.session,
                keysym,
                KeyState::Released,
                NotifyKeyboardKeysymOptions::default(),
            )
            .await?;
        Ok(())
    }

    pub async fn close(self) -> Result<()> {
        self.session.close().await?;
        Ok(())
    }
}

pub fn clear_restore_token() {
    if let Ok(path) = Config::portal_token_path() {
        let _ = fs::remove_file(path);
    }
}

fn load_restore_token() -> Option<String> {
    let path = Config::portal_token_path().ok()?;
    let raw = fs::read_to_string(path).ok()?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn save_restore_token(token: &str) -> Result<()> {
    let dir = Config::data_dir()?;
    fs::create_dir_all(&dir)?;
    let _ = fs::set_permissions(&dir, fs::Permissions::from_mode(0o700));
    let path = Config::portal_token_path()?;
    fs::write(&path, token)?;
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600))?;
    Ok(())
}

/// Map key names to Linux input-event-codes (evdev) for compositor-level shortcuts on Wayland/Mutter.
fn name_to_evdev_keycode(name: &str) -> Option<i32> {
    match name.to_lowercase().as_str() {
        "escape" | "esc" => Some(1),
        "1" => Some(2),
        "2" => Some(3),
        "3" => Some(4),
        "4" => Some(5),
        "5" => Some(6),
        "6" => Some(7),
        "7" => Some(8),
        "8" => Some(9),
        "9" => Some(10),
        "0" => Some(11),
        "minus" | "-" => Some(12),
        "equal" | "=" => Some(13),
        "backspace" => Some(14),
        "tab" => Some(15),
        "q" => Some(16),
        "w" => Some(17),
        "e" => Some(18),
        "r" => Some(19),
        "t" => Some(20),
        "y" => Some(21),
        "u" => Some(22),
        "i" => Some(23),
        "o" => Some(24),
        "p" => Some(25),
        "[" => Some(26),
        "]" => Some(27),
        "return" | "enter" => Some(28),
        "ctrl" | "control" | "control_l" => Some(29),
        "a" => Some(30),
        "s" => Some(31),
        "d" => Some(32),
        "f" => Some(33),
        "g" => Some(34),
        "h" => Some(35),
        "j" => Some(36),
        "k" => Some(37),
        "l" => Some(38),
        ";" => Some(39),
        "'" => Some(40),
        "`" => Some(41),
        "shift" | "shift_l" => Some(42),
        "\\" => Some(43),
        "z" => Some(44),
        "x" => Some(45),
        "c" => Some(46),
        "v" => Some(47),
        "b" => Some(48),
        "n" => Some(49),
        "m" => Some(50),
        "," => Some(51),
        "." => Some(52),
        "/" | "slash" => Some(53),
        "shift_r" => Some(54),
        "alt" | "alt_l" | "option" => Some(56),
        "space" => Some(57),
        "f1" => Some(59),
        "f2" => Some(60),
        "f3" => Some(61),
        "f4" => Some(62),
        "f5" => Some(63),
        "f6" => Some(64),
        "f7" => Some(65),
        "f8" => Some(66),
        "f9" => Some(67),
        "f10" => Some(68),
        "f11" => Some(87),
        "f12" => Some(88),
        "control_r" => Some(97),
        "alt_r" => Some(100),
        "home" => Some(102),
        "up" | "arrowup" => Some(103),
        "pageup" | "page_up" | "prior" => Some(104),
        "left" | "arrowleft" => Some(105),
        "right" | "arrowright" => Some(106),
        "end" => Some(107),
        "down" | "arrowdown" => Some(108),
        "pagedown" | "page_down" | "next" => Some(109),
        "insert" => Some(110),
        "delete" | "del" => Some(111),
        "super" | "super_l" | "meta" | "cmd" | "win" => Some(125),
        _ => None,
    }
}

/// Convert a Unicode character to an X11 keysym (standard XKB Unicode encoding for non-ASCII).
fn char_to_keysym(ch: char) -> Option<i32> {
    match ch {
        '\n' | '\r' => Some(0xff0d),
        '\t' => Some(0xff09),
        '\u{0020}'..='\u{007e}' => Some(ch as i32),
        c if (c as u32) >= 0x0100 => Some((0x0100_0000 | (c as u32)) as i32),
        _ => None,
    }
}

/// Map human-friendly key names (e.g. "ctrl", "Return", "Tab", "Escape", "F5", "a") to X11 keysyms.
fn name_to_keysym(name: &str) -> Option<i32> {
    match name.to_lowercase().as_str() {
        "ctrl" | "control" | "control_l" => Some(0xffe3),
        "control_r" => Some(0xffe4),
        "shift" | "shift_l" => Some(0xffe1),
        "shift_r" => Some(0xffe2),
        "alt" | "alt_l" | "option" => Some(0xffe9),
        "alt_r" => Some(0xffea),
        "super" | "super_l" | "meta" | "cmd" | "win" => Some(0xffeb),
        "return" | "enter" => Some(0xff0d),
        "tab" => Some(0xff09),
        "backspace" => Some(0xff08),
        "escape" | "esc" => Some(0xff1b),
        "space" => Some(0x0020),
        "delete" | "del" => Some(0xffff),
        "insert" => Some(0xff63),
        "home" => Some(0xff50),
        "end" => Some(0xff57),
        "pageup" | "page_up" | "prior" => Some(0xff55),
        "pagedown" | "page_down" | "next" => Some(0xff56),
        "left" | "arrowleft" => Some(0xff51),
        "up" | "arrowup" => Some(0xff52),
        "right" | "arrowright" => Some(0xff53),
        "down" | "arrowdown" => Some(0xff54),
        "f1" => Some(0xffbe),
        "f2" => Some(0xffbf),
        "f3" => Some(0xffc0),
        "f4" => Some(0xffc1),
        "f5" => Some(0xffc2),
        "f6" => Some(0xffc3),
        "f7" => Some(0xffc4),
        "f8" => Some(0xffc5),
        "f9" => Some(0xffc6),
        "f10" => Some(0xffc7),
        "f11" => Some(0xffc8),
        "f12" => Some(0xffc9),
        "plus" => Some(0x002b),
        "minus" => Some(0x002d),
        "slash" => Some(0x002f),
        s if s.chars().count() == 1 => char_to_keysym(name.chars().next()?),
        _ => None,
    }
}
