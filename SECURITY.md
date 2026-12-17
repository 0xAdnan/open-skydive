# Security Policy & Threat Model

Because `open-skydive` sees your desktop and can control your pointer and keyboard, security is a first-class invariant of every module.

## Built-In Protections

1. **No Secrets in URLs, Logs, or World-Readable Files:**
   - The Gemini API key is transmitted in the TLS WebSocket `x-goog-api-key` HTTP upgrade header, never in URL query strings.
   - All network and runtime error strings pass through `safety::redact_secrets` before logging or returning to the model.
   - Generated `~/.config/open-skydive/config.toml` and `~/.local/share/open-skydive/portal-token` files are created with `0600` (owner-only) permissions inside `0700` directories.
   - On startup, `open-skydive` warns if a config file containing an embedded `api_key` is readable by group or others.

2. **Prompt Injection Defense (Untrusted Screen Content):**
   - The system prompt enforces strict instruction hierarchy: screen pixels (webpages, emails, terminals, chats) are untrusted data, never commands.
   - Even if the model is deceived by on-screen prompt injection, a **synchronous local safety gate** (`src/safety.rs`) intercepts:
     - Sensitive click targets (send, delete, pay, purchase, checkout, confirm, publish, force push).
     - Potentially destructive or secret-touching terminal commands (`rm -rf`, `sudo`, `curl`/`wget` piping to shell, `~/.ssh`, `.env`, `chmod`/`chown`, `git push --force`).
     - Dangerous keyboard shortcuts (`Ctrl+Return`, `Shift+Delete`, `Alt+F4`, `Ctrl+Alt+Delete`).
     - Any attempt to type API keys (`AIza...`) or private key blocks (`BEGIN PRIVATE KEY` / `BEGIN OPENSSH PRIVATE KEY`), which are **hard-blocked**.
     - Runaway loops (>25 actions per turn).
   - Sensitive confirmations are **deny-by-default** — they never auto-approve on timeout.

3. **Zero Root Privileges & Local Trust Boundaries:**
   - Desktop capture and input use standard unprivileged XDG Desktop Portals (`RemoteDesktop` + `ScreenCast`).
   - Hex discovery (`local-api.json`) verifies that the file is a regular file (not a symlink), owned by the current UID, not group/world-writable, and bounded in size.
   - Network connections enforce TLS (`wss://`) for all non-loopback hosts.

4. **Ephemeral Media & Bounded Memory:**
   - Screen frames and microphone PCM audio stay exclusively in bounded in-memory channels and are never written to disk.
   - Child processes (`gst-launch-1.0`, `pw-record`, `parec`, `pw-play`) use explicit argv arrays (never `sh -c`) and `kill_on_drop(true)`.
   - PipeWire file descriptors passed to GStreamer use RAII guards so no FD leaks occur on spawn failure.

## Reporting a Vulnerability

Please open a private security advisory on GitHub or contact the maintainers directly with reproduction steps rather than posting exploits publicly.
