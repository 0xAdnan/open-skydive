const { app, BrowserWindow, ipcMain, Tray, Menu, nativeImage } = require("electron");
const path = require("path");
const fs = require("fs");
const os = require("os");
const { spawn, execFile } = require("child_process");

let mainWindow = null;
let tray = null;
let engineProc = null;
let isQuitting = false;

function resolveEngineBinary() {
  // 1. Packaged app extraResources/bin/open-skydive
  if (app.isPackaged) {
    const bundled = path.join(process.resourcesPath, "bin", "open-skydive");
    if (fs.existsSync(bundled)) return bundled;
  }
  // 2. Local repo release build (development)
  const devBin = path.resolve(__dirname, "..", "target", "release", "open-skydive");
  if (fs.existsSync(devBin)) return devBin;
  // 3. Staged desktop resource
  const staged = path.resolve(__dirname, "resources", "bin", "linux-x64", "open-skydive");
  if (fs.existsSync(staged)) return staged;
  // 4. User PATH fallback
  const localBin = path.join(os.homedir(), ".local", "bin", "open-skydive");
  if (fs.existsSync(localBin)) return localBin;
  return "open-skydive";
}

function configPath() {
  const xdg = process.env.XDG_CONFIG_HOME || path.join(os.homedir(), ".config");
  return path.join(xdg, "open-skydive", "config.toml");
}

function triggersPath() {
  const xdg = process.env.XDG_CONFIG_HOME || path.join(os.homedir(), ".config");
  return path.join(xdg, "open-skydive", "triggers.json");
}

function execBinary(bin, args, timeoutMs = 15000) {
  return new Promise((resolve) => {
    execFile(bin, args, { timeout: timeoutMs }, (err, stdout, stderr) => {
      resolve({
        ok: !err,
        stdout: (stdout || "").toString(),
        stderr: (stderr || "").toString(),
        error: err ? err.message : null,
      });
    });
  });
}

function sendToRenderer(channel, payload) {
  if (mainWindow && !mainWindow.isDestroyed()) {
    mainWindow.webContents.send(channel, payload);
  }
}

function parseConfigToml(raw) {
  const getStr = (key, fallback = "") => {
    const m = raw.match(new RegExp(`^${key}\\s*=\\s*"([^"]*)"`, "m"));
    return m ? m[1] : fallback;
  };
  const getBool = (key, fallback = false) => {
    const m = raw.match(new RegExp(`^${key}\\s*=\\s*(true|false)`, "m"));
    return m ? m[1] === "true" : fallback;
  };
  const apiKey = getStr("api_key", "");
  return {
    provider: getStr("provider", "gemini"),
    local_base_url: getStr("base_url", "http://127.0.0.1:11434/v1"),
    action_speed: getStr("action_speed", "balanced"),
    voice_source: getStr("voice_source", "directmic"),
    custom_instructions: getStr("custom_instructions", ""),
    model: getStr("model", "gemini-4-live"),
    play_audio_replies: getBool("play_audio_replies", false),
    overlay_enabled: getBool("enabled", true),
    // Never send the raw API key to the renderer DOM
    api_key_configured: apiKey.length >= 20 || Boolean(process.env.GEMINI_API_KEY),
    api_key_suffix: apiKey.length >= 4 ? apiKey.slice(-4) : "",
  };
}

function updateTomlKey(raw, key, valueLiteral) {
  const re = new RegExp(`^#?\\s*${key}\\s*=.*$`, "m");
  if (re.test(raw)) {
    return raw.replace(re, `${key} = ${valueLiteral}`);
  }
  return `${raw.trimEnd()}\n${key} = ${valueLiteral}\n`;
}

function escapeTomlString(s) {
  return JSON.stringify(String(s || ""));
}

function createWindow() {
  const iconPath = app.isPackaged
    ? path.join(process.resourcesPath, "icon.png")
    : path.join(__dirname, "build", "icon.png");

  mainWindow = new BrowserWindow({
    width: 960,
    height: 680,
    minWidth: 760,
    minHeight: 540,
    title: "Open Skydive",
    icon: fs.existsSync(iconPath) ? iconPath : undefined,
    backgroundColor: "#090d16",
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, "preload.cjs"),
      contextIsolation: true,
      nodeIntegration: false,
      sandbox: true,
      webSecurity: true,
    },
  });

  mainWindow.loadFile(path.join(__dirname, "renderer", "index.html"));

  mainWindow.on("close", (e) => {
    if (!isQuitting && tray) {
      e.preventDefault();
      mainWindow.hide();
    }
  });
}

function createTray() {
  const iconPath = app.isPackaged
    ? path.join(process.resourcesPath, "icon.png")
    : path.join(__dirname, "build", "icon.png");
  if (!fs.existsSync(iconPath)) return;

  const icon = nativeImage.createFromPath(iconPath).resize({ width: 22, height: 22 });
  tray = new Tray(icon);
  tray.setToolTip("Open Skydive — Live Linux AI Co-Pilot");
  refreshTrayMenu();
  tray.on("click", () => {
    if (mainWindow) {
      mainWindow.show();
      mainWindow.focus();
    }
  });
}

function refreshTrayMenu() {
  if (!tray) return;
  const running = Boolean(engineProc);
  const menu = Menu.buildFromTemplate([
    {
      label: "Open Skydive Window",
      click: () => {
        if (mainWindow) {
          mainWindow.show();
          mainWindow.focus();
        }
      },
    },
    { type: "separator" },
    {
      label: running ? "Stop Live Session" : "Start Live Session",
      click: () => {
        if (running) {
          stopEngine();
        } else {
          startEngine({ speak: false });
        }
      },
    },
    { type: "separator" },
    {
      label: "Quit Open Skydive",
      click: () => {
        isQuitting = true;
        stopEngine();
        app.quit();
      },
    },
  ]);
  tray.setContextMenu(menu);
}

function startEngine(opts = {}) {
  if (engineProc) return { ok: true, alreadyRunning: true };
  const bin = resolveEngineBinary();
  const args = ["run"];
  if (opts.speak) args.push("--speak");
  if (opts.voice && ["whisper", "sherpa", "auto", "earlybird", "hex", "directmic", "disabled"].includes(opts.voice)) {
    args.push("--voice", opts.voice);
  }
  if (opts.speed && ["deliberate", "balanced", "fast"].includes(opts.speed)) {
    args.push("--speed", opts.speed);
  }
  if (opts.noOverlay) args.push("--no-overlay");

  engineProc = spawn(bin, args, {
    stdio: ["pipe", "pipe", "pipe"],
    env: { ...process.env },
  });

  sendToRenderer("engine:state", { running: true });
  refreshTrayMenu();

  const handleChunk = (stream, buf) => {
    const text = buf.toString("utf8");
    for (const line of text.split(/\r?\n/)) {
      const clean = line.trim();
      if (clean) {
        sendToRenderer("engine:log", { stream, line: clean, ts: Date.now() });
      }
    }
  };

  engineProc.stdout.on("data", (d) => handleChunk("stdout", d));
  engineProc.stderr.on("data", (d) => handleChunk("stderr", d));

  engineProc.on("exit", (code, signal) => {
    engineProc = null;
    sendToRenderer("engine:state", { running: false, code, signal });
    refreshTrayMenu();
  });

  engineProc.on("error", (err) => {
    engineProc = null;
    sendToRenderer("engine:log", {
      stream: "stderr",
      line: `Failed starting engine (${bin}): ${err.message}`,
      ts: Date.now(),
    });
    sendToRenderer("engine:state", { running: false });
    refreshTrayMenu();
  });

  return { ok: true };
}

function stopEngine() {
  if (!engineProc) return { ok: true };
  try {
    engineProc.kill("SIGINT");
    setTimeout(() => {
      if (engineProc) {
        try {
          engineProc.kill("SIGTERM");
        } catch {}
      }
    }, 1500);
  } catch {}
  return { ok: true };
}

// --- IPC Handlers ---
ipcMain.handle("engine:start", (_ev, opts) => startEngine(opts));
ipcMain.handle("engine:stop", () => stopEngine());
ipcMain.handle("engine:status", () => ({ running: Boolean(engineProc), binary: resolveEngineBinary() }));
ipcMain.handle("engine:sendText", (_ev, text) => {
  if (!engineProc || !engineProc.stdin) return { ok: false, error: "Session not running" };
  const clean = String(text || "").replace(/[\r\n]+/g, " ").trim();
  if (!clean) return { ok: false };
  engineProc.stdin.write(`${clean}\n`);
  return { ok: true };
});

ipcMain.handle("system:doctor", async () => {
  const bin = resolveEngineBinary();
  return execBinary(bin, ["doctor"]);
});

ipcMain.handle("system:setup", async () => {
  const bin = resolveEngineBinary();
  return execBinary(bin, ["setup"]);
});

ipcMain.handle("system:resetPortal", async () => {
  const bin = resolveEngineBinary();
  return execBinary(bin, ["reset-portal"]);
});

ipcMain.handle("hex:status", async () => {
  const bin = resolveEngineBinary();
  return execBinary(bin, ["hex-status"]);
});

ipcMain.handle("hex:start", async () => {
  const hexBin = path.join(os.homedir(), ".local", "bin", "hex");
  const target = fs.existsSync(hexBin) ? hexBin : "hex";
  return execBinary(target, ["start"], 20000);
});

ipcMain.handle("config:read", async () => {
  const p = configPath();
  if (!fs.existsSync(p)) {
    const bin = resolveEngineBinary();
    await execBinary(bin, ["config", "init"]);
  }
  const raw = fs.existsSync(p) ? fs.readFileSync(p, "utf8") : "";
  return parseConfigToml(raw);
});

ipcMain.handle("config:save", async (_ev, patch) => {
  const p = configPath();
  if (!fs.existsSync(p)) {
    const bin = resolveEngineBinary();
    await execBinary(bin, ["config", "init"]);
  }
  fs.mkdirSync(path.dirname(p), { recursive: true, mode: 0o700 });
  let raw = fs.existsSync(p) ? fs.readFileSync(p, "utf8") : "";

  if (patch.provider) raw = updateTomlKey(raw, "provider", escapeTomlString(patch.provider));
  if (patch.action_speed) raw = updateTomlKey(raw, "action_speed", escapeTomlString(patch.action_speed));
  if (patch.voice_source) raw = updateTomlKey(raw, "voice_source", escapeTomlString(patch.voice_source));
  if (typeof patch.custom_instructions === "string") {
    raw = updateTomlKey(raw, "custom_instructions", escapeTomlString(patch.custom_instructions));
  }
  if (patch.model) raw = updateTomlKey(raw, "model", escapeTomlString(patch.model));
  if (patch.local_base_url) {
    if (!raw.includes("[local_brain]")) {
      raw += `\n[local_brain]\nbase_url = ${escapeTomlString(patch.local_base_url)}\nmodel = ${escapeTomlString(patch.model || "qwen3-vl:8b")}\n`;
    } else {
      raw = updateTomlKey(raw, "base_url", escapeTomlString(patch.local_base_url));
    }
  }
  if (typeof patch.play_audio_replies === "boolean") {
    raw = updateTomlKey(raw, "play_audio_replies", patch.play_audio_replies ? "true" : "false");
  }
  if (typeof patch.api_key === "string" && patch.api_key.trim().length >= 20) {
    raw = updateTomlKey(raw, "api_key", escapeTomlString(patch.api_key.trim()));
  }

  fs.writeFileSync(p, raw, { mode: 0o600 });
  fs.chmodSync(p, 0o600);
  return parseConfigToml(raw);
});

ipcMain.handle("triggers:list", () => {
  const p = triggersPath();
  if (!fs.existsSync(p)) return [];
  try {
    return JSON.parse(fs.readFileSync(p, "utf8"));
  } catch {
    return [];
  }
});

ipcMain.handle("triggers:delete", (_ev, id) => {
  const p = triggersPath();
  if (!fs.existsSync(p)) return [];
  try {
    const list = JSON.parse(fs.readFileSync(p, "utf8"));
    const next = list.filter((r) => r.id !== id);
    fs.writeFileSync(p, JSON.stringify(next, null, 2), { mode: 0o600 });
    fs.chmodSync(p, 0o600);
    return next;
  } catch {
    return [];
  }
});

app.whenReady().then(() => {
  createWindow();
  createTray();
});

app.on("before-quit", () => {
  isQuitting = true;
  stopEngine();
});

app.on("window-all-closed", () => {
  if (isQuitting) app.quit();
});
