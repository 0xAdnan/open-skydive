// Tauri v2 IPC bridge (zero bundler, works directly with withGlobalTauri: true)
const invoke = (cmd, args) => window.__TAURI__.core.invoke(cmd, args);
const listen = (ev, cb) => window.__TAURI__.event.listen(ev, (e) => cb(e.payload));

const api = {
  start: (opts) => invoke("engine_start", { opts }),
  stop: () => invoke("engine_stop"),
  status: () => invoke("engine_status"),
  sendText: (text) => invoke("engine_send_text", { text }),
  doctor: () => invoke("system_doctor"),
  setup: () => invoke("system_setup"),
  resetPortal: () => invoke("system_reset_portal"),
  hexStatus: () => invoke("hex_status"),
  hexStart: () => invoke("hex_start"),
  readConfig: () => invoke("config_read"),
  saveConfig: (patch) => invoke("config_save", { patch }),
  listTriggers: () => invoke("triggers_list"),
  deleteTrigger: (id) => invoke("triggers_delete", { id }),
  onState: (cb) => listen("engine:state", cb),
  onLog: (cb) => listen("engine:log", cb),
};

const logBox = document.getElementById("log-box");
const toggleBtn = document.getElementById("toggle-btn");
const brandDot = document.getElementById("brand-dot");
const hexPill = document.getElementById("hex-pill");
const optSpeak = document.getElementById("opt-speak");

let running = false;

function appendLog(line) {
  const div = document.createElement("div");
  div.className = "log-line";
  if (line.includes("[Heard]") || line.includes("[Voice]") || line.includes("[Hex Voice]")) div.classList.add("heard");
  else if (line.includes("[Trigger")) div.classList.add("trigger");
  else if (line.includes("[Action ERR]") || line.includes("WARN") || line.includes("Error")) div.classList.add("err");
  else if (line.includes("[Action") || line.includes("[FastPath]")) div.classList.add("action");
  div.textContent = line;
  logBox.appendChild(div);
  while (logBox.children.length > 300) logBox.removeChild(logBox.firstChild);
  logBox.scrollTop = logBox.scrollHeight;
}

function setRunning(state) {
  running = state;
  toggleBtn.textContent = running ? "Stop Live Session" : "Start Live Session";
  toggleBtn.classList.toggle("stop", running);
  brandDot.classList.toggle("live", running);
}

for (const btn of document.querySelectorAll(".nav-btn")) {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "triggers") loadTriggers();
    if (btn.dataset.tab === "doctor") loadDoctor();
  });
}

toggleBtn.addEventListener("click", async () => {
  if (running) {
    await api.stop();
  } else {
    appendLog("Starting Open Skydive live session…");
    await api.start({ speak: optSpeak.checked });
  }
});

document.getElementById("prompt-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const input = document.getElementById("prompt-input");
  const text = input.value.trim();
  if (!text) return;
  input.value = "";
  appendLog(`[You] ${text}`);
  const res = await api.sendText(text);
  if (!res.ok) appendLog(`[Error] ${res.error || "Start a live session first"}`);
});

async function loadConfig() {
  const cfg = await api.readConfig();
  document.getElementById("cfg-provider").value = cfg.provider || "local";
  document.getElementById("cfg-local-url").value = cfg.local_base_url || "http://127.0.0.1:11434/v1";
  document.getElementById("cfg-model").value = cfg.model || "qwen3-vl:8b-instruct";
  document.getElementById("cfg-voice").value = cfg.voice_source || "whisper";
  document.getElementById("cfg-whisper-url").value = cfg.whisper_url || "http://127.0.0.1:11436/inference";
  document.getElementById("cfg-speed").value = cfg.action_speed || "balanced";
  document.getElementById("cfg-zoom-refine").checked = cfg.zoom_refine !== false;
  document.getElementById("cfg-instructions").value = cfg.custom_instructions || "";
  optSpeak.checked = Boolean(cfg.play_audio_replies);
  document.getElementById("key-status").textContent = cfg.api_key_configured
    ? `(configured …${cfg.api_key_suffix})`
    : "(not set)";
}

document.getElementById("settings-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const keyInput = document.getElementById("cfg-api-key");
  const patch = {
    provider: document.getElementById("cfg-provider").value,
    local_base_url: document.getElementById("cfg-local-url").value.trim(),
    model: document.getElementById("cfg-model").value.trim(),
    voice_source: document.getElementById("cfg-voice").value,
    whisper_url: document.getElementById("cfg-whisper-url").value.trim(),
    zoom_refine: document.getElementById("cfg-zoom-refine").checked,
    action_speed: document.getElementById("cfg-speed").value,
    custom_instructions: document.getElementById("cfg-instructions").value,
    play_audio_replies: optSpeak.checked,
  };
  if (keyInput.value.trim()) {
    patch.api_key = keyInput.value.trim();
    keyInput.value = "";
  }
  await api.saveConfig(patch);
  await loadConfig();
  const toast = document.getElementById("save-toast");
  toast.textContent = "Saved (0600)!";
  setTimeout(() => (toast.textContent = ""), 2500);
});

async function loadTriggers() {
  const list = await api.listTriggers();
  const el = document.getElementById("triggers-list");
  el.innerHTML = "";
  if (!list.length) {
    el.innerHTML = `<div class="muted">No saved triggers yet. While live, say "When I snap my finger, close the tab" or "When I clap, mute".</div>`;
    return;
  }
  for (const r of list) {
    const card = document.createElement("div");
    card.className = "trigger-card";
    const info = document.createElement("div");
    const kind = document.createElement("span");
    kind.className = "trigger-kind";
    kind.textContent = r.kind === "phrase" ? `phrase: "${r.phrase || ""}"` : r.kind;
    const label = document.createElement("span");
    label.textContent = r.label;
    info.appendChild(kind);
    info.appendChild(label);

    const del = document.createElement("button");
    del.className = "btn-danger";
    del.textContent = "Remove";
    del.addEventListener("click", async () => {
      await api.deleteTrigger(r.id);
      loadTriggers();
    });

    card.appendChild(info);
    card.appendChild(del);
    el.appendChild(card);
  }
}

async function loadDoctor() {
  const out = document.getElementById("doctor-out");
  out.textContent = "Running diagnostics…";
  const res = await api.doctor();
  out.textContent = (res.stdout || res.stderr || res.error || "").trim();
  refreshHexPill();
}

async function refreshHexPill() {
  const res = await api.hexStatus();
  const ok = (res.stdout || "").includes("Live /streams  : true");
  hexPill.textContent = ok ? "Voice: Hex /streams" : "Voice: Whisper / Local";
  hexPill.classList.toggle("ok", ok);
}

document.getElementById("refresh-triggers-btn").addEventListener("click", loadTriggers);
document.getElementById("refresh-doctor-btn").addEventListener("click", loadDoctor);
document.getElementById("start-hex-btn").addEventListener("click", async () => {
  const out = document.getElementById("doctor-out");
  out.textContent = "Starting Hex background service…";
  const res = await api.hexStart();
  out.textContent = `${res.stdout}\n${res.stderr}`.trim() || "Started Hex";
  setTimeout(loadDoctor, 1500);
});
document.getElementById("run-setup-btn").addEventListener("click", async () => {
  const out = document.getElementById("doctor-out");
  out.textContent = "Running Linux setup…";
  const res = await api.setup();
  out.textContent = `${res.stdout}\n${res.stderr}`.trim();
});
document.getElementById("reset-portal-btn").addEventListener("click", async () => {
  const res = await api.resetPortal();
  document.getElementById("doctor-out").textContent = res.stdout || "Cleared portal token.";
});

api.onState((d) => setRunning(Boolean(d.running)));
api.onLog((d) => appendLog(d.line));

(async () => {
  const st = await api.status();
  setRunning(st.running);
  await loadConfig();
  await refreshHexPill();
})();
