const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const { execFile } = require("node:child_process");

const desktopDir = path.resolve(__dirname, "..");
const repoDir = path.resolve(desktopDir, "..");

function execAsync(bin, args, env) {
  return new Promise((resolve, reject) => {
    execFile(bin, args, { env, timeout: 15000 }, (err, stdout, stderr) => {
      if (err) {
        err.stdout = stdout;
        err.stderr = stderr;
        reject(err);
      } else {
        resolve({ stdout: String(stdout), stderr: String(stderr) });
      }
    });
  });
}

test("Tauri v2 IPC contract: every frontend invoke() has a registered #[tauri::command]", () => {
  const appJs = fs.readFileSync(path.join(desktopDir, "renderer", "app.js"), "utf8");
  const mainRs = fs.readFileSync(path.join(desktopDir, "src-tauri", "src", "main.rs"), "utf8");

  const invoked = [...appJs.matchAll(/invoke\("([^"]+)"/g)].map((m) => m[1]);
  const handlerBlock = mainRs.match(/generate_handler!\[([\s\S]*?)\]/)?.[1] || "";
  const registered = new Set(
    handlerBlock
      .split(",")
      .map((s) => s.trim())
      .filter(Boolean)
  );

  assert.ok(invoked.length >= 10, `expected >=10 Tauri commands, got ${invoked.length}`);
  for (const cmd of invoked) {
    assert.ok(
      registered.has(cmd),
      `renderer invokes "${cmd}" but src-tauri/src/main.rs does not register it in generate_handler![]`
    );
  }
});

test("Tauri v2 security hardening, CSP, capabilities, and 0600 secret hygiene", () => {
  const conf = JSON.parse(
    fs.readFileSync(path.join(desktopDir, "src-tauri", "tauri.conf.json"), "utf8")
  );
  const caps = JSON.parse(
    fs.readFileSync(path.join(desktopDir, "src-tauri", "capabilities", "default.json"), "utf8")
  );
  const coreRs = fs.readFileSync(path.join(desktopDir, "src-tauri", "src", "core.rs"), "utf8");

  assert.equal(conf.app.withGlobalTauri, true);
  assert.match(conf.app.security.csp, /default-src 'self'/);
  assert.equal(conf.build.frontendDist, "../renderer");
  assert.ok(caps.permissions.includes("core:default"));
  assert.ok(caps.permissions.includes("core:event:default"));
  assert.match(coreRs, /0o600/);
  assert.match(coreRs, /whisper_url/);
  assert.match(coreRs, /zoom_refine/);
});

test("Renderer HTML and app.js reference valid element IDs and Tauri events", () => {
  const html = fs.readFileSync(path.join(desktopDir, "renderer", "index.html"), "utf8");
  const appJs = fs.readFileSync(path.join(desktopDir, "renderer", "app.js"), "utf8");
  const mainRs = fs.readFileSync(path.join(desktopDir, "src-tauri", "src", "main.rs"), "utf8");

  const staticIds = [...appJs.matchAll(/getElementById\("([^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(staticIds.length >= 8);
  for (const id of staticIds) {
    assert.ok(
      html.includes(`id="${id}"`),
      `renderer/app.js queries #${id} which is missing from renderer/index.html`
    );
  }

  for (const ev of ["engine:state", "engine:log"]) {
    assert.ok(appJs.includes(`"${ev}"`), `app.js should listen to ${ev}`);
    assert.ok(mainRs.includes(`"${ev}"`), `main.rs should emit ${ev}`);
  }
});

test("Desktop-to-engine E2E: spawns open-skydive binary with isolated config & checks 0600 permissions", async () => {
  const releaseBin = path.join(repoDir, "target", "release", "open-skydive");
  const debugBin = path.join(repoDir, "target", "debug", "open-skydive");
  const bin = fs.existsSync(releaseBin) ? releaseBin : debugBin;
  assert.ok(fs.existsSync(bin), "Expected compiled open-skydive binary in target/release or target/debug");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "open-skydive-tauri-e2e-"));
  const env = {
    ...process.env,
    XDG_CONFIG_HOME: path.join(tmpRoot, "config"),
    XDG_DATA_HOME: path.join(tmpRoot, "data"),
  };

  try {
    await execAsync(bin, ["config", "init"], env);
    const cfgPath = path.join(env.XDG_CONFIG_HOME, "open-skydive", "config.toml");
    assert.ok(fs.existsSync(cfgPath), "config.toml created");
    const mode = fs.statSync(cfgPath).mode & 0o777;
    assert.equal(mode, 0o600, "config.toml mode must be 0600");

    const doc = await execAsync(bin, ["doctor"], env);
    assert.match(doc.stdout, /System Doctor/);
    assert.match(doc.stdout, /\[Capture\]/);
    assert.match(doc.stdout, /\[Security\]/);
  } finally {
    fs.rmSync(tmpRoot, { recursive: true, force: true });
  }
});
