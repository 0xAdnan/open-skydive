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

test("Electron IPC contract: every preload invoke channel has a matching ipcMain.handle", () => {
  const preload = fs.readFileSync(path.join(desktopDir, "preload.cjs"), "utf8");
  const main = fs.readFileSync(path.join(desktopDir, "main.cjs"), "utf8");

  const invoked = [...preload.matchAll(/ipcRenderer\.invoke\("([^"]+)"/g)].map((m) => m[1]);
  const handled = new Set([...main.matchAll(/ipcMain\.handle\("([^"]+)"/g)].map((m) => m[1]));

  assert.ok(invoked.length >= 10, `expected >=10 IPC channels, got ${invoked.length}`);
  for (const ch of invoked) {
    assert.ok(handled.has(ch), `preload invokes "${ch}" but main.cjs has no ipcMain.handle("${ch}")`);
  }
});

test("Electron security hardening & secret hygiene", () => {
  const main = fs.readFileSync(path.join(desktopDir, "main.cjs"), "utf8");
  assert.match(main, /contextIsolation:\s*true/);
  assert.match(main, /nodeIntegration:\s*false/);
  assert.match(main, /sandbox:\s*true/);
  assert.match(main, /webSecurity:\s*true/);
  assert.match(main, /mode:\s*0o600/);
  assert.match(main, /"whisper"/, "main.cjs should allow whisper voice source");
});

test("Renderer HTML and app.js reference valid preload methods and element IDs", () => {
  const html = fs.readFileSync(path.join(desktopDir, "renderer", "index.html"), "utf8");
  const appJs = fs.readFileSync(path.join(desktopDir, "renderer", "app.js"), "utf8");
  const preload = fs.readFileSync(path.join(desktopDir, "preload.cjs"), "utf8");

  const exposedMethods = new Set(
    [...preload.matchAll(/^\s+([a-zA-Z0-9_]+):\s*\(/gm)].map((m) => m[1])
  );
  const usedMethods = [...appJs.matchAll(/window\.skydive\.([a-zA-Z0-9_]+)/g)].map((m) => m[1]);
  assert.ok(usedMethods.length >= 5);
  for (const m of usedMethods) {
    assert.ok(exposedMethods.has(m), `renderer calls window.skydive.${m} which is not exposed in preload.cjs`);
  }

  const staticIds = [...appJs.matchAll(/getElementById\("([^"]+)"\)/g)].map((m) => m[1]);
  assert.ok(staticIds.length >= 4);
  for (const id of staticIds) {
    assert.ok(
      html.includes(`id="${id}"`),
      `renderer/app.js queries #${id} which is missing from renderer/index.html`
    );
  }
});

test("Desktop-to-engine E2E: spawns open-skydive binary with isolated config & checks 0600 permissions", async () => {
  const releaseBin = path.join(repoDir, "target", "release", "open-skydive");
  const debugBin = path.join(repoDir, "target", "debug", "open-skydive");
  const bin = fs.existsSync(releaseBin) ? releaseBin : debugBin;
  assert.ok(fs.existsSync(bin), "Expected compiled open-skydive binary in target/release or target/debug");

  const tmpRoot = fs.mkdtempSync(path.join(os.tmpdir(), "open-skydive-desktop-e2e-"));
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
