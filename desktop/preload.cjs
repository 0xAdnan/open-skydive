const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("skydive", {
  start: (opts) => ipcRenderer.invoke("engine:start", opts),
  stop: () => ipcRenderer.invoke("engine:stop"),
  status: () => ipcRenderer.invoke("engine:status"),
  sendText: (text) => ipcRenderer.invoke("engine:sendText", text),
  doctor: () => ipcRenderer.invoke("system:doctor"),
  setup: () => ipcRenderer.invoke("system:setup"),
  resetPortal: () => ipcRenderer.invoke("system:resetPortal"),
  hexStatus: () => ipcRenderer.invoke("hex:status"),
  hexStart: () => ipcRenderer.invoke("hex:start"),
  readConfig: () => ipcRenderer.invoke("config:read"),
  saveConfig: (patch) => ipcRenderer.invoke("config:save", patch),
  listTriggers: () => ipcRenderer.invoke("triggers:list"),
  deleteTrigger: (id) => ipcRenderer.invoke("triggers:delete", id),
  onState: (cb) => ipcRenderer.on("engine:state", (_e, d) => cb(d)),
  onLog: (cb) => ipcRenderer.on("engine:log", (_e, d) => cb(d)),
});
