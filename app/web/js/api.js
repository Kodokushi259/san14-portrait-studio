const params = new URLSearchParams(window.location.search);
export const AUTH_TOKEN = params.get("token") || "";

export function authUrl(path) {
  const sep = path.includes("?") ? "&" : "?";
  return `${path}${sep}token=${encodeURIComponent(AUTH_TOKEN)}`;
}

async function request(method, path, body = null, isRaw = false) {
  const headers = { "X-Auth-Token": AUTH_TOKEN };
  let payload = body;
  if (body && !isRaw) {
    headers["Content-Type"] = "application/json";
    payload = JSON.stringify(body);
  }
  const resp = await fetch(path, { method, headers, body: payload });
  const text = await resp.text();
  let data = {};
  try {
    data = JSON.parse(text);
  } catch {
    data = { raw: text };
  }
  if (!resp.ok) {
    throw new Error(data.error || data.message || `HTTP ${resp.status}`);
  }
  return data;
}

export const api = {
  getConfig: () => request("GET", "/api/config"),
  saveConfig: (cfg) => request("PUT", "/api/config", cfg),
  getModels: () => request("GET", "/api/models"),
  getModelDownloads: () => request("GET", "/api/models/downloads"),
  downloadModel: (modelId, sourceId = "hf_mirror") =>
    request("POST", "/api/models/download", { model_id: modelId, source_id: sourceId }),
  cancelModelDownload: (modelId) =>
    request("POST", "/api/models/download-cancel", { model_id: modelId }),
  openModelsDir: (kind = "matting") => request("POST", "/api/system/open-models", { kind }),
  getDiagnostics: () => request("GET", "/api/diagnostics"),
  getLogs: () => request("GET", "/api/logs"),
  listSessions: () => request("GET", "/api/sessions"),
  scanInput: (folder = "", force = false) => request("POST", "/api/sessions/scan-input", { folder, force }),
  clearSessions: () => request("POST", "/api/sessions/clear", {}),
  deleteSession: (sid) => request("DELETE", `/api/sessions/${sid}`),
  uploadFile: (file, folder = "", force = false) =>
    request(
      "POST",
      `/api/sessions/upload?name=${encodeURIComponent(file.name)}&folder=${encodeURIComponent(folder || "")}${force ? "&force=1" : ""}`,
      file,
      true,
    ),
  dedupeSessions: () => request("POST", "/api/sessions/dedupe", {}),
  importOnnx: (file, inputSize = 1024) =>
    request("POST", `/api/models/import?name=${encodeURIComponent(file.name)}&input_size=${inputSize}`, file, true),
  runBatch: (sids, paramsObj, exportFiles = true, rematte = true) =>
    request("POST", "/api/batch/run", { sids, params: paramsObj, export: exportFiles, rematte }),
  cancelBatch: () => request("POST", "/api/batch/cancel", {}),
  rematte: (sid, paramsObj) => request("POST", `/api/sessions/${sid}/rematte`, paramsObj),
  recompute: (sid, body) => request("POST", `/api/sessions/${sid}/recompute`, body),
  updateMask: (sid, pngBlob) => request("PUT", `/api/sessions/${sid}/mask`, pngBlob, true),
  exportOne: (sid) => request("POST", `/api/sessions/${sid}/export`, {}),
  openOutput: () => request("POST", "/api/system/open-output", {}),
  importerStatus: () => request("GET", "/api/importer/status"),
  importerSlots: () => request("GET", "/api/importer/slots"),
  importerSetGameDir: (path) => request("POST", "/api/importer/set-game-dir", { path }),
  importerBrowseGameDir: () => request("POST", "/api/importer/browse-game-dir", {}),
  importerApply: (sid, faceId) => request("POST", "/api/importer/apply", { sid, face_id: faceId }),
  importerRestore: (faceId) => request("POST", "/api/importer/restore", { face_id: faceId }),
  importerApplyBatch: (items, allowWithoutBackup = false) =>
    request("POST", "/api/importer/apply-batch", { items, allow_without_backup: allowWithoutBackup }),
  importerProgress: () => request("GET", "/api/importer/progress"),
  importerRebaseBackup: () => request("POST", "/api/importer/rebase-backup", {}),
  importerImportBackup: (path) => request("POST", "/api/importer/import-backup", { path }),
  importerBrowseBackupRdb: () => request("POST", "/api/importer/browse-backup-rdb", {}),
  importerRecoverBackup: () => request("POST", "/api/importer/recover-backup", {}),
  importerRestoreBatch: (faceIds) => request("POST", "/api/importer/restore-batch", { face_ids: faceIds }),
  importerOutputSets: () => request("GET", "/api/importer/output-sets"),
  importerRestoreAll: (cleanToolBins = true) =>
    request("POST", "/api/importer/restore-all", { clean_tool_bins: cleanToolBins }),
  resetGpuGuard: () => request("POST", "/api/system/reset-gpu-guard", {}),
  heartbeat: () => request("POST", "/api/heartbeat", {}),
  shutdown: () => {
    const url = authUrl("/api/shutdown");
    let sent = false;
    if (navigator.sendBeacon) {
      try {
        sent = navigator.sendBeacon(url, "{}");
      } catch (_) {}
    }
    if (!sent) {
      fetch(url, { method: "POST", body: "{}", keepalive: true }).catch(() => {});
    }
  },
};
