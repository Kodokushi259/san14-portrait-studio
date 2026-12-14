import { api, authUrl } from "./api.js";
import { applyI18n, tr } from "./i18n.js";
import { openConfirmDialog } from "./importer_state.js";
import { initDialogs } from "./modal_settings.js";
import { deletedSids, getSelectedSession, state, upsertSession } from "./state.js";
import { bindBatchControls, endBatchCancelled, renderQueue, updateBatchProgress } from "./view_batch.js";
import { refreshImporterSourceOnly, renderImporterPanel } from "./view_importer.js";
import { confirmLeaveMaskIfDirty, hasUnsavedMaskChanges, renderMaskEditor } from "./view_mask_editor.js";
import { refreshModelDownloads, renderModelCenter } from "./view_models.js";
import { renderPreviewPanel } from "./view_preview.js";

let _toastBound = false;
let _toastHovering = false;
let _toastRemainMs = 2800;

function hideToast() {
  const el = document.getElementById("toast");
  if (!el) return;
  clearTimeout(el._timer);
  el._timer = null;
  _toastHovering = false;
  el.classList.remove("show", "is-warn", "is-error");
}

function showToast(msg, opts = {}) {
  const el = document.getElementById("toast");
  if (!el) return;
  if (!_toastBound) {
    _toastBound = true;
    el.addEventListener("click", () => hideToast());
    el.addEventListener("mouseenter", () => {
      _toastHovering = true;
      clearTimeout(el._timer);
    });
    el.addEventListener("mouseleave", () => {
      _toastHovering = false;
      if (el.classList.contains("show")) {
        clearTimeout(el._timer);
        el._timer = setTimeout(hideToast, Math.min(1800, _toastRemainMs));
      }
    });
  }
  const text = String(msg ?? "");
  const type = opts?.type || "info";
  const isErrorLike = type === "error" || type === "warn"
    || /失败|失敗|异常|異常|错误|錯誤|断开|中斷|已停止|未安装|未安裝|需切回|满意后|滿意後/.test(text);
  const duration = Number.isFinite(opts?.duration)
    ? opts.duration
    : (isErrorLike || text.length >= 26 ? 5500 : 2800);
  _toastRemainMs = duration;

  el.textContent = text;
  el.title = tr("toastDismissTip");
  el.classList.toggle("is-warn", type === "warn");
  el.classList.toggle("is-error", type === "error");
  el.classList.add("show");
  clearTimeout(el._timer);
  if (!_toastHovering) {
    el._timer = setTimeout(hideToast, duration);
  }
}

function populateModelSelect() {
  const sel = document.getElementById("selModel");
  const prev = sel.value || state.settings.matting_model;
  sel.replaceChildren();
  const installed = state.models.filter((m) => m.installed);
  if (!installed.length) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = tr("modelNoneOpt");
    sel.append(opt);
    return;
  }
  for (const m of installed) {
    const opt = document.createElement("option");
    opt.value = m.id;
    opt.textContent = state.lang === "zh-Hant" ? (m.name_zh_hant || m.name_zh_hans) : m.name_zh_hans;
    sel.append(opt);
  }
  if (installed.some((m) => m.id === prev)) {
    sel.value = prev;
  } else if (installed.some((m) => m.id === state.settings.matting_model)) {
    sel.value = state.settings.matting_model;
  }
}

function updateModelGuideDock(forceVisible = null, autoCollapseIfReady = false) {
  const dock = document.getElementById("modelGuideDock");
  const btnDock = document.getElementById("btnModelsDock");
  if (!dock || !btnDock) return;

  const installedCount = state.models.filter((m) => m.installed).length;
  const labelEl = btnDock.querySelector(".btn-label") || btnDock;

  if (installedCount === 0) {
    labelEl.textContent = tr("dockNoModel");
    btnDock.classList.add("btn-warn-pulse");
    btnDock.classList.remove("btn-secondary");
  } else {
    labelEl.textContent = tr("btnModelsDock");
    btnDock.classList.remove("btn-warn-pulse");
    btnDock.classList.add("btn-secondary");
  }

  let shouldShow = !dock.hidden;
  if (forceVisible !== null) shouldShow = forceVisible;
  if (installedCount === 0) shouldShow = true;
  else if (autoCollapseIfReady) shouldShow = false;

  dock.hidden = !shouldShow;
  if (shouldShow) {
    renderModelCenter(dock, {
      isDock: true,
      showAdvancedImport: true,
      toast: showToast,
      onModelsUpdated: (autoSwitch) => syncAllModels(autoSwitch),
      onCloseDock: () => {
        if (state.models.some((m) => m.installed)) {
          dock.hidden = true;
        } else {
          showToast(tr("toastNoModelYet"));
        }
      },
    });
  }
}

function syncAllModels(autoSwitch = false) {
  populateModelSelect();
  updateModelGuideDock(null, autoSwitch);
  refreshActiveTab();
}

function onQueueChanged() {
  renderQueue(refreshActiveTab);
  if (state.activeTab === "importer") {
    refreshImporterSourceOnly(showToast, onQueueChanged);
  }
}

async function switchTab(tabName, forceReloadImporter = false) {
  const prevTab = state.activeTab;
  if (prevTab === "mask" && tabName !== "mask") {
    if (!(await confirmLeaveMaskIfDirty())) return;
  }
  state.activeTab = tabName;
  for (const b of document.querySelectorAll(".tab")) {
    b.classList.toggle("active", b.dataset.tab === tabName);
  }
  document.getElementById("panelPreview").classList.toggle("active", tabName === "preview");
  document.getElementById("panelMask").classList.toggle("active", tabName === "mask");
  document.getElementById("panelImporter").classList.toggle("active", tabName === "importer");
  if (tabName === "importer") {
    renderImporterPanel(showToast, onQueueChanged, forceReloadImporter);
  } else {
    refreshActiveTab();
  }
}

function refreshActiveTab() {
  renderPreviewPanel(showToast, onQueueChanged);
  if (state.activeTab === "mask") {
    // 画板内部按 sid / 蒙版版本判断是否需要重建，同一会话不会丢笔画
    renderMaskEditor(showToast, () => {
      renderQueue(refreshActiveTab);
      renderPreviewPanel(showToast, onQueueChanged);
      switchTab("preview", false);
    });
  } else if (state.activeTab === "importer") {
    refreshImporterSourceOnly(showToast, onQueueChanged);
  }
}

// 工具栏选项改动时写回配置，下次启动自动回填
async function persistToolbar(patch) {
  try {
    const res = await api.saveConfig(patch);
    if (res?.settings) state.settings = res.settings;
    else Object.assign(state.settings, patch);
    return true;
  } catch (e) {
    showToast(tr("toastSaveToolbarFail", { msg: e.message }), { type: "error" });
    return false;
  }
}

function parseEventData(e) {
  try {
    return JSON.parse(e.data);
  } catch {
    return null;
  }
}

async function boot() {
  // 先报一次心跳：F5 刷新时上一页 beforeunload 已发出 shutdown，需尽快告诉后台页面仍在
  api.heartbeat().catch(() => {});

  const [{ settings, version }, modelsRes, { sessions }] = await Promise.all([
    api.getConfig(),
    api.getModels(),
    api.listSessions(),
  ]);
  state.settings = settings;
  state.version = version;
  state.models = modelsRes.models || [];
  state.poseModels = modelsRes.pose_models || [];
  state.sessions = sessions;
  state.lang = settings.language || "zh-Hans";
  if (sessions.length) state.selectedSid = sessions[0].sid;

  document.getElementById("versionBadge").textContent = `v${version.version || "2.1.0"}`;
  applyI18n(state.lang);
  populateModelSelect();
  const hasAnyModel = state.models.some((m) => m.installed);
  updateModelGuideDock(!hasAnyModel);

  const revealModelGuideDock = () => {
    updateModelGuideDock(true);
    const dock = document.getElementById("modelGuideDock");
    if (dock) dock.scrollIntoView({ behavior: "smooth", block: "nearest" });
  };

  document.getElementById("btnModelsDock").addEventListener("click", () => {
    const dock = document.getElementById("modelGuideDock");
    if (!state.models.some((m) => m.installed)) {
      revealModelGuideDock();
      return;
    }
    updateModelGuideDock(dock.hidden);
  });

  document.getElementById("selAlphaMode").value = settings.alpha_mode || "auto";
  document.getElementById("chkBottomFade").checked = settings.bottom_fade !== false;

  document.getElementById("selModel").addEventListener("change", async (e) => {
    const mid = e.target.value;
    if (!mid) return;
    const ok = await persistToolbar({ matting_model: mid });
    if (!document.getElementById("modelGuideDock").hidden) updateModelGuideDock();
    if (ok && state.sessions.some((s) => s.has_matte)) {
      showToast(tr("toastToolbarApplyHint"), { duration: 5500 });
    }
  });
  document.getElementById("selAlphaMode").addEventListener("change", async (e) => {
    const ok = await persistToolbar({ alpha_mode: e.target.value });
    if (ok && state.sessions.some((s) => s.has_matte)) {
      showToast(tr("toastToolbarApplyHint"), { duration: 5500 });
    }
  });
  document.getElementById("chkBottomFade").addEventListener("change", async (e) => {
    const ok = await persistToolbar({ bottom_fade: e.target.checked });
    if (!ok) return;
    const sess = getSelectedSession();
    if (sess && sess.has_matte) {
      try {
        const updated = await api.recompute(sess.sid, {});
        upsertSession(updated);
        renderQueue(refreshActiveTab);
        refreshActiveTab();
        showToast(tr("toastFadeUpdated"));
      } catch (err) {
        showToast(err.message || tr("toastFadeFail"), { type: "error" });
      }
    }
  });

  document.getElementById("btnLang").addEventListener("click", async () => {
    state.lang = state.lang === "zh-Hans" ? "zh-Hant" : "zh-Hans";
    applyI18n(state.lang);
    syncAllModels(false);
    renderQueue(refreshActiveTab);
    if (state.activeTab === "importer") {
      renderImporterPanel(showToast, onQueueChanged, false);
    }
    try {
      await api.saveConfig({ language: state.lang });
    } catch (e) {
      showToast(tr("toastSaveLangFail", { msg: e.message }), { type: "error" });
    }
  });

  for (const tab of document.querySelectorAll(".tab")) {
    tab.addEventListener("click", () => {
      switchTab(tab.dataset.tab, false);
    });
  }

  bindBatchControls(showToast, refreshActiveTab, revealModelGuideDock);
  initDialogs(
    showToast,
    (autoSwitch) => syncAllModels(autoSwitch),
    () => {
      renderQueue(refreshActiveTab);
      refreshActiveTab();
    },
  );
  renderQueue(refreshActiveTab);
  refreshActiveTab();
  refreshModelDownloads(showToast, (autoSwitch) => syncAllModels(autoSwitch));

  const finishBatchIfIdle = () => {
    const pending = state.sessions.some((x) => x.status === "running" || x.status === "pending");
    if (!pending && state.runningBatch) {
      state.runningBatch = false;
      document.getElementById("btnCancelBatch").hidden = true;
      const targets = state.batchTargets;
      state.batchTargets = null;
      updateBatchProgress();
      renderQueue(refreshActiveTab);
      const inBatch = targets && targets.size
        ? state.sessions.filter((x) => targets.has(x.sid))
        : state.sessions;
      const errCount = inBatch.filter((x) => x.status === "error").length;
      const okCount = inBatch.filter((x) => x.status === "exported").length;
      showToast(
        errCount ? tr("toastBatchDoneErr", { n: errCount }) : tr("toastBatchDone"),
        errCount ? { type: "warn", duration: 5500 } : {},
      );
      if (okCount > 0 && state.settings.auto_open_output !== false) {
        api.openOutput().catch(() => {});
      }
    }
  };

  const offlineBanner = document.getElementById("offlineBanner");
  const setOfflineBanner = (dead) => {
    if (offlineBanner) offlineBanner.hidden = !dead;
  };

  let quitting = false;
  let sseLost = false;
  let probing = false;

  const syncSessionsAfterReconnect = async () => {
    try {
      const { sessions: fresh } = await api.listSessions();
      for (const s of fresh || []) {
        if (!deletedSids.has(s.sid)) upsertSession(s);
      }
      renderQueue(refreshActiveTab);
      finishBatchIfIdle();
    } catch {
      // 同步失败不影响后续事件
    }
  };

  const probeBackend = async () => {
    if (quitting || probing) return;
    probing = true;
    try {
      await api.heartbeat();
      setOfflineBanner(false);
    } catch {
      if (!quitting) setOfflineBanner(true);
    } finally {
      probing = false;
    }
  };

  document.getElementById("btnRetryConn")?.addEventListener("click", async () => {
    try {
      await api.heartbeat();
      setOfflineBanner(false);
      sseLost = false;
      showToast(tr("toastSseBack"));
      await syncSessionsAfterReconnect();
    } catch {
      setOfflineBanner(true);
      showToast(tr("sseDeadBanner"), { type: "error", duration: 5500 });
    }
  });

  // SSE 实时进度订阅
  const ev = new EventSource(authUrl("/api/batch/events"));
  ev.onerror = () => {
    if (quitting) return;
    if (!sseLost) {
      sseLost = true;
      showToast(tr("toastSseLost"), { type: "warn", duration: 5500 });
    }
    probeBackend();
  };
  ev.onopen = async () => {
    setOfflineBanner(false);
    if (!sseLost) return;
    sseLost = false;
    showToast(tr("toastSseBack"));
    // 断线期间可能漏掉事件，重连后整体同步一次
    await syncSessionsAfterReconnect();
  };
  ev.addEventListener("session_update", (e) => {
    const d = parseEventData(e);
    if (!d || !d.sid || deletedSids.has(d.sid)) return;
    const cur = state.sessions.find((x) => x.sid === d.sid);
    if (cur) {
      cur.status = d.status;
      renderQueue(refreshActiveTab);
    }
  });
  const onSessionFinished = (e) => {
    const s = parseEventData(e);
    if (!s || !s.sid || deletedSids.has(s.sid)) return;
    upsertSession(s);
    renderQueue(refreshActiveTab);
    if (s.sid === state.selectedSid) refreshActiveTab();
    finishBatchIfIdle();
  };
  ev.addEventListener("session_done", onSessionFinished);
  ev.addEventListener("session_error", onSessionFinished);
  ev.addEventListener("batch_cancelled", () => {
    endBatchCancelled(showToast, refreshActiveTab);
  });

  // 心跳保活（15s 一次，避免标签页被浏览器节流时误触发超时）
  const hbTimer = setInterval(async () => {
    if (quitting) return;
    try {
      await api.heartbeat();
      if (offlineBanner && !offlineBanner.hidden) setOfflineBanner(false);
    } catch {
      if (!quitting) setOfflineBanner(true);
    }
  }, 15000);
  document.getElementById("btnQuit").addEventListener("click", async () => {
    if (quitting) return;
    const hasDirtyMask = hasUnsavedMaskChanges();
    const isDanger = hasDirtyMask || state.runningBatch;
    const msg = hasDirtyMask
      ? tr("quitConfirmUnsavedMsg")
      : (state.runningBatch ? tr("quitConfirmBusyMsg") : tr("quitConfirmMsg"));
    const ok = await openConfirmDialog(
      tr("quitConfirmTitle"),
      msg,
      tr("quitConfirmOk"),
      { tone: isDanger ? "danger" : "primary" },
    );
    if (!ok || quitting) return;
    quitting = true;
    clearInterval(hbTimer);
    try { ev.close(); } catch (_) {}
    setOfflineBanner(false);
    try {
      await fetch(authUrl("/api/shutdown?force=1"), { method: "POST", keepalive: true });
    } catch (_) {}
    showToast(tr("toastQuit"));
    try { window.close(); } catch (_) {}
    setTimeout(() => {
      const overlay = document.getElementById("quitOverlay");
      if (overlay) overlay.hidden = false;
    }, 150);
  });
  const onWindowUnload = () => {
    if (quitting) return;
    quitting = true;
    clearInterval(hbTimer);
    try { ev.close(); } catch (_) {}
    api.shutdown();
  };
  window.addEventListener("pagehide", onWindowUnload);
  window.addEventListener("beforeunload", (e) => {
    if (quitting) return;
    if (hasUnsavedMaskChanges()) {
      e.preventDefault();
      e.returnValue = "";
      return;
    }
    onWindowUnload();
  });
}

boot().catch((e) => showToast(tr("toastInitFail", { msg: e.message }), { type: "error", duration: 5500 }));
