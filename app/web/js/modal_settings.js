import { api } from "./api.js";
import { tr } from "./i18n.js";
import { getSelectedSession, state, upsertSession } from "./state.js";
import { renderModelCenter } from "./view_models.js";

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function enableLightDismissFallback(dialog) {
  if (!("closedBy" in HTMLDialogElement.prototype)) {
    const outside = (e) => {
      const r = dialog.getBoundingClientRect();
      return e.clientX < r.left || e.clientX > r.right || e.clientY < r.top || e.clientY > r.bottom;
    };
    let pressed = false;
    dialog.addEventListener("pointerdown", (e) => { pressed = outside(e); });
    dialog.addEventListener("pointerup", (e) => { if (pressed && outside(e)) dialog.close(); });
  }
  dialog.addEventListener("close", () => { dialog.returnValue = ""; });
}

export function initDialogs(toast, onModelsUpdated, onSettingsSaved = null) {
  const dlgSettings = document.getElementById("dlgSettings");
  const dlgAbout = document.getElementById("dlgAbout");
  const dlgLogs = document.getElementById("dlgLogs");
  enableLightDismissFallback(dlgSettings);
  enableLightDismissFallback(dlgAbout);
  enableLightDismissFallback(dlgLogs);

  let logTimer = null;
  let logsOpening = false;
  const stopLogTimer = () => {
    clearInterval(logTimer);
    logTimer = null;
  };
  dlgLogs.addEventListener("close", stopLogTimer);

  document.getElementById("btnLogs").addEventListener("click", async () => {
    // 重入保护：打开过程中或已打开时不再重复挂定时器
    if (logsOpening || dlgLogs.open) return;
    logsOpening = true;
    stopLogTimer();
    try {
      const body = document.getElementById("logsBody");
      body.innerHTML = `
        <div class="log-toolbar">
          <span id="logMemStat" class="num">${esc(tr("lgMemLoading"))}</span>
          <button type="button" id="btnRefreshLogs" class="btn btn-secondary btn-sm">${esc(tr("lgRefresh"))}</button>
        </div>
        <pre class="code-panel code-panel-logs" tabindex="0"><code id="logPreCode"></code></pre>`;
      const loadLogs = async () => {
        try {
          const res = await api.getLogs();
          const stat = document.getElementById("logMemStat");
          const code = document.getElementById("logPreCode");
          if (!stat || !code) return;
          stat.textContent = tr("lgMem", { ws: res.mem?.ws ?? 0, pm: res.mem?.pm ?? 0 });
          code.textContent = res.logs || tr("lgEmpty");
          code.parentElement.scrollTop = code.parentElement.scrollHeight;
        } catch (e) {
          toast(e.message);
        }
      };
      document.getElementById("btnRefreshLogs").addEventListener("click", loadLogs);
      await loadLogs();
      dlgLogs.showModal();
      stopLogTimer();
      logTimer = setInterval(() => {
        if (!dlgLogs.open) {
          stopLogTimer();
          return;
        }
        loadLogs();
      }, 2000);
    } finally {
      logsOpening = false;
    }
  });

  for (const btn of document.querySelectorAll(".dlg-close")) {
    btn.addEventListener("click", () => document.getElementById(btn.dataset.close).close());
  }

  const renderSettingsModal = (gpuTripped) => {
    const body = document.getElementById("settingsBody");
    const s = state.settings;
    const dev = s.device_mode || "auto";
    const bgPreset = s.bg_preset || "auto";
    const bgIds = ["auto", "ink_cyan", "ember_gold", "twilight_mist", "jade_night", "parchment", "black"];
    const bgOptionsHtml = bgIds
      .map((id) => `<option value="${id}" ${bgPreset === id ? "selected" : ""}>${esc(tr(`bgOpt_${id}`))}</option>`)
      .join("");

    body.innerHTML = `
      <section class="card">
        <div class="card-head">
          <h3>${esc(tr("stModelsTitle"))}</h3>
        </div>
        <div id="settingsModelCenter"></div>
      </section>
      <section class="card">
        <div class="card-head">
          <h3>${esc(tr("stExportTitle"))}</h3>
        </div>
        <form id="cfgForm" class="cfg-form">
          <div class="cfg-grid">
            <div class="cfg-field cfg-field-full">
              <label for="cfgDeviceMode">${esc(tr("stDevice"))}</label>
              <select id="cfgDeviceMode" name="device_mode">
                <option value="auto" ${dev === "auto" ? "selected" : ""}>${esc(tr("stDevAuto"))}</option>
                <option value="gpu_only" ${dev === "gpu_only" ? "selected" : ""}>${esc(tr("stDevGpu"))}</option>
                <option value="cpu" ${dev === "cpu" ? "selected" : ""}>${esc(tr("stDevCpu"))}</option>
              </select>
              <div class="cfg-gpu-row">
                <button type="button" id="btnResetGpuGuard" class="btn btn-sm ${gpuTripped ? "btn-warn-pulse" : "btn-secondary"}" title="${esc(tr("stGpuResetTip"))}">${esc(tr("stGpuReset"))}</button>
                <span id="gpuGuardHint" class="gpu-guard-hint" ${gpuTripped ? "" : "hidden"}>${esc(tr("stGpuTripped"))}</span>
              </div>
            </div>
            <div class="cfg-field" title="${esc(tr("stFeatherTip"))}">
              <label for="cfgF512">${esc(tr("stF512"))}</label>
              <input type="number" step="0.5" min="0" max="20" id="cfgF512" name="feather_512" value="${esc(s.feather_512 ?? 2)}" title="${esc(tr("stFeatherTip"))}">
            </div>
            <div class="cfg-field" title="${esc(tr("stFeatherTip"))}">
              <label for="cfgF1024">${esc(tr("stF1024"))}</label>
              <input type="number" step="0.5" min="0" max="20" id="cfgF1024" name="feather_1024" value="${esc(s.feather_1024 ?? 1)}" title="${esc(tr("stFeatherTip"))}">
            </div>
            <div class="cfg-field" title="${esc(tr("stFeatherTip"))}">
              <label for="cfgF2048">${esc(tr("stF2048"))}</label>
              <input type="number" step="0.5" min="0" max="20" id="cfgF2048" name="feather_2048" value="${esc(s.feather_2048 ?? 4)}" title="${esc(tr("stFeatherTip"))}">
            </div>
            <div class="cfg-field" title="${esc(tr("stFadeStartTip"))}">
              <label for="cfgFadeStart">${esc(tr("stFadeStart"))}</label>
              <input type="number" min="0" max="1024" id="cfgFadeStart" name="fade_start" value="${esc(s.fade_start ?? 694)}" title="${esc(tr("stFadeStartTip"))}">
            </div>
            <div class="cfg-field" title="${esc(tr("stFadeEndTip"))}">
              <label for="cfgFadeEnd">${esc(tr("stFadeEnd"))}</label>
              <input type="number" min="0" max="1024" id="cfgFadeEnd" name="fade_end" value="${esc(s.fade_end ?? 1024)}" title="${esc(tr("stFadeEndTip"))}">
            </div>
            <div class="cfg-field">
              <label aria-hidden="true">&nbsp;</label>
              <label class="cfg-check-card" for="cfgAutoOpen">
                <input type="checkbox" id="cfgAutoOpen" name="auto_open_output" ${s.auto_open_output !== false ? "checked" : ""}>
                <span>${esc(tr("stAutoOpen"))}</span>
              </label>
            </div>
            <div class="cfg-field cfg-field-full">
              <label for="cfgBgPreset">${esc(tr("stBgPreset"))}</label>
              <select id="cfgBgPreset" name="bg_preset">${bgOptionsHtml}</select>
            </div>
          </div>
          <div class="info-tip">${esc(tr("stTip"))}</div>
        </form>
      </section>
      <div class="cfg-actions">
        <button type="submit" form="cfgForm" id="btnSaveCfg" class="btn btn-primary">${esc(tr("stSave"))}</button>
      </div>`;

    const refreshModalModels = () => {
      const box = document.getElementById("settingsModelCenter");
      if (!box) return;
      renderModelCenter(box, {
        isDock: false,
        showAdvancedImport: true,
        toast,
        onModelsUpdated: (autoSwitch) => {
          onModelsUpdated(autoSwitch);
          if (dlgSettings.open) refreshModalModels();
        },
      });
    };
    refreshModalModels();

    const btnGpu = document.getElementById("btnResetGpuGuard");
    btnGpu.addEventListener("click", async () => {
      btnGpu.disabled = true;
      try {
        await api.resetGpuGuard();
        btnGpu.className = "btn btn-sm btn-secondary";
        document.getElementById("gpuGuardHint").hidden = true;
        toast(tr("toastGpuResetOk"));
      } catch (err) {
        toast(tr("toastGpuResetFail", { msg: err.message }));
      } finally {
        btnGpu.disabled = false;
      }
    });

    document.getElementById("cfgForm").addEventListener("submit", async (e) => {
      e.preventDefault();
      try {
        const updated = await api.saveConfig({
          device_mode: document.getElementById("cfgDeviceMode").value,
          feather_512: Number(document.getElementById("cfgF512").value),
          feather_1024: Number(document.getElementById("cfgF1024").value),
          feather_2048: Number(document.getElementById("cfgF2048").value),
          fade_start: Number(document.getElementById("cfgFadeStart").value),
          fade_end: Number(document.getElementById("cfgFadeEnd").value),
          auto_open_output: document.getElementById("cfgAutoOpen").checked,
          bg_preset: document.getElementById("cfgBgPreset").value,
        });
        state.settings = updated.settings;
        dlgSettings.close();
        const sess = getSelectedSession();
        if (sess && sess.has_matte) {
          try {
            const recomputed = await api.recompute(sess.sid, {});
            upsertSession(recomputed);
            onSettingsSaved?.();
            toast(tr("toastCfgSavedRefreshed"));
          } catch {
            toast(tr("toastCfgSaved"));
          }
        } else {
          toast(tr("toastCfgSaved"));
        }
      } catch (err) {
        toast(tr("toastCfgSaveFail", { msg: err.message }), { type: "error" });
      }
    });
  };

  document.getElementById("btnSettings").addEventListener("click", async () => {
    try {
      const [res, diag] = await Promise.all([
        api.getModels(),
        api.getDiagnostics().catch(() => null),
      ]);
      state.models = res.models || [];
      state.poseModels = res.pose_models || [];
      renderSettingsModal(diag?.gpu_guard_tripped === true);
      dlgSettings.showModal();
    } catch (err) {
      toast(tr("toastModelsReadFail", { msg: err.message }));
    }
  });

  document.getElementById("btnAbout").addEventListener("click", async () => {
    try {
      const diag = await api.getDiagnostics();
      const diagText = JSON.stringify(diag, null, 2);
      const body = document.getElementById("aboutBody");
      body.innerHTML = `
        <section class="card">
          <div class="card-head">
            <h3>${esc(tr("abLicenseTitle"))}</h3>
          </div>
          <p class="about-license">${tr("abLicenseHtml")}</p>
        </section>
        <section class="card">
          <div class="card-head">
            <h3>${esc(tr("abDiagTitle"))}</h3>
            <button type="button" id="btnCopyDiag" class="btn btn-soft-accent btn-sm">${esc(tr("abCopy"))}</button>
          </div>
          <pre class="code-panel code-panel-diag" tabindex="0"><code></code></pre>
        </section>`;
      body.querySelector("code").textContent = diagText;
      document.getElementById("btnCopyDiag").addEventListener("click", async () => {
        try {
          await navigator.clipboard.writeText(diagText);
          toast(tr("toastDiagCopied"));
        } catch (err) {
          toast(tr("toastCopyFail", { msg: err.message }));
        }
      });
      dlgAbout.showModal();
    } catch (err) {
      toast(tr("toastDiagFail", { msg: err.message }));
    }
  });
}
