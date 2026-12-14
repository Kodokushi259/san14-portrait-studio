import { api } from "./api.js";
import { tr } from "./i18n.js";
import { getSelectedSession, state, upsertSession } from "./state.js";

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function fmtBytesMB(bytes) {
  return `${(Math.max(0, Number(bytes) || 0) / 1024 / 1024).toFixed(1)} MB`;
}

let _downloads = {};
let _pollTimer = null;
const _views = new Map();

function allCatalogModels() {
  return [...(state.models || []), ...(state.poseModels || [])];
}

function hasActiveDownload() {
  return Object.values(_downloads).some((d) => d.status === "downloading" || d.status === "verifying");
}

function syncCardsInContainer(root) {
  if (!root || !root.isConnected) return;
  const srcSel = root.querySelector(".js-dl-source");
  const curSrc = state.preferredSourceId || "hf_mirror";
  if (srcSel && srcSel.value !== curSrc) srcSel.value = curSrc;

  const catalog = allCatalogModels();
  for (const card of root.querySelectorAll(".model-card[data-model-id]")) {
    const mid = card.dataset.modelId;
    const m = catalog.find((x) => x.id === mid);
    if (!m) continue;
    const dl = _downloads[mid];
    const active = dl && (dl.status === "downloading" || dl.status === "verifying");

    const progBox = card.querySelector(".dl-progress-wrap");
    const errBox = card.querySelector(".dl-error-text");
    const btnDl = card.querySelector(".js-btn-dl");
    const btnCancel = card.querySelector(".js-btn-cancel");

    if (progBox) {
      progBox.hidden = !active;
      if (active) {
        const bar = progBox.querySelector("progress");
        const pct = Number(dl.percent || 0);
        if (bar) bar.value = pct;
        const left = progBox.querySelector(".js-dl-left");
        const right = progBox.querySelector(".js-dl-right");
        if (left) {
          left.textContent = dl.status === "verifying"
            ? tr("mdVerifying")
            : `${fmtBytesMB(dl.downloaded_bytes)} / ${dl.total_bytes ? fmtBytesMB(dl.total_bytes) : `${m.size_mb} MB`} · ${pct.toFixed(1)}%`;
        }
        if (right) {
          const spd = dl.speed_mbps > 0 ? `${dl.speed_mbps.toFixed(2)} MB/s · ` : "";
          right.textContent = `${spd}${dl.source_label || ""}`;
        }
      }
    }
    if (errBox) {
      const showErr = !active && dl && (dl.status === "error" || dl.status === "cancelled") && dl.error;
      errBox.hidden = !showErr;
      if (showErr) errBox.textContent = dl.error;
    }
    if (btnDl) btnDl.hidden = m.installed || active;
    if (btnCancel) btnCancel.hidden = !active;
  }
}

function ensurePolling(toast, onModelsUpdated) {
  if (_pollTimer || !hasActiveDownload()) return;
  _pollTimer = setInterval(async () => {
    try {
      const prevActive = new Set(
        Object.values(_downloads)
          .filter((d) => d.status === "downloading" || d.status === "verifying")
          .map((d) => d.model_id),
      );
      const res = await api.getModelDownloads();
      _downloads = res.downloads || {};

      let finishedKind = "";
      for (const mid of prevActive) {
        if (_downloads[mid]?.status === "done") {
          const hit = allCatalogModels().find((x) => x.id === mid);
          finishedKind = hit?.kind === "pose" ? "pose" : "matting";
        }
      }

      if (finishedKind) {
        const mres = await api.getModels();
        state.models = mres.models || [];
        state.poseModels = mres.pose_models || [];
        const cfg = await api.getConfig();
        state.settings = cfg.settings;
        onModelsUpdated?.(true);
        const dirText = finishedKind === "pose" ? "app\\models\\detect\\" : "app\\models\\matting\\";
        toast(tr("toastModelDlDone", { dir: dirText }));
      } else {
        for (const [el] of Array.from(_views.entries())) {
          if (!el.isConnected) {
            _views.delete(el);
            continue;
          }
          syncCardsInContainer(el);
        }
      }

      if (!hasActiveDownload()) {
        clearInterval(_pollTimer);
        _pollTimer = null;
      }
    } catch {
      // 单次轮询网络抖动不打断后续刷新
    }
  }, 650);
}

export async function refreshModelDownloads(toast, onModelsUpdated) {
  try {
    const res = await api.getModelDownloads();
    _downloads = res.downloads || {};
    for (const [el] of Array.from(_views.entries())) {
      if (!el.isConnected) {
        _views.delete(el);
        continue;
      }
      syncCardsInContainer(el);
    }
    if (hasActiveDownload()) ensurePolling(toast, onModelsUpdated);
  } catch {
    // 忽略旧版服务无此接口情况
  }
}

function buildModelCard(m, kind, activeId, srcId, isHant) {
  const isInstalled = Boolean(m.installed);
  const isActive = isInstalled && m.id === activeId;
  const isRec = m.id === "birefnet_lite_512_fp16" || m.id === "rtmo_s_body7";
  const recLabel = tr(kind === "pose" ? "mdRecPose" : "mdRecMatting");
  const name = isHant ? (m.name_zh_hant || m.name_zh_hans || m.id) : (m.name_zh_hans || m.id);
  const desc = isHant ? (m.description_zh_hant || m.description_zh_hans || "") : (m.description_zh_hans || "");
  const hasSources = Array.isArray(m.download_sources) && m.download_sources.length > 0;
  const statusText = isInstalled
    ? tr("mdReady", { mb: m.actual_size_mb })
    : m.has_part
      ? tr("mdPart", { mb: m.size_mb })
      : tr("mdNotDl", { mb: m.size_mb });

  return `
    <article class="model-card ${isInstalled ? "is-ready" : ""} ${isActive ? "is-active" : ""}" data-model-id="${esc(m.id)}" data-kind="${esc(kind)}">
      <div class="model-card-top">
        <div class="model-card-name">${esc(name)}</div>
        <div class="model-card-badges">
          ${isRec ? `<span class="badge badge-rec">${esc(recLabel)}</span>` : ""}
          <span class="badge ${isInstalled ? "badge-ok" : "badge-warn"}">${esc(statusText)}</span>
          <span class="badge">${esc(m.license || "ONNX")}</span>
        </div>
      </div>
      <div class="model-card-desc">${esc(desc)}</div>
      <div class="dl-progress-wrap" hidden>
        <progress max="100" value="0"></progress>
        <div class="dl-progress-meta">
          <span class="js-dl-left">${esc(tr("mdPreparing"))}</span>
          <span class="js-dl-right"></span>
        </div>
      </div>
      <div class="dl-error-text" hidden role="status" aria-live="polite"></div>
      <div class="model-card-actions">
        ${hasSources && !isInstalled ? `
          <button type="button" class="btn btn-sm ${isRec ? "btn-primary" : "btn-soft-accent"} js-btn-dl" data-mid="${esc(m.id)}">
            ${esc(m.has_part ? tr("mdResume") : tr(srcId === "huggingface" ? "mdDlOfficial" : "mdDlMirror", { mb: m.size_mb }))}
          </button>
          <button type="button" class="btn btn-sm btn-secondary js-btn-cancel" data-mid="${esc(m.id)}" hidden>${esc(tr("mdPauseCancel"))}</button>
        ` : ""}
        ${isInstalled ? (
          isActive
            ? `<span class="badge badge-ok">${esc(tr("mdInUse"))}</span>`
            : `<button type="button" class="btn btn-sm btn-secondary js-btn-use" data-mid="${esc(m.id)}" data-kind="${esc(kind)}">${esc(tr("mdUseThis"))}</button>`
        ) : ""}
      </div>
    </article>`;
}

export function renderModelCenter(containerEl, opts = {}) {
  const {
    isDock = false,
    showAdvancedImport = true,
    toast = () => {},
    onModelsUpdated = () => {},
    onCloseDock = null,
  } = opts;

  const isHant = state.lang === "zh-Hant";
  const models = state.models || [];
  const poseModels = state.poseModels || [];
  const installedCount = models.filter((m) => m.installed).length;
  const activeMatting = state.settings.matting_model;
  const activePose = state.settings.pose_model || "rtmo_s_body7";
  const srcId = state.preferredSourceId || "hf_mirror";

  const mattingCardsHtml = models.map((m) => buildModelCard(m, "matting", activeMatting, srcId, isHant)).join("");
  const poseCardsHtml = poseModels.map((m) => buildModelCard(m, "pose", activePose, srcId, isHant)).join("");

  const guideBanner = installedCount === 0
    ? `<div class="guide-banner">
        ${tr("mdGuideHtml")}
      </div>`
    : "";

  const headerHtml = isDock
    ? `<div class="guide-head">
        <h2 class="guide-title">${esc(tr(installedCount === 0 ? "mdGuideTitleNew" : "mdGuideTitle"))}</h2>
        ${installedCount > 0 && onCloseDock ? `<button type="button" class="btn btn-ghost btn-sm js-close-dock">${esc(tr("mdCollapse"))}</button>` : ""}
      </div>`
    : "";

  const advancedHtml = showAdvancedImport
    ? `<details class="adv-details">
        <summary>${esc(tr("mdAdvSummary"))}</summary>
        <div class="adv-desc">
          ${tr("mdAdvDescHtml")}
        </div>
        <div class="adv-actions">
          <input type="file" class="js-inp-onnx" accept=".onnx" hidden>
          <label class="ctrl ctrl-num">${esc(tr("mdInputSize"))} <input type="number" class="js-onnx-size" value="1024" style="inline-size:80px;"></label>
          <button type="button" class="btn btn-secondary btn-sm js-btn-import">${esc(tr("mdImport"))}</button>
          <button type="button" class="btn btn-secondary btn-sm js-btn-open-models" data-dir-kind="matting">${esc(tr("mdOpenMattingDir"))}</button>
          <button type="button" class="btn btn-secondary btn-sm js-btn-open-models" data-dir-kind="pose">${esc(tr("mdOpenPoseDir"))}</button>
          <button type="button" class="btn btn-ghost btn-sm js-btn-rescan">${esc(tr("mdRescanDir"))}</button>
        </div>
      </details>`
    : "";

  containerEl.innerHTML = `
    ${headerHtml}
    ${guideBanner}
    <div class="model-toolbar-row">
      <label class="ctrl">
        <span class="ctrl-label">${esc(tr("mdSource"))}</span>
        <select class="js-dl-source">
          <option value="hf_mirror" ${srcId === "hf_mirror" ? "selected" : ""}>${esc(tr("mdSrcMirror"))}</option>
          <option value="huggingface" ${srcId === "huggingface" ? "selected" : ""}>${esc(tr("mdSrcHf"))}</option>
        </select>
      </label>
      <button type="button" class="btn btn-ghost btn-sm js-btn-open-models" data-dir-kind="matting">${esc(tr("mdOpenDir"))}</button>
      <button type="button" class="btn btn-ghost btn-sm js-btn-rescan">${esc(tr("mdRefresh"))}</button>
    </div>
    <div class="model-section-title">${esc(tr("mdSecMatting"))}</div>
    <div class="model-cards-grid">${mattingCardsHtml}</div>
    ${poseModels.length ? `
      <div class="model-section-title">${esc(tr("mdSecPose"))}</div>
      <div class="model-cards-grid">${poseCardsHtml}</div>
    ` : ""}
    ${advancedHtml}`;

  _views.set(containerEl, opts);
  syncCardsInContainer(containerEl);

  containerEl.querySelector(".js-close-dock")?.addEventListener("click", () => onCloseDock?.());

  const srcSel = containerEl.querySelector(".js-dl-source");
  srcSel?.addEventListener("change", () => {
    state.preferredSourceId = srcSel.value;
    for (const [el, vOpts] of Array.from(_views.entries())) {
      if (!el.isConnected) {
        _views.delete(el);
        continue;
      }
      renderModelCenter(el, vOpts || opts);
    }
  });

  for (const btn of containerEl.querySelectorAll(".js-btn-dl")) {
    btn.addEventListener("click", async () => {
      const mid = btn.dataset.mid;
      const src = state.preferredSourceId || "hf_mirror";
      try {
        const res = await api.downloadModel(mid, src);
        _downloads[mid] = res.download;
        syncCardsInContainer(containerEl);
        if (res.download && res.download.busy) {
          toast(res.download.error || "");
          return;
        }
        ensurePolling(toast, onModelsUpdated);
      } catch (e) {
        toast(tr("toastDlStartFail", { msg: e.message }));
      }
    });
  }

  for (const btn of containerEl.querySelectorAll(".js-btn-cancel")) {
    btn.addEventListener("click", async () => {
      const mid = btn.dataset.mid;
      try {
        const res = await api.cancelModelDownload(mid);
        if (res.download) _downloads[mid] = res.download;
        syncCardsInContainer(containerEl);
      } catch (e) {
        toast(tr("toastDlCancelFail", { msg: e.message }));
      }
    });
  }

  for (const btn of containerEl.querySelectorAll(".js-btn-use")) {
    btn.addEventListener("click", async () => {
      const mid = btn.dataset.mid;
      const kind = btn.dataset.kind || "matting";
      try {
        if (kind === "pose") {
          await api.saveConfig({ pose_model: mid });
          state.settings.pose_model = mid;
          const sess = getSelectedSession();
          if (sess && sess.has_matte && sess.b1_override == null && sess.b2_override == null) {
            try {
              const updated = await api.recompute(sess.sid, { params: { pose_model: mid } });
              upsertSession(updated);
            } catch {
              // 忽略单张预览即时重算异常，配置已保存
            }
          }
          onModelsUpdated(false);
          toast(tr("toastPoseSwitched", { id: mid }));
        } else {
          await api.saveConfig({ matting_model: mid });
          state.settings.matting_model = mid;
          const sel = document.getElementById("selModel");
          if (sel) sel.value = mid;
          onModelsUpdated(false);
          toast(tr("toastMattingSwitched", { id: mid }));
        }
      } catch (e) {
        toast(tr("toastSwitchFail", { msg: e.message }));
      }
    });
  }

  for (const btn of containerEl.querySelectorAll(".js-btn-open-models")) {
    btn.addEventListener("click", async () => {
      const dirKind = btn.dataset.dirKind || "matting";
      try {
        await api.openModelsDir(dirKind);
        toast(tr(dirKind === "pose" ? "toastOpenedPoseDir" : "toastOpenedMattingDir"));
      } catch (e) {
        toast(tr("toastOpenDirFail", { msg: e.message }));
      }
    });
  }

  for (const btn of containerEl.querySelectorAll(".js-btn-rescan")) {
    btn.addEventListener("click", async () => {
      try {
        const res = await api.getModels();
        state.models = res.models || [];
        state.poseModels = res.pose_models || [];
        onModelsUpdated(false);
        toast(tr("toastRescanned"));
      } catch (e) {
        toast(tr("toastRescanFail", { msg: e.message }));
      }
    });
  }

  const fileInp = containerEl.querySelector(".js-inp-onnx");
  const btnImp = containerEl.querySelector(".js-btn-import");
  if (fileInp && btnImp) {
    btnImp.addEventListener("click", () => fileInp.click());
    fileInp.addEventListener("change", async (e) => {
      const f = e.target.files?.[0];
      fileInp.value = "";
      if (!f) return;
      const sz = Number(containerEl.querySelector(".js-onnx-size")?.value || 1024);
      toast(tr("toastImporting", { name: f.name }));
      try {
        const res = await api.importOnnx(f, sz);
        state.models = res.models || [];
        if (res.pose_models) state.poseModels = res.pose_models;
        await api.saveConfig({ matting_model: res.model.id });
        state.settings.matting_model = res.model.id;
        onModelsUpdated(true);
        toast(tr("toastImported", { id: res.model.id }));
      } catch (err) {
        toast(tr("toastImportFail", { msg: err.message }));
      }
    });
  }

  if (hasActiveDownload()) ensurePolling(toast, onModelsUpdated);
}
