import { api, authUrl } from "./api.js";
import { t, tr } from "./i18n.js";
import { openConfirmDialog } from "./importer_state.js";
import { markDeletedSids, state, unmarkDeletedSids, upsertSession } from "./state.js";
import { confirmLeaveMaskIfDirty } from "./view_mask_editor.js";

const VALID_EXT = /\.(png|jpe?g|webp|bmp)$/i;
const PLACEHOLDER_SVG = `<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3.5" width="14" height="13" rx="2"/><circle cx="7.4" cy="7.6" r="1.3"/><path d="M3.6 14.2 8 10l3.2 3.1 2-1.9 3.2 3"/></svg>`;

let _toast = () => {};
// 按内容签名稳定缓存缩略图版本，避免切换选中项时重复闪烁加载
const _thumbCache = new Map();

function thumbVersion(s) {
  const sig = JSON.stringify([
    s.has_matte ? 1 : 0,
    s.matting_info || null,
    s.override_512 || null,
    s.face_override || null,
    s.params?.bg_preset || "",
  ]);
  const prev = _thumbCache.get(s.sid);
  if (prev && prev.sig === sig) return prev.v;
  const v = (prev?.v || 0) + 1;
  _thumbCache.set(s.sid, { sig, v });
  return v;
}

// 加入素材后的提示：已加入 n 张，其中 r 张已带回上次微调，跳过 m 张已在队列中的图，跳过 k 张已生成过的图
function addSummary(added, dup, done, restored = 0) {
  const parts = [];
  if (added) parts.push(tr("toastAddedN", { n: added }));
  if (restored) parts.push(tr("toastTuningRestoredN", { r: restored }));
  if (dup) parts.push(tr("toastSkipDupN", { m: dup }));
  if (done) parts.push(tr("toastSkipDoneN", { k: done }));
  return parts.join(tr("listSep"));
}

// 队列分组折叠状态（只在本次打开期间记住）
const _collapsed = new Set();
// 最近一次导入被 output 索引跳过的素材（用于一键「仍加入返工」，无需重新选择文件）
// null | { kind: "files", items: [{ file, folder }] } | { kind: "scanInput", count: number }
let _skippedDone = null;
let _reworking = false;

function renderReworkBanner() {
  const box = document.getElementById("reworkBanner");
  const txt = document.getElementById("reworkBannerText");
  const btn = document.getElementById("btnReworkSkipped");
  if (!box || !txt) return;
  const count = _skippedDone
    ? (_skippedDone.kind === "files" ? _skippedDone.items.length : _skippedDone.count)
    : 0;
  box.hidden = count <= 0;
  if (count <= 0) return;
  txt.textContent = tr("reworkBannerText", { k: count });
  if (_skippedDone.kind === "files") {
    const names = _skippedDone.items.slice(0, 5).map((x) => x.file.name);
    const more = _skippedDone.items.length > 5 ? ` …(+${_skippedDone.items.length - 5})` : "";
    box.title = names.join("、") + more;
  } else {
    box.title = tr("reworkBannerInputTip");
  }
  if (btn) btn.disabled = _reworking;
}

function folderOf(path) {
  const p = String(path || "").replace(/\\/g, "/").replace(/^\/+/, "");
  const i = p.lastIndexOf("/");
  return i > 0 ? p.slice(0, i) : "";
}

function duplicateCount() {
  const seen = new Map();
  for (const s of state.sessions) {
    if (s.src_sha1) seen.set(s.src_sha1, (seen.get(s.src_sha1) || 0) + 1);
  }
  let n = 0;
  for (const c of seen.values()) n += Math.max(0, c - 1);
  return n;
}

function hasManualEdits(s) {
  return Boolean(
    s?.matting_info?.edited_manually
    || s?.face_override
    || s?.override_512
    || s?.override_1024
    || s?.override_2048
    || s?.b1_override != null
    || s?.b2_override != null,
  );
}

export function updateBatchProgress() {
  const box = document.getElementById("batchProgress");
  const txt = document.getElementById("batchProgressText");
  const bar = document.getElementById("batchProgressBar");
  if (!box || !txt || !bar) return;
  if (!state.runningBatch) {
    box.hidden = true;
    return;
  }
  const targets = state.batchTargets;
  const inBatch = targets && targets.size
    ? state.sessions.filter((s) => targets.has(s.sid))
    : state.sessions;
  const total = inBatch.length;
  if (!total) {
    box.hidden = true;
    return;
  }
  const done = inBatch.filter((s) => s.status !== "pending" && s.status !== "running").length;
  const running = inBatch.find((s) => s.status === "running");
  const nextPending = inBatch.find((s) => s.status === "pending");
  const cur = running || (done > 0 ? nextPending : null);
  txt.textContent = cur
    ? tr("batchProgressText", { done, total, name: cur.name })
    : tr("batchProgressIdle", { total });
  bar.max = Math.max(1, total);
  bar.value = Math.min(done, total);
  box.hidden = false;
}

function updateRunRemainingButton() {
  const btnPick = document.getElementById("btnPickFiles");
  const btnRun = document.getElementById("btnRunRemaining");
  const btnAll = document.getElementById("btnRunBatch");
  const tabImp = document.querySelector('.tab[data-tab="importer"]');
  const label = btnRun?.querySelector("span");
  const total = state.sessions.length;
  const unexported = state.sessions.filter((s) => s.status !== "exported").length;
  const hasAnyDone = state.sessions.some((s) => s.has_matte || s.status === "ready" || s.status === "exported");

  if (total === 0) {
    if (btnPick) {
      btnPick.classList.add("btn-primary");
      btnPick.classList.remove("btn-soft-accent");
    }
    if (btnRun) {
      btnRun.disabled = true;
      btnRun.classList.remove("btn-primary");
      btnRun.classList.add("btn-secondary");
    }
    if (btnAll) btnAll.disabled = true;
    if (label) label.textContent = tr("btnRunRemaining");
    if (tabImp) tabImp.classList.remove("is-next-step");
  } else if (unexported > 0) {
    if (btnPick) {
      btnPick.classList.remove("btn-primary");
      btnPick.classList.add("btn-soft-accent");
    }
    if (btnRun) {
      btnRun.disabled = state.runningBatch;
      btnRun.classList.add("btn-primary");
      btnRun.classList.remove("btn-secondary");
    }
    if (btnAll) btnAll.disabled = state.runningBatch;
    if (label) {
      label.textContent = hasAnyDone
        ? tr("btnRunRemainingCount", { n: unexported })
        : tr("btnStartBatchCount", { n: unexported });
    }
    if (tabImp) tabImp.classList.remove("is-next-step");
  } else {
    if (btnPick) {
      btnPick.classList.remove("btn-primary");
      btnPick.classList.add("btn-soft-accent");
    }
    if (btnRun) {
      btnRun.disabled = true;
      btnRun.classList.remove("btn-primary");
      btnRun.classList.add("btn-secondary");
    }
    if (btnAll) btnAll.disabled = state.runningBatch;
    if (label) label.textContent = tr("btnAllExported");
    if (tabImp) tabImp.classList.add("is-next-step");
  }
}

function formatQueueMeta(s) {
  if (s.error) return { text: s.error, title: s.error };
  if (s.matting_info?.model_id || s.matting_info?.skipped_matting) {
    const rawModel = String(s.matting_info?.model_id || "");
    const rawAlign = String(s.align_info?.method || "");
    const techTip = [rawModel, rawAlign].filter(Boolean).join(" · ");
    let text = "";
    if (s.matting_info?.skipped_matting) {
      text = tr("qAlphaSkip");
    } else if (/birefnet/i.test(rawModel)) {
      text = tr("qModelFast");
    } else if (/ben2/i.test(rawModel)) {
      text = tr("qModelHQ");
    } else {
      const spec = state.models.find((m) => m.id === rawModel);
      text = spec
        ? (state.lang === "zh-Hant" ? (spec.name_zh_hant || spec.name_zh_hans) : spec.name_zh_hans)
        : rawModel;
    }
    return { text: text || tr("qMetaPending"), title: techTip };
  }
  return {
    text: s.src_size?.[0] ? `${s.src_size[0]}×${s.src_size[1]}` : tr("qMetaPending"),
    title: "",
  };
}

export function renderQueue(onSelect) {
  const list = document.getElementById("queueList");
  const cnt = document.getElementById("queueCount");
  const btnClear = document.getElementById("btnClearQueue");
  const btnDedupe = document.getElementById("btnDedupeQueue");
  cnt.textContent = `${state.sessions.length}`;
  if (btnClear) btnClear.disabled = state.sessions.length === 0;
  const dups = duplicateCount();
  if (btnDedupe) {
    btnDedupe.hidden = dups === 0;
    btnDedupe.textContent = tr("btnDedupe", { n: dups });
  }
  updateRunRemainingButton();
  updateBatchProgress();
  renderReworkBanner();
  list.replaceChildren();

  if (!state.sessions.length) {
    const empty = document.createElement("li");
    empty.className = "queue-empty";
    empty.textContent = tr("queueEmptyHint");
    list.append(empty);
    return;
  }

  // 按来源文件夹分组（按首次出现的顺序）；只有一组且不是文件夹时不显示组标题
  const groups = new Map();
  for (const s of state.sessions) {
    const key = s.src_folder || "";
    if (!groups.has(key)) groups.set(key, []);
    groups.get(key).push(s);
  }
  const showHeaders = groups.size > 1 || !groups.has("");
  for (const [key, items] of groups) {
    const collapsed = showHeaders && _collapsed.has(key);
    if (showHeaders) {
      const head = document.createElement("li");
      head.className = "queue-group" + (collapsed ? " is-collapsed" : "");
      const exported = items.filter((x) => x.status === "exported").length;
      const label = key || tr("qGroupLoose");
      head.title = key || tr("qGroupLooseTip");
      const caret = document.createElement("span");
      caret.className = "queue-group-caret";
      caret.textContent = collapsed ? "▸" : "▾";
      const nm = document.createElement("span");
      nm.className = "queue-group-name";
      nm.textContent = label;
      const meta = document.createElement("span");
      meta.className = "queue-group-meta";
      meta.textContent = tr("qGroupMeta", { n: items.length, done: exported });
      head.append(caret, nm, meta);
      head.addEventListener("click", () => {
        if (_collapsed.has(key)) _collapsed.delete(key);
        else _collapsed.add(key);
        renderQueue(onSelect);
      });
      list.append(head);
    }
    if (collapsed) continue;
    for (const s of items) list.append(buildQueueItem(s, onSelect));
  }
}

function buildQueueItem(s, onSelect) {
  {
    const li = document.createElement("li");
    li.className = "queue-item" + (s.sid === state.selectedSid ? " active" : "");
    li.dataset.sid = s.sid;

    // 左侧缩略图（已生成复用 512 实底轻图，未生成显示真实原图缩略图，失败回退占位图标）
    const thumb = document.createElement("div");
    thumb.className = "queue-thumb";
    const img = document.createElement("img");
    img.src = s.has_matte
      ? authUrl(`/api/sessions/${s.sid}/image/preview_512_rgb?v=${thumbVersion(s)}`)
      : authUrl(`/api/sessions/${s.sid}/image/source_thumb`);
    img.alt = "";
    img.loading = "lazy";
    img.decoding = "async";
    img.addEventListener("error", () => {
      thumb.innerHTML = PLACEHOLDER_SVG;
    }, { once: true });
    thumb.append(img);

    const body = document.createElement("div");
    body.className = "queue-body";

    const titleRow = document.createElement("div");
    titleRow.className = "queue-title-row";
    const nm = document.createElement("div");
    nm.className = "queue-name";
    nm.textContent = s.name;
    nm.title = s.name;
    titleRow.append(nm);

    const fbList = [];
    if (s.matting_info?.fallback_reason) {
      fbList.push({ label: tr("fbCpu"), tip: s.matting_info.fallback_reason });
    }
    if (s.align_info?.degraded) {
      fbList.push({ label: tr("fbAlign"), tip: tr("fbAlignTip", { method: s.align_info.method || tr("fbAlignDefault") }) });
    }
    const splitSrc = s.info_2048?.source;
    const b2Src = s.info_2048?.b2_source;
    const isSplitManual = splitSrc === "manual" || b2Src === "manual";
    const splitOk = ["blazepose", "rtmo"].includes(splitSrc);
    const b2Ok = ["blazepose_waist", "rtmo_waist"].includes(b2Src);
    const isTorsoEst = ["blazepose_torso_est", "rtmo_torso_est"].includes(b2Src);
    if (!isSplitManual && s.info_2048 && (
      (splitSrc && !splitOk)
      || (b2Src && !b2Ok)
    )) {
      fbList.push({
        label: isTorsoEst ? tr("fbWaistEst") : tr("fbSplit"),
        tip: tr("fbSplitTip", { a: splitSrc || "-", b: b2Src || "-" }),
      });
    }

    const meta = document.createElement("div");
    meta.className = "queue-meta" + (s.error ? " is-error" : "");
    const metaInfo = formatQueueMeta(s);
    meta.textContent = metaInfo.text;
    if (metaInfo.title) meta.title = metaInfo.title;

    body.append(titleRow, meta);

    if (fbList.length) {
      const badges = document.createElement("div");
      badges.className = "queue-badges";
      for (const fb of fbList) {
        const badge = document.createElement("span");
        badge.className = "fallback-pill";
        badge.textContent = fb.label;
        badge.title = fb.tip;
        badges.append(badge);
      }
      body.append(badges);
    }

    const right = document.createElement("div");
    right.className = "queue-right";

    const pill = document.createElement("span");
    pill.className = `status-pill status-${s.status}`;
    pill.textContent = t(state.lang, `st_${s.status}`);

    const del = document.createElement("button");
    del.type = "button";
    del.className = "queue-del";
    del.textContent = "×";
    del.title = tr("qRemove");
    del.setAttribute("aria-label", `${tr("qRemove")} ${s.name}`);
    del.addEventListener("click", async (e) => {
      e.stopPropagation();
      if (hasManualEdits(s)) {
        const ok = await openConfirmDialog(
          tr("qDelConfirmTitle"),
          tr("qDelConfirmMsg", { name: s.name }),
          tr("qDelConfirmOk"),
        );
        if (!ok) return;
      }
      markDeletedSids([s.sid]);
      try {
        await api.deleteSession(s.sid);
        _thumbCache.delete(s.sid);
        state.sessions = state.sessions.filter((x) => x.sid !== s.sid);
        if (state.selectedSid === s.sid) {
          state.selectedSid = state.sessions[0]?.sid || null;
        }
        if (state.runningBatch && !state.sessions.some((x) => x.status === "running" || x.status === "pending")) {
          state.runningBatch = false;
          state.batchTargets = null;
          document.getElementById("btnCancelBatch").hidden = true;
        }
        renderQueue(onSelect);
        onSelect();
      } catch (err) {
        unmarkDeletedSids([s.sid]);
        _toast(tr("toastDelFail", { msg: err.message }), { type: "error" });
      }
    });

    right.append(pill, del);
    li.append(thumb, body, right);
    li.addEventListener("click", async () => {
      if (state.activeTab === "mask" && state.selectedSid !== s.sid) {
        if (!(await confirmLeaveMaskIfDirty())) return;
      }
      state.selectedSid = s.sid;
      renderQueue(onSelect);
      onSelect();
    });
    return li;
  }
}

// 批处理被取消后的统一收尾（取消按钮回调与 SSE batch_cancelled 都会调用，幂等）
export async function endBatchCancelled(toast, onRefreshView) {
  if (!state.runningBatch) return;
  state.runningBatch = false;
  state.batchTargets = null;
  document.getElementById("btnCancelBatch").hidden = true;
  toast(tr("toastBatchCancelled"));
  try {
    const { sessions } = await api.listSessions();
    for (const s of sessions || []) upsertSession(s);
  } catch {
    // 同步失败时保留本地状态，后续 SSE 事件仍会纠正
  }
  renderQueue(onRefreshView);
}

// 递归读取拖入的目录条目（readEntries 每次只返回一批，需循环直到返回空数组）
async function collectEntryFiles(entry, out) {
  if (!entry) return;
  if (entry.isFile) {
    if (!VALID_EXT.test(entry.name)) return;
    try {
      const file = await new Promise((resolve, reject) => entry.file(resolve, reject));
      out.push({ file, folder: folderOf(entry.fullPath) });
    } catch {
      // 单个文件读取失败时跳过
    }
    return;
  }
  if (entry.isDirectory) {
    const reader = entry.createReader();
    for (;;) {
      let batch = [];
      try {
        batch = await new Promise((resolve, reject) => reader.readEntries(resolve, reject));
      } catch {
        break;
      }
      if (!batch.length) break;
      for (const child of batch) await collectEntryFiles(child, out);
    }
  }
}

export function bindBatchControls(toast, onRefreshView, onNeedModel = null) {
  _toast = toast;
  const dropZone = document.getElementById("dropZone");
  const fileInput = document.getElementById("fileInput");
  const dirInput = document.getElementById("dirInput");

  let _uploading = false;
  const setUploadUi = (active, done = 0, total = 0) => {
    const box = document.getElementById("uploadProgress");
    const txt = document.getElementById("uploadProgressText");
    const bar = document.getElementById("uploadProgressBar");
    if (box) box.hidden = !active;
    if (active) {
      if (txt) txt.textContent = tr("uploadProgress", { done, total });
      if (bar) {
        bar.max = Math.max(1, total);
        bar.value = Math.min(done, total);
      }
    }
    for (const id of ["btnPickFiles", "btnPickDir", "btnScanInput"]) {
      const btn = document.getElementById(id);
      if (btn) btn.disabled = active;
    }
    dropZone.classList.toggle("is-uploading", active);
  };

  // items: [{ file, folder }]；folder 为来源文件夹的相对路径（单独选的图片为空）
  const uploadFiles = async (items, force = false, hadAnyPicked = false) => {
    if (!items.length && !hadAnyPicked) return;
    if (_uploading) {
      toast(tr("toastUploadingBusy"), { type: "warn" });
      return;
    }
    const valid = items.filter((it) => VALID_EXT.test(it.file.name));
    if (!valid.length) {
      toast(tr("toastNoValidImg"));
      return;
    }
    _uploading = true;
    setUploadUi(true, 0, valid.length);
    let okCount = 0;
    let dupCount = 0;
    let doneCount = 0;
    let restoredCount = 0;
    let firstAddedSid = null;
    let processed = 0;
    let sinceRender = 0;
    const skippedItems = [];
    try {
      for (const { file, folder } of valid) {
        try {
          const res = await api.uploadFile(file, folder, force);
          if (res.duplicate) {
            dupCount += 1;
          } else if (res.already_done) {
            doneCount += 1;
            skippedItems.push({ file, folder });
          } else {
            upsertSession(res.session);
            if (!firstAddedSid) firstAddedSid = res.session.sid;
            if (!state.selectedSid) state.selectedSid = res.session.sid;
            if (res.tuning_restored) restoredCount += 1;
            okCount += 1;
            sinceRender += 1;
            if (sinceRender >= 5) {
              sinceRender = 0;
              renderQueue(onRefreshView);
            }
          }
        } catch (err) {
          toast(tr("toastAddFail", { name: file.name, msg: err.message }), { type: "error" });
        }
        processed += 1;
        setUploadUi(true, processed, valid.length);
      }
      if (force) {
        if (firstAddedSid) state.selectedSid = firstAddedSid;
        _skippedDone = null;
      } else if (skippedItems.length) {
        _skippedDone = { kind: "files", items: skippedItems };
      }
      renderQueue(onRefreshView);
      onRefreshView();
      if (force && okCount > 0) {
        toast(restoredCount > 0
          ? tr("toastReworkAddedTuning", { n: okCount, r: restoredCount })
          : tr("toastReworkAdded", { n: okCount }));
      } else {
        const summary = addSummary(okCount, dupCount, doneCount, restoredCount);
        if (summary) toast(summary);
      }
    } finally {
      _uploading = false;
      setUploadUi(false);
    }
  };
  const plainItems = (files) => Array.from(files).map((file) => ({ file, folder: "" }));

  document.getElementById("btnPickFiles").addEventListener("click", () => fileInput.click());
  document.getElementById("btnPickDir").addEventListener("click", () => dirInput.click());
  fileInput.addEventListener("change", (e) => {
    if (!e.target.files?.length) return;
    uploadFiles(plainItems(e.target.files), false, true);
    fileInput.value = "";
  });
  dirInput.addEventListener("change", (e) => {
    if (!e.target.files?.length) return;
    uploadFiles(Array.from(e.target.files).map((file) => ({ file, folder: folderOf(file.webkitRelativePath) })), false, true);
    dirInput.value = "";
  });

  dropZone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropZone.classList.add("drag-over");
  });
  dropZone.addEventListener("dragleave", () => dropZone.classList.remove("drag-over"));
  dropZone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropZone.classList.remove("drag-over");
    if (_uploading) {
      toast(tr("toastUploadingBusy"), { type: "warn" });
      return;
    }
    const dt = e.dataTransfer;
    if (!dt) return;
    // DataTransferItem 只在 drop 事件同步阶段有效，必须先同步取出 entry
    const entries = Array.from(dt.items || [])
      .filter((it) => it.kind === "file" && typeof it.webkitGetAsEntry === "function")
      .map((it) => it.webkitGetAsEntry())
      .filter(Boolean);
    if (entries.length) {
      (async () => {
        const files = [];
        for (const en of entries) await collectEntryFiles(en, files);
        await uploadFiles(files, false, true);
      })();
    } else if (dt.files?.length) {
      uploadFiles(plainItems(dt.files), false, true);
    }
  });

  document.getElementById("btnScanInput").addEventListener("click", async () => {
    if (_uploading) {
      toast(tr("toastUploadingBusy"), { type: "warn" });
      return;
    }
    try {
      const res = await api.scanInput("", false);
      for (const s of res.added) upsertSession(s);
      if (!state.selectedSid && state.sessions.length) state.selectedSid = state.sessions[0].sid;
      if (res.skipped_done > 0) {
        _skippedDone = { kind: "scanInput", count: res.skipped_done };
      }
      renderQueue(onRefreshView);
      onRefreshView();
      toast(res.count || res.skipped || res.skipped_done
        ? addSummary(res.count, res.skipped, res.skipped_done, res.tuning_restored || 0)
        : tr("toastInputEmpty"));
    } catch (err) {
      toast(tr("toastScanFail", { msg: err.message }), { type: "error" });
    }
  });

  document.getElementById("btnReworkSkipped")?.addEventListener("click", async () => {
    if (!_skippedDone || _reworking) return;
    const pending = _skippedDone;
    _reworking = true;
    renderReworkBanner();
    try {
      if (pending.kind === "files") {
        await uploadFiles(pending.items, true);
      } else {
        const res = await api.scanInput("", true);
        for (const s of res.added || []) upsertSession(s);
        if (res.added?.length) state.selectedSid = res.added[0].sid;
        _skippedDone = null;
        renderQueue(onRefreshView);
        onRefreshView();
        if (res.count > 0) {
          toast(res.tuning_restored > 0
            ? tr("toastReworkAddedTuning", { n: res.count, r: res.tuning_restored })
            : tr("toastReworkAdded", { n: res.count }));
        } else {
          const summary = addSummary(0, res.skipped || 0, res.skipped_done || 0, 0);
          if (summary) toast(summary);
        }
      }
    } catch (err) {
      toast(tr("toastScanFail", { msg: err.message }));
    } finally {
      _reworking = false;
      renderReworkBanner();
    }
  });

  document.getElementById("btnDismissRework")?.addEventListener("click", () => {
    _skippedDone = null;
    renderReworkBanner();
  });

  document.getElementById("btnDedupeQueue").addEventListener("click", async () => {
    const n = duplicateCount();
    if (!n) return;
    const ok = await openConfirmDialog(tr("qDedupeConfirmTitle"), tr("qDedupeConfirmMsg", { n }), tr("qDedupeConfirmOk"));
    if (!ok) return;
    try {
      const res = await api.dedupeSessions();
      const gone = new Set(res.removed || []);
      markDeletedSids(gone);
      for (const sid of gone) _thumbCache.delete(sid);
      state.sessions = state.sessions.filter((x) => !gone.has(x.sid));
      if (gone.has(state.selectedSid)) state.selectedSid = state.sessions[0]?.sid || null;
      renderQueue(onRefreshView);
      onRefreshView();
      toast(tr("toastDeduped", { n: res.count || 0 }));
    } catch (err) {
      toast(tr("toastDelFail", { msg: err.message }), { type: "error" });
    }
  });

  document.getElementById("btnClearQueue").addEventListener("click", async () => {
    if (!state.sessions.length) return;
    const ok = await openConfirmDialog(
      tr("qClearConfirmTitle"),
      tr("qClearConfirmMsg", { n: state.sessions.length }),
      tr("qClearConfirmOk"),
    );
    if (!ok) return;
    const prevSids = state.sessions.map((x) => x.sid);
    markDeletedSids(prevSids);
    try {
      await api.clearSessions();
      _thumbCache.clear();
      _skippedDone = null;
      state.sessions = [];
      state.selectedSid = null;
      state.runningBatch = false;
      state.batchTargets = null;
      document.getElementById("btnCancelBatch").hidden = true;
      renderQueue(onRefreshView);
      onRefreshView();
    } catch (err) {
      unmarkDeletedSids(prevSids);
      toast(tr("toastClearFail", { msg: err.message }), { type: "error" });
    }
  });

  const checkModelGuardForBatch = (targetSids, rematte) => {
    const hasModel = state.models.some((m) => m.installed);
    const alphaMode = document.getElementById("selAlphaMode")?.value || "auto";
    if (hasModel || alphaMode === "skip") return true;
    const targetSet = new Set(targetSids);
    const picked = state.sessions.filter((s) => targetSet.has(s.sid));
    const needsMatting = picked.some((s) => {
      if (!s.has_matte) return true;
      if (!rematte) return false;
      if (alphaMode === "force") return true;
      return !s.matting_info?.skipped_matting;
    });
    if (!needsMatting) return true;
    toast(tr("toastNeedModelForBatch"), { type: "warn", duration: 5500 });
    onNeedModel?.();
    return false;
  };

  // rematte=true：「全部生成」强制重新抠图覆盖全部；false：「继续生成未完成」沿用已有蒙版只补做没导出的
  const startBatch = async (targets, rematte) => {
    const params = {
      matting_model: document.getElementById("selModel").value,
      alpha_mode: document.getElementById("selAlphaMode").value,
      bottom_fade: document.getElementById("chkBottomFade").checked,
    };
    const targetSet = new Set(targets);
    const picked = state.sessions.filter((s) => targetSet.has(s.sid));
    // 提交前先把目标置为 pending，避免已导出会话让 finishBatchIfIdle 提前判定“全部完成”；
    // 放在 await 之前，防止后端先推送的 session_done 被这里覆盖回 pending
    const prevStatus = new Map(picked.map((s) => [s.sid, s.status]));
    for (const s of picked) s.status = "pending";
    state.runningBatch = true;
    state.batchTargets = new Set(targets);
    document.getElementById("btnCancelBatch").hidden = false;
    renderQueue(onRefreshView);
    try {
      await api.runBatch(targets, params, true, rematte);
      toast(tr("toastSubmitted", { n: targets.length }));
    } catch (err) {
      for (const s of picked) {
        if (prevStatus.has(s.sid) && s.status === "pending") s.status = prevStatus.get(s.sid);
      }
      state.runningBatch = false;
      state.batchTargets = null;
      document.getElementById("btnCancelBatch").hidden = true;
      renderQueue(onRefreshView);
      toast(tr("toastSubmitFail", { msg: err.message }), { type: "error" });
    }
  };

  document.getElementById("btnRunBatch").addEventListener("click", async () => {
    if (state.runningBatch) return;
    if (!state.sessions.length) {
      toast(tr("toastQueueEmpty"));
      return;
    }
    const allSids = state.sessions.map((s) => s.sid);
    if (!checkModelGuardForBatch(allSids, true)) return;
    const done = state.sessions.filter((s) => s.has_matte).length;
    if (done > 0) {
      const ok = await openConfirmDialog(
        tr("batchForceConfirmTitle"),
        tr("batchForceConfirmMsg", { n: state.sessions.length, done }),
        tr("batchForceConfirmOk"),
      );
      if (!ok) return;
    }
    await startBatch(allSids, true);
  });

  document.getElementById("btnRunRemaining").addEventListener("click", async () => {
    if (state.runningBatch) return;
    if (!state.sessions.length) {
      toast(tr("toastQueueEmpty"));
      return;
    }
    // 先向后端核对一次：output 里成品被手动删掉的“已导出”会改回未完成
    try {
      const { sessions } = await api.listSessions();
      for (const s of sessions || []) upsertSession(s);
      renderQueue(onRefreshView);
    } catch {
      // 核对失败时按本地状态继续
    }
    const targets = state.sessions.filter((s) => s.status !== "exported").map((s) => s.sid);
    if (!targets.length) {
      toast(tr("toastAllExported"));
      return;
    }
    if (!checkModelGuardForBatch(targets, false)) return;
    await startBatch(targets, false);
  });

  document.getElementById("btnCancelBatch").addEventListener("click", async () => {
    try {
      await api.cancelBatch();
    } catch (err) {
      toast(tr("toastCancelFail", { msg: err.message }));
      return;
    }
    await endBatchCancelled(toast, onRefreshView);
  });

  document.getElementById("btnOpenOutput").addEventListener("click", async () => {
    try {
      await api.openOutput();
    } catch (err) {
      toast(tr("toastOpenOutFail", { msg: err.message }));
    }
  });
}
