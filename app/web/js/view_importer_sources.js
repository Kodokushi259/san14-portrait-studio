// 「导入游戏」素材挑选条（队列素材 / output 成品，可多选）与「素材 → 槽位」配对写入区
import { api, authUrl } from "./api.js";
import { tr } from "./i18n.js";
import { getSelectedSession, state } from "./state.js";
import {
  clickSelect,
  esc,
  filteredSlots,
  impState,
  openConfirmDialog,
  slotDisplayLabel,
} from "./importer_state.js";

const PAIR_ROWS_MAX = 6;
const PROGRESS_POLL_MS = 350;
const PLACEHOLDER_ICON = `<svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3.5" width="14" height="13" rx="2"/><circle cx="7.4" cy="7.6" r="1.3"/><path d="M3.6 14.2 8 10l3.2 3.1 2-1.9 3.2 3"/></svg>`;

function sessThumbVer(s) {
  const sig = JSON.stringify([s.matting_info || null, s.override_512 || null, s.face_override || null, s.params?.bg_preset || ""]);
  let h = 0;
  for (let i = 0; i < sig.length; i += 1) h = (h * 31 + sig.charCodeAt(i)) | 0;
  return (h >>> 0).toString(36);
}

// 把选择键解析成可展示、可提交的素材描述；失效（被删除 / 文件已不存在）的返回 null
export function resolveSource(key) {
  if (key.startsWith("s:")) {
    const s = state.sessions.find((x) => x.sid === key.slice(2));
    if (!s) return null;
    return {
      key,
      kind: "queue",
      sid: s.sid,
      label: s.name,
      ready: Boolean(s.has_matte),
      staleOutput: Boolean(s.has_matte && s.status !== "exported"),
      thumb: s.has_matte ? authUrl(`/api/sessions/${s.sid}/image/preview_512_rgb?v=${sessThumbVer(s)}`) : "",
    };
  }
  if (key.startsWith("o:")) {
    const o = impState.outputSets.find((x) => x.stem === key.slice(2));
    if (!o) return null;
    return {
      key,
      kind: "output",
      stem: o.stem,
      label: o.stem,
      ready: Boolean(o.complete),
      thumb: o.files["512"] ? authUrl(`/api/importer/output-thumb?stem=${encodeURIComponent(o.stem)}&v=${o.mtime}`) : "",
    };
  }
  return null;
}

function sourceKeysOfKind(kind) {
  if (kind === "output") return impState.outputSets.map((o) => `o:${o.stem}`);
  return state.sessions.map((s) => `s:${s.sid}`);
}

function sourcePrefixOfKind(kind) {
  return kind === "output" ? "o:" : "s:";
}

// 丢弃已失效、未就绪或不属于当前来源的已选素材（杜绝 "s:" 与 "o:" 混选）
function pruneSources() {
  const prefix = sourcePrefixOfKind(impState.srcKind);
  impState.selSources = impState.selSources.filter((k) => k.startsWith(prefix) && resolveSource(k)?.ready);
  if (impState.srcAnchor && !impState.selSources.includes(impState.srcAnchor)) {
    impState.srcAnchor = impState.selSources[impState.selSources.length - 1] || null;
  }
}

export async function fetchOutputSets(toast, silent = false) {
  try {
    const res = await api.importerOutputSets();
    impState.outputSets = res.sets || [];
    impState.outputDir = res.output_dir || "";
    impState.outputLoaded = true;
  } catch (err) {
    if (!silent) toast(tr("toastImpOutputFail", { msg: err.message }));
  }
}

// 用户未手动挑选素材时，跟随左侧队列的当前选中项（仅队列来源模式生效）
export function followSidebarSelection() {
  if (impState.srcTouched || impState.srcKind !== "queue") {
    pruneSources();
    return;
  }
  const sess = getSelectedSession();
  impState.selSources = sess && sess.has_matte ? [`s:${sess.sid}`] : [];
}

function renderSourceStrip(host, ctx) {
  const strip = host.querySelector("#impSrcStrip");
  if (!strip) return;
  const kind = impState.srcKind;
  const keys = sourceKeysOfKind(kind);
  strip.replaceChildren();
  if (!keys.length) {
    const empty = document.createElement("div");
    empty.className = "imp-src-empty";
    empty.textContent = kind === "output"
      ? tr("impOutputEmpty", { dir: impState.outputDir || "output\\" })
      : tr("impQueueEmpty");
    strip.append(empty);
    return;
  }
  const multi = impState.selSources.length > 1;
  for (const key of keys) {
    const src = resolveSource(key);
    if (!src) continue;
    const idx = impState.selSources.indexOf(key);
    const card = document.createElement("button");
    card.type = "button";
    card.className = "imp-src-card" + (idx >= 0 ? " is-selected" : "") + (src.ready ? "" : " is-disabled");
    card.title = src.ready
      ? (src.staleOutput ? `${src.label}\n${tr("impOutputStaleTip")}` : src.label)
      : `${src.label}\n${tr(kind === "output" ? "impSrcIncomplete" : "impSrcPending")}`;
    const th = document.createElement("div");
    th.className = "imp-src-thumb";
    if (src.thumb) {
      const img = document.createElement("img");
      img.src = src.thumb;
      img.alt = "";
      img.loading = "lazy";
      img.decoding = "async";
      th.append(img);
    } else {
      th.innerHTML = PLACEHOLDER_ICON;
    }
    if (src.staleOutput) {
      const staleTag = document.createElement("span");
      staleTag.className = "imp-src-tag-stale";
      staleTag.textContent = tr("impOutputStaleHint");
      th.append(staleTag);
    }
    if (idx >= 0 && multi) {
      const badge = document.createElement("span");
      badge.className = "imp-order-badge";
      badge.textContent = String(idx + 1);
      th.append(badge);
    }
    const nm = document.createElement("div");
    nm.className = "imp-src-name";
    nm.textContent = src.ready ? src.label : `${src.label} · ${tr(kind === "output" ? "impSrcIncompleteShort" : "impSrcPendingShort")}`;
    card.append(th, nm);
    card.addEventListener("click", (ev) => {
      if (!src.ready) {
        ctx.toast(tr(kind === "output" ? "impSrcIncomplete" : "impSrcPending"));
        return;
      }
      const readyKeys = keys.filter((k) => resolveSource(k)?.ready);
      const r = clickSelect(impState.selSources, readyKeys, key, impState.srcAnchor, ev);
      impState.selSources = r.selected;
      impState.srcAnchor = r.anchor;
      impState.srcTouched = true;
      renderSourceStrip(host, ctx);
      renderTransfer(host, ctx);
    });
    strip.append(card);
  }
}

export function renderSourcePanel(host, ctx) {
  const box = host.querySelector("#impSrcPanel");
  if (!box) return;
  pruneSources();
  const qCount = state.sessions.filter((s) => s.has_matte).length;
  const oCount = impState.outputSets.filter((o) => o.complete).length;
  const kind = impState.srcKind;
  box.innerHTML = `
    <div class="imp-src-head">
      <div class="segmented" role="group">
        <button type="button" class="seg-btn ${kind === "queue" ? "active" : ""}" data-kind="queue" aria-pressed="${kind === "queue"}" title="${esc(tr("impSrcQueueTip"))}">${esc(tr("impSrcQueue"))} <span class="imp-cat-count">${qCount}</span></button>
        <button type="button" class="seg-btn ${kind === "output" ? "active" : ""}" data-kind="output" aria-pressed="${kind === "output"}" title="${esc(tr("impSrcOutputTip"))}">${esc(tr("impSrcOutput"))} <span class="imp-cat-count">${oCount}</span></button>
      </div>
      <span class="imp-sel-hint">${esc(tr("impSelHint"))}</span>
      <div class="imp-src-actions">
        <button type="button" id="btnImpSrcAll" class="btn btn-ghost btn-xs">${esc(tr("impSelectAll"))}</button>
        ${kind === "output" ? `<button type="button" id="btnImpOutRefresh" class="btn btn-ghost btn-xs">${esc(tr("impBtnRefreshOutputs"))}</button>` : ""}
      </div>
    </div>
    <div id="impSrcStrip" class="imp-src-strip"></div>`;

  for (const b of box.querySelectorAll(".seg-btn[data-kind]")) {
    b.addEventListener("click", async () => {
      const nextKind = b.dataset.kind;
      if (impState.srcKind === nextKind) return;
      const hadSelection = impState.selSources.length > 0 || impState.selSlots.length > 0;
      impState.srcKind = nextKind;
      if (hadSelection) {
        impState.selSources = [];
        impState.srcAnchor = null;
        impState.selSlots = [];
        impState.slotAnchor = null;
        impState.srcTouched = true;
        impState.pairExpanded = false;
        ctx.rerenderSlots?.();
        ctx.toast(tr("impSourceChangedCleared"));
      }
      if (impState.srcKind === "output" && !impState.outputLoaded) await fetchOutputSets(ctx.toast);
      if (impState.srcKind !== nextKind) return;
      renderSourcePanel(host, ctx);
    });
  }
  box.querySelector("#btnImpSrcAll").addEventListener("click", () => {
    const readyKeys = sourceKeysOfKind(impState.srcKind).filter((k) => resolveSource(k)?.ready);
    const allSelected = readyKeys.length > 0 && readyKeys.every((k) => impState.selSources.includes(k));
    impState.selSources = allSelected ? [] : [...readyKeys];
    impState.srcAnchor = impState.selSources[impState.selSources.length - 1] || null;
    impState.srcTouched = true;
    renderSourceStrip(host, ctx);
    renderTransfer(host, ctx);
  });
  const btnRefresh = box.querySelector("#btnImpOutRefresh");
  if (btnRefresh) {
    btnRefresh.addEventListener("click", async () => {
      await fetchOutputSets(ctx.toast);
      renderSourcePanel(host, ctx);
    });
  }
  renderSourceStrip(host, ctx);
  renderTransfer(host, ctx);
}

function slotById(id) {
  return impState.slots.find((s) => s.id === id) || null;
}

function applyServerSlots(res) {
  if (res.status) impState.status = res.status;
  for (const s of res.slots || []) {
    const i = impState.slots.findIndex((x) => x.id === s.id);
    if (i >= 0) impState.slots[i] = s;
  }
}

function summarizeFailures(results) {
  const bad = (results || []).filter((r) => !r.ok);
  if (!bad.length) return "";
  const first = bad[0];
  return `${formatFaceId(first.face_id)}: ${first.error}${bad.length > 1 ? tr("impMoreErrors", { n: bad.length - 1 }) : ""}`;
}

function formatFaceId(rawFace) {
  const f = String(rawFace || "").trim().replace(/^face_/i, "");
  if (!f) return "...";
  const slot = slotById(f);
  return slot ? slotDisplayLabel(slot) : f;
}

function buildProgressMarkup(prog) {
  if (!prog) return "";
  const total = Math.max(0, Number(prog.total || 0));
  const done = Math.max(0, Math.min(Number(prog.done || 0), total || Number(prog.done || 0)));
  const face = formatFaceId(prog.current_face);
  const labelText = tr("impWritingProgress", { done, total, face });
  const barAttrs = total > 0 && done > 0
    ? `max="${total}" value="${done}"`
    : (total > 0 ? `max="${total}"` : "");
  return `
    <div class="imp-progress-box">
      <div id="impWriteProgressLabel" class="imp-progress-label" role="status" aria-live="polite">${esc(labelText)}</div>
      <progress id="impWriteProgress" class="imp-progress-bar" ${barAttrs} aria-labelledby="impWriteProgressLabel"></progress>
    </div>`;
}

function updateProgressDom(host) {
  const prog = impState.progress;
  const labelEl = host.querySelector("#impWriteProgressLabel");
  const barEl = host.querySelector("#impWriteProgress");
  if (!prog || !labelEl || !barEl) return;
  const total = Math.max(0, Number(prog.total || 0));
  const done = Math.max(0, Math.min(Number(prog.done || 0), total || Number(prog.done || 0)));
  const face = formatFaceId(prog.current_face);
  labelEl.textContent = tr("impWritingProgress", { done, total, face });
  if (total > 0 && done > 0) {
    barEl.max = total;
    barEl.value = done;
  } else {
    barEl.removeAttribute("value");
    if (total > 0) barEl.max = total;
    else barEl.removeAttribute("max");
  }
}

export function renderTransfer(host, ctx) {
  const box = host.querySelector("#impTransferBox");
  if (!box) return;
  const st = impState.status;
  const sources = impState.selSources.map(resolveSource).filter((x) => x && x.ready);
  const slots = impState.selSlots.map(slotById).filter(Boolean);
  const slotHistory = (st?.slot_history && typeof st.slot_history === "object") ? st.slot_history : {};
  const n = sources.length;
  const m = slots.length;
  const pairCount = Math.min(n, m);
  const restorable = slots.filter((s) => s.replaced && s.can_restore !== false);
  const legacyOnlySel = slots.filter((s) => s.replaced && s.can_restore === false);
  const hasBackup = Boolean(st?.has_backup);
  const writable = Boolean(st?.valid && !st.game_running && !impState.busy);
  const canApply = writable && hasBackup && n >= 1 && n === m;
  const canRestore = writable && hasBackup && restorable.length > 0;

  const visibleSlotIds = new Set(filteredSlots().map((s) => s.id));
  const hiddenSelCount = slots.filter((s) => !visibleSlotIds.has(s.id)).length;

  let hint = "";
  if (!n) hint = tr("impHintPickSrc");
  else if (!m) hint = tr("impHintPickSlot");
  else if (n !== m) hint = tr("impHintCountMismatch", { n, m });

  const hasOverflowPairs = pairCount > PAIR_ROWS_MAX;
  const showAllPairs = hasOverflowPairs && impState.pairExpanded;
  const visiblePairCount = showAllPairs ? pairCount : Math.min(pairCount, PAIR_ROWS_MAX);

  const rows = [];
  for (let i = 0; i < visiblePairCount; i += 1) {
    const src = sources[i];
    const slot = slots[i];
    const slotThumb = authUrl(`/api/importer/thumb/${encodeURIComponent(slot.id)}?v=${encodeURIComponent(slot.loc_sig)}`);
    const histLabel = slotHistory[slot.id]?.label ? String(slotHistory[slot.id].label) : "";
    const slotTitle = histLabel
      ? `${slotDisplayLabel(slot)} · ${tr("impHistoryTag", { label: histLabel })}`
      : slotDisplayLabel(slot);
    rows.push(`
      <li class="imp-pair-row">
        <span class="imp-pair-idx">${i + 1}</span>
        <span class="imp-pair-thumb">${src.thumb ? `<img src="${src.thumb}" alt="">` : PLACEHOLDER_ICON}</span>
        <span class="imp-pair-name" title="${esc(src.label)}">${esc(src.label)}</span>
        <span class="imp-pair-arrow" aria-hidden="true">→</span>
        <span class="imp-pair-thumb"><img src="${slotThumb}" alt=""></span>
        <span class="imp-pair-name" title="${esc(slotTitle)}">${esc(slotDisplayLabel(slot))}${slot.replaced ? ` <span class="imp-pair-tag${slot.legacy_unrestorable ? " is-legacy" : ""}">${esc(slot.legacy_unrestorable ? tr("impTagLegacy") : tr("impTagReplaced"))}</span>` : ""}</span>
      </li>`);
  }

  const pairFooterHtml = hasOverflowPairs
    ? `<div class="imp-pair-footer">
         ${showAllPairs ? "" : `<span class="imp-pair-more">${esc(tr("impPairMore", { n: pairCount - PAIR_ROWS_MAX }))}</span>`}
         <button type="button" id="btnImpTogglePairs" class="btn-link imp-pair-toggle" aria-expanded="${showAllPairs}">
           ${esc(showAllPairs ? tr("impPairCollapse") : tr("impPairExpand", { n: pairCount }))}
         </button>
       </div>`
    : "";

  const crossGroupHtml = hiddenSelCount > 0
    ? `<div class="imp-cross-note" role="status">${esc(tr("impCrossGroupNote", { n: hiddenSelCount }))}</div>`
    : "";

  const backupLockHtml = (st?.valid && !hasBackup)
    ? `<div class="imp-pair-hint is-danger">${esc(tr("impBackupWarnTitle"))}</div>`
    : (legacyOnlySel.length > 0 && restorable.length === 0)
      ? `<div class="imp-pair-hint">${esc(tr("impHintLegacyUnrestorable"))}</div>`
      : "";

  const progressHtml = (impState.busy && impState.progress) ? buildProgressMarkup(impState.progress) : "";

  const applyLabel = impState.busy ? tr("impWriting") : (n > 1 || m > 1 ? tr("impBtnApplyN", { n: pairCount }) : tr("impBtnApply"));
  box.innerHTML = `
    <div class="imp-pair-col">
      <div class="imp-pair-head">
        <span>${esc(tr("impPairHead", { n, m }))}</span>
        ${n || m ? `<button type="button" id="btnImpClearSel" class="btn-link">${esc(tr("impClearSel"))}</button>` : ""}
      </div>
      ${crossGroupHtml}
      ${rows.length ? `<ol class="imp-pair-list${showAllPairs ? " is-expanded" : ""}">${rows.join("")}</ol>` : ""}
      ${pairFooterHtml}
      ${progressHtml}
      ${backupLockHtml}
      ${hint ? `<div class="imp-pair-hint">${esc(hint)}</div>` : ""}
    </div>
    <div class="imp-cta-col">
      <button type="button" id="btnImpApply" class="btn btn-primary" ${canApply ? "" : "disabled"}>${esc(applyLabel)}</button>
      <button type="button" id="btnImpRestoreSel" class="btn btn-secondary btn-sm" ${canRestore ? "" : "disabled"}>${esc(tr("impBtnRestoreSel", { n: restorable.length }))}</button>
    </div>`;

  const btnClear = box.querySelector("#btnImpClearSel");
  if (btnClear) {
    btnClear.addEventListener("click", () => {
      impState.selSources = [];
      impState.selSlots = [];
      impState.srcAnchor = null;
      impState.slotAnchor = null;
      impState.srcTouched = true;
      impState.pairExpanded = false;
      ctx.rerender();
    });
  }

  const btnTogglePairs = box.querySelector("#btnImpTogglePairs");
  if (btnTogglePairs) {
    btnTogglePairs.addEventListener("click", () => {
      impState.pairExpanded = !impState.pairExpanded;
      renderTransfer(host, ctx);
    });
  }

  box.querySelector("#btnImpApply").addEventListener("click", async () => {
    if (!canApply) return;
    if (n === 1) {
      const targetSlot = slots[0];
      const extra = targetSlot.legacy_unrestorable
        ? tr("impConfirmOneExtraLegacy")
        : targetSlot.replaced
          ? tr("impConfirmOneExtraOverwrite")
          : tr("impConfirmOneExtraNew");
      const ok = await openConfirmDialog(
        tr("impConfirmOneTitle"),
        tr("impConfirmOneMsg", {
          src: sources[0].label,
          slot: slotDisplayLabel(targetSlot),
          extra,
        }),
        tr("impConfirmOneOk"),
        { tone: "primary" },
      );
      if (!ok) return;
    } else {
      const ok = await openConfirmDialog(
        tr("impConfirmBatchTitle"),
        tr("impConfirmBatchMsg", { n }),
        tr("impConfirmBatchOk"),
        { tone: "primary" },
      );
      if (!ok) return;
    }
    const items = sources.map((src, i) => (src.kind === "queue"
      ? { face_id: slots[i].id, sid: src.sid }
      : { face_id: slots[i].id, output_stem: src.stem }));
    impState.busy = true;
    impState.progress = {
      busy: true,
      action: "import",
      done: 0,
      total: items.length,
      current_face: items[0]?.face_id || "",
    };
    ctx.syncTopbarBusy?.();
    renderTransfer(host, ctx);

    let stopped = false;
    let pollInFlight = false;
    const pollOnce = async () => {
      if (stopped || pollInFlight || typeof api.importerProgress !== "function") return;
      pollInFlight = true;
      try {
        const p = await api.importerProgress();
        if (stopped || !p) return;
        const done = Math.max(0, Number(p.done ?? impState.progress?.done ?? 0));
        const total = Math.max(0, Number(p.total || items.length));
        const fallbackId = items[Math.min(done, Math.max(0, items.length - 1))]?.face_id || "";
        impState.progress = {
          busy: Boolean(p.busy),
          action: p.action || "import",
          done,
          total,
          current_face: p.current_face || fallbackId,
        };
        updateProgressDom(host);
      } catch {
        // 进度轮询异常不阻断主写入流程
      } finally {
        pollInFlight = false;
      }
    };
    const pollTimer = setInterval(pollOnce, PROGRESS_POLL_MS);

    try {
      const res = await api.importerApplyBatch(items, false);
      applyServerSlots(res);
      const fail = summarizeFailures(res.results);
      if (!res.failed) {
        ctx.toast(n === 1
          ? tr("toastImpApplied", { id: slotDisplayLabel(slotById(items[0].face_id)), sec: res.elapsed_s })
          : tr("toastImpAppliedN", { n: res.imported, sec: res.elapsed_s }));
      } else {
        ctx.toast(tr("toastImpAppliedPartial", { ok: res.imported, bad: res.failed, msg: fail }));
      }
    } catch (err) {
      ctx.toast(tr("toastImpApplyFail", { msg: err.message }));
    } finally {
      stopped = true;
      clearInterval(pollTimer);
      impState.progress = null;
      impState.busy = false;
      ctx.rerender();
    }
  });

  box.querySelector("#btnImpRestoreSel").addEventListener("click", async () => {
    if (!canRestore) return;
    const ids = restorable.map((s) => s.id);
    if (ids.length === 1) {
      const ok = await openConfirmDialog(
        tr("impConfirmRestoreOneTitle"),
        tr("impConfirmRestoreOneMsg", { slot: slotDisplayLabel(restorable[0]) }),
        tr("impConfirmRestoreSelOk"),
        { tone: "danger" },
      );
      if (!ok) return;
    } else {
      const ok = await openConfirmDialog(
        tr("impConfirmRestoreSelTitle"),
        tr("impConfirmRestoreSelMsg", { n: ids.length }),
        tr("impConfirmRestoreSelOk"),
        { tone: "danger" },
      );
      if (!ok) return;
    }
    impState.busy = true;
    ctx.syncTopbarBusy?.();
    renderTransfer(host, ctx);
    try {
      const res = await api.importerRestoreBatch(ids);
      applyServerSlots(res);
      if (!res.failed) {
        ctx.toast(ids.length === 1
          ? tr("toastImpRestoredOne", { id: slotDisplayLabel(slotById(ids[0])) })
          : tr("toastImpRestoredN", { n: res.restored }));
      } else {
        ctx.toast(tr("toastImpRestorePartial", { ok: res.restored, bad: res.failed, msg: summarizeFailures(res.results) }));
      }
    } catch (err) {
      ctx.toast(tr("toastImpRestoreFail", { msg: err.message }));
    } finally {
      impState.busy = false;
      ctx.rerender();
    }
  });
}

// 素材生成完成后（队列 SSE 推送），同步刷新挑选条里的缩略图与就绪状态
export function refreshSourcePanel(host, ctx) {
  followSidebarSelection();
  renderSourcePanel(host, ctx);
}
