import { api, authUrl } from "./api.js";
import { tr } from "./i18n.js";
import { state } from "./state.js";
import {
  PAGE_SIZE,
  clickSelect,
  esc,
  filteredSlots,
  formatMb,
  impState,
  openConfirmDialog,
  slotDisplayLabel,
} from "./importer_state.js";
import {
  fetchOutputSets,
  followSidebarSelection,
  refreshSourcePanel,
  renderSourcePanel,
  renderTransfer,
} from "./view_importer_sources.js";

const DEFER_AFTER_INDEX = 24;
let silentRefreshSeq = 0;

function groupShortLabel(grp) {
  return tr(`impGrpShort_${grp}`);
}

async function fetchImporterData(toast, silent = false) {
  silentRefreshSeq += 1;
  impState.loading = true;
  try {
    const st = await api.importerStatus();
    impState.status = st;
    if (st.valid) {
      const res = await api.importerSlots();
      impState.slots = res.slots || [];
      const ids = new Set(impState.slots.map((s) => s.id));
      impState.selSlots = impState.selSlots.filter((id) => ids.has(id));
      if (!impState.selSlots.length) {
        impState.slotAnchor = null;
      } else if (impState.slotAnchor && !ids.has(impState.slotAnchor)) {
        impState.slotAnchor = impState.selSlots[impState.selSlots.length - 1] || null;
      }
    } else {
      impState.slots = [];
      impState.selSlots = [];
      impState.slotAnchor = null;
    }
    impState.loaded = true;
  } catch (err) {
    if (!silent) toast(tr("toastImpLoadFail", { msg: err.message }));
  } finally {
    impState.loading = false;
  }
  await fetchOutputSets(toast, true);
}

// 只更新网格卡片的选中样式与序号角标（不重建 DOM，避免缩略图闪烁与滚动跳动）
function markSlotSelection(gridEl) {
  const multi = impState.selSlots.length > 1;
  for (const el of gridEl.querySelectorAll(".imp-slot-card")) {
    const idx = impState.selSlots.indexOf(el.dataset.faceId);
    el.classList.toggle("is-selected", idx >= 0);
    let badge = el.querySelector(".imp-order-badge");
    if (idx >= 0 && multi) {
      if (!badge) {
        badge = document.createElement("span");
        badge.className = "imp-order-badge";
        el.querySelector(".imp-slot-thumb").append(badge);
      }
      badge.textContent = String(idx + 1);
    } else if (badge) {
      badge.remove();
    }
  }
}

function renderSlotGrid(host, ctx) {
  const gridEl = host.querySelector("#impGrid");
  const moreRow = host.querySelector("#impMoreRow");
  if (!gridEl || !moreRow) return;

  const list = filteredSlots();
  if (!list.length) {
    gridEl.replaceChildren();
    const empty = document.createElement("div");
    empty.className = "imp-empty";
    empty.textContent = impState.group === "replaced" ? tr("impNoReplaced") : tr("impNoMatch");
    gridEl.append(empty);
    moreRow.replaceChildren();
    return;
  }

  const slice = list.slice(0, impState.visibleLimit);
  const displayKeys = slice.map((s) => s.id);
  const slotHistory = (impState.status?.slot_history && typeof impState.status.slot_history === "object")
    ? impState.status.slot_history
    : {};
  const frag = document.createDocumentFragment();
  for (let i = 0; i < slice.length; i += 1) {
    const s = slice[i];
    const histEntry = slotHistory[s.id];
    const histLabel = histEntry && histEntry.label ? String(histEntry.label) : "";
    const histText = histLabel ? tr("impHistoryTag", { label: histLabel }) : "";
    const histShort = histLabel ? tr("impHistoryShort", { name: histLabel }) : "";

    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "imp-slot-card"
      + (i >= DEFER_AFTER_INDEX ? " is-deferred" : "")
      + (s.replaced ? " is-replaced" : "")
      + (s.legacy_unrestorable ? " is-legacy" : "");
    btn.dataset.faceId = s.id;
    const tipParts = [slotDisplayLabel(s)];
    if (s.legacy_unrestorable) tipParts.push(tr("impSlotLegacyTip"));
    if (histText) tipParts.push(histText);
    btn.title = tipParts.join("\n");

    const thumbBox = document.createElement("div");
    thumbBox.className = "imp-slot-thumb";
    const img = document.createElement("img");
    img.src = authUrl(`/api/importer/thumb/${encodeURIComponent(s.id)}?v=${encodeURIComponent(s.loc_sig)}`);
    img.alt = slotDisplayLabel(s);
    img.loading = "lazy";
    img.decoding = "async";
    thumbBox.append(img);

    if (s.grid_label) {
      const tl = document.createElement("span");
      tl.className = "imp-slot-tag-tl";
      tl.textContent = s.grid_label;
      thumbBox.append(tl);
    } else if (s.is_b) {
      const tl = document.createElement("span");
      tl.className = "imp-slot-tag-tl";
      tl.textContent = tr("impTagBVariant");
      thumbBox.append(tl);
    }

    if (s.replaced) {
      const trTag = document.createElement("span");
      trTag.className = s.legacy_unrestorable ? "imp-slot-tag-tr is-legacy" : "imp-slot-tag-tr";
      trTag.textContent = s.legacy_unrestorable ? tr("impTagLegacy") : tr("impTagReplaced");
      thumbBox.append(trTag);
    }

    const foot = document.createElement("div");
    foot.className = "imp-slot-foot";
    const idEl = document.createElement("span");
    idEl.className = "imp-slot-id";
    idEl.textContent = s.id;
    const grpEl = document.createElement("span");
    grpEl.className = "imp-slot-grp";
    const isVariant = Boolean(s.is_b) || /[a-z]$/i.test(String(s.id || ""));
    grpEl.textContent = isVariant ? tr("impSlotVariantSuffix") : groupShortLabel(s.group);
    foot.append(idEl, grpEl);

    btn.append(thumbBox, foot);
    if (histShort) {
      const histEl = document.createElement("div");
      histEl.className = "imp-slot-hist";
      histEl.textContent = histShort;
      histEl.title = histText;
      btn.append(histEl);
    }
    btn.addEventListener("click", (ev) => {
      const r = clickSelect(impState.selSlots, displayKeys, s.id, impState.slotAnchor, ev);
      impState.selSlots = r.selected;
      impState.slotAnchor = r.anchor;
      markSlotSelection(gridEl);
      renderTransfer(host, ctx);
    });
    frag.append(btn);
  }
  gridEl.replaceChildren(frag);
  markSlotSelection(gridEl);

  moreRow.replaceChildren();
  if (list.length > slice.length) {
    const remain = list.length - slice.length;
    const info = document.createElement("span");
    info.textContent = tr("impShowingCount", { shown: slice.length, total: list.length });
    const btnMore = document.createElement("button");
    btnMore.type = "button";
    btnMore.className = "btn btn-secondary btn-sm";
    btnMore.textContent = tr("impLoadMore", { n: Math.min(PAGE_SIZE, remain) });
    btnMore.addEventListener("click", () => {
      impState.visibleLimit += PAGE_SIZE;
      renderSlotGrid(host, ctx);
    });
    const btnAll = document.createElement("button");
    btnAll.type = "button";
    btnAll.className = "btn btn-ghost btn-sm";
    btnAll.textContent = tr("impShowAll", { total: list.length });
    btnAll.addEventListener("click", () => {
      impState.visibleLimit = list.length;
      renderSlotGrid(host, ctx);
    });
    moreRow.append(info, btnMore, btnAll);
  }
}

function normalizeStatus(raw) {
  return raw || {
    valid: false,
    game_dir: "",
    detected_dirs: [],
    game_running: false,
    game_process: "",
    has_backup: false,
    backup_mode: "missing",
    backup_source: "",
    backup_warning: "",
    is_mod_install: false,
    unrestorable_slots: [],
    replaced_slots: [],
    recoverable_slots_count: 0,
    tool_bins_bytes: 0,
    multi_dirs_detected: false,
    slot_history: {},
    counts: { total: 0, replaced: 0, new: 0, hist: 0, ancient: 0, generic: 0 },
  };
}

function buildStatusGroupHtml(st) {
  const c = st.counts || {};
  const toolBinsBytes = Number(st.tool_bins_bytes || 0);
  const binPillHtml = (st.valid && toolBinsBytes > 0)
    ? `<span class="imp-bin-pill" title="${esc(tr("impBinSizeTip"))}">${esc(tr("impBinSizeLabel", { mb: formatMb(toolBinsBytes) }))}</span>`
    : "";
  return st.valid
    ? `<span class="imp-status-pill is-ok"><span class="imp-status-dot"></span>${esc(tr("impConnOk", { total: c.total || 0 }))}</span>
       <span class="imp-count-pill">${esc(tr("impReplacedCnt", { n: c.replaced || 0 }))}</span>
       ${binPillHtml}`
    : `<span class="imp-status-pill is-warn"><span class="imp-status-dot"></span>${esc(tr("impConnNone"))}</span>`;
}

function buildDetectedBlockHtml(st) {
  const detectedDirs = Array.isArray(st.detected_dirs) ? st.detected_dirs : [];
  const showMultiDir = Boolean(st.multi_dirs_detected) || (!st.valid && detectedDirs.length > 1);
  if (showMultiDir && detectedDirs.length > 0) {
    const curDirLower = (st.game_dir || "").toLowerCase();
    const allChips = detectedDirs
      .map((d) => {
        const isCurrent = Boolean(st.valid && d.toLowerCase() === curDirLower);
        return `<button type="button" class="imp-chip-btn${isCurrent ? " is-current" : ""}" data-dir="${esc(d)}" aria-pressed="${isCurrent}">${isCurrent ? `<span class="imp-status-dot" aria-hidden="true"></span>` : ""}${esc(d)}</button>`;
      })
      .join("");
    return `<div class="imp-multidir-box" role="region">
      <div class="imp-multidir-title">${esc(tr("impMultiDirWarn"))}</div>
      <div class="imp-multidir-list">${allChips}</div>
    </div>`;
  }
  const detectedChips = detectedDirs
    .filter((d) => !st.valid || d.toLowerCase() !== (st.game_dir || "").toLowerCase())
    .map((d) => `<button type="button" class="imp-chip-btn" data-dir="${esc(d)}">${esc(d)}</button>`)
    .join("");
  return detectedChips
    ? `<div class="imp-detected-row"><span>${esc(tr("impDetectedLabel"))}</span>${detectedChips}</div>`
    : "";
}

function buildRunningBannerHtml(st) {
  return st.game_running
    ? `<div class="imp-warn-banner" role="alert">
         <span>${esc(tr("impGameRunning", { proc: st.game_process || "SAN14" }))}</span>
         <button type="button" id="btnImpRecheck" class="btn btn-secondary btn-xs">${esc(tr("impRecheck"))}</button>
       </div>`
    : "";
}

function formatSlotPreview(slotIds, maxShow = 6) {
  const list = Array.isArray(slotIds) ? slotIds : [];
  if (!list.length) return "";
  const shown = list.slice(0, maxShow).map((id) => `face_${id}`).join("、");
  return list.length > maxShow ? `${shown} 等 ${list.length} 个` : shown;
}

function buildBackupBannerHtml(st) {
  if (!st.valid) return "";
  const mode = st.backup_mode || (st.has_backup ? "full" : "missing");
  if (mode === "full") return "";
  const canAct = Boolean(!st.game_running && !impState.busy);
  if (mode === "partial") {
    return `<div class="imp-legacy-banner" role="status">
      <div class="imp-danger-main">
        <span class="imp-legacy-icon" aria-hidden="true">
          <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="10" cy="10" r="7.5"/><path d="M10 6.5v4.2"/><path d="M10 13.8h.01"/></svg>
        </span>
        <div class="imp-danger-copy">
          <div class="imp-legacy-title">${esc(tr("impLegacyBannerTitle"))}</div>
          <div class="imp-legacy-desc">${esc(st.backup_warning || tr("impLegacyBannerDesc"))}</div>
        </div>
      </div>
      <div class="imp-danger-actions">
        <button type="button" id="btnImpRecoverBackup" class="btn btn-secondary btn-sm" ${canAct ? "" : "disabled"}>${esc(tr("impBtnRecoverBackup"))}</button>
        <button type="button" id="btnImpImportBackup" class="btn btn-soft-accent btn-sm" ${canAct ? "" : "disabled"}>${esc(tr("impBtnImportBackup"))}</button>
      </div>
    </div>`;
  }
  return `<div class="imp-danger-banner" role="alert">
    <div class="imp-danger-main">
      <span class="imp-danger-icon" aria-hidden="true">
        <svg width="18" height="18" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><path d="M10 2.8 17.8 16.5H2.2L10 2.8Z"/><path d="M10 8v4"/><path d="M10 14.3h.01"/></svg>
      </span>
      <div class="imp-danger-copy">
        <div class="imp-danger-title">${esc(tr("impBackupWarnTitle"))}</div>
        <div class="imp-danger-desc">${esc(st.backup_warning || tr("impBackupWarnDesc"))}</div>
      </div>
    </div>
    <div class="imp-danger-actions">
      <button type="button" id="btnImpRecoverBackup" class="btn btn-secondary btn-sm" ${canAct ? "" : "disabled"}>${esc(tr("impBtnRecoverBackup"))}</button>
      <button type="button" id="btnImpImportBackup" class="btn btn-soft-accent btn-sm" ${canAct ? "" : "disabled"}>${esc(tr("impBtnImportBackup"))}</button>
      <button type="button" id="btnImpRebaseBackup" class="btn btn-danger-outline btn-sm" ${canAct ? "" : "disabled"}>${esc(tr("impBtnRebaseBackup"))}</button>
    </div>
  </div>`;
}

function createPanelContext(host, toast, onQueueChanged) {
  const syncTopbarBusy = () => {
    const cur = impState.status || {};
    const curCounts = cur.counts || {};
    const curRecoverable = cur.recoverable_slots_count ?? curCounts.replaced ?? 0;
    const btnRestore = host.querySelector("#btnImpRestoreAll");
    if (btnRestore) {
      btnRestore.disabled = !Boolean(
        cur.valid && cur.has_backup && curRecoverable > 0 && !cur.game_running && !impState.busy,
      );
    }
    const mode = cur.backup_mode || (cur.has_backup ? "full" : "missing");
    const canBannerAct = Boolean(cur.valid && mode !== "full" && !cur.game_running && !impState.busy);
    const btnRecover = host.querySelector("#btnImpRecoverBackup");
    if (btnRecover) btnRecover.disabled = !canBannerAct;
    const btnImportBak = host.querySelector("#btnImpImportBackup");
    if (btnImportBak) btnImportBak.disabled = !canBannerAct;
    const btnRebase = host.querySelector("#btnImpRebaseBackup");
    if (btnRebase) {
      btnRebase.disabled = !Boolean(cur.valid && !cur.has_backup && !cur.game_running && !impState.busy);
    }
  };

  const ctx = {
    toast,
    onQueueChanged,
    rerender: () => paintImporterPanel(host, toast, onQueueChanged),
    rerenderSlots: () => {
      const gridEl = host.querySelector("#impGrid");
      if (gridEl && gridEl.querySelector(".imp-slot-card")) {
        markSlotSelection(gridEl);
      } else {
        renderSlotGrid(host, ctx);
      }
    },
    syncTopbarBusy,
  };
  return ctx;
}

function bindDynamicBarControls(host, ctx, connectPath) {
  const { toast, onQueueChanged } = ctx;

  const btnRecheck = host.querySelector("#btnImpRecheck");
  if (btnRecheck) {
    btnRecheck.addEventListener("click", () => renderImporterPanel(toast, onQueueChanged, true));
  }

  for (const chip of host.querySelectorAll(".imp-chip-btn")) {
    chip.addEventListener("click", () => {
      if (chip.classList.contains("is-current")) return;
      connectPath(chip.dataset.dir);
    });
  }

  const btnRecover = host.querySelector("#btnImpRecoverBackup");
  if (btnRecover) {
    btnRecover.addEventListener("click", async () => {
      const cur = impState.status || {};
      const mode = cur.backup_mode || (cur.has_backup ? "full" : "missing");
      if (!cur.valid || mode === "full" || cur.game_running || impState.busy) return;
      let needReload = false;
      impState.busy = true;
      ctx.syncTopbarBusy();
      renderTransfer(host, ctx);
      try {
        const res = await api.importerRecoverBackup();
        const recCount = (res.recovered_slots || []).length;
        const ambCount = Object.keys(res.ambiguous_slots || {}).length;
        const missCount = (res.not_found_slots || []).length;
        if (res.upgraded_to_full || res.already_full) {
          toast(tr("toastImpRecoverFull", { n: recCount }));
          needReload = true;
        } else if (recCount > 0) {
          toast(tr("toastImpRecoverPartial", { ok: recCount, remain: ambCount + missCount }));
          needReload = true;
        } else {
          toast(tr("toastImpRecoverNone", { amb: ambCount }));
        }
      } catch (err) {
        toast(err.message);
      } finally {
        impState.busy = false;
        if (needReload) {
          impState.loaded = false;
          await renderImporterPanel(toast, onQueueChanged, true);
        } else {
          paintImporterPanel(host, toast, onQueueChanged);
        }
      }
    });
  }

  const btnImportBak = host.querySelector("#btnImpImportBackup");
  if (btnImportBak) {
    btnImportBak.addEventListener("click", async () => {
      const cur = impState.status || {};
      const mode = cur.backup_mode || (cur.has_backup ? "full" : "missing");
      if (!cur.valid || mode === "full" || cur.game_running || impState.busy) return;
      let needReload = false;
      impState.busy = true;
      ctx.syncTopbarBusy();
      renderTransfer(host, ctx);
      try {
        const res = await api.importerBrowseBackupRdb();
        if (res.cancelled) return;
        toast(tr("toastImpImportBackupOk"));
        needReload = true;
      } catch (err) {
        toast(err.message);
      } finally {
        impState.busy = false;
        if (needReload) {
          impState.loaded = false;
          await renderImporterPanel(toast, onQueueChanged, true);
        } else {
          paintImporterPanel(host, toast, onQueueChanged);
        }
      }
    });
  }

  const btnRebase = host.querySelector("#btnImpRebaseBackup");
  if (btnRebase) {
    btnRebase.addEventListener("click", async () => {
      const cur = impState.status || {};
      if (!cur.valid || cur.has_backup || cur.game_running || impState.busy) return;
      const frozenSlots = Array.isArray(cur.replaced_slots) ? cur.replaced_slots : [];
      const rebaseMsg = frozenSlots.length > 0
        ? tr("impConfirmRebaseMsgWithSlots", { n: frozenSlots.length, slots: formatSlotPreview(frozenSlots, 8) })
        : tr("impConfirmRebaseMsg");
      const ok = await openConfirmDialog(
        tr("impConfirmRebaseTitle"),
        rebaseMsg,
        tr("impConfirmRebaseOk"),
      );
      if (!ok) return;
      let needReload = false;
      impState.busy = true;
      ctx.syncTopbarBusy();
      renderTransfer(host, ctx);
      try {
        await api.importerRebaseBackup();
        toast(tr("toastImpRebased"));
        needReload = true;
      } catch (err) {
        toast(err.message);
      } finally {
        impState.busy = false;
        if (needReload) {
          impState.loaded = false;
          await renderImporterPanel(toast, onQueueChanged, true);
        } else {
          paintImporterPanel(host, toast, onQueueChanged);
        }
      }
    });
  }
}

function makeConnectPath(host, toast, onQueueChanged) {
  return async (rawPath) => {
    const val = String(rawPath || "").trim();
    if (!val) {
      toast(tr("impPathEmpty"));
      return;
    }
    try {
      await api.importerSetGameDir(val);
      impState.loaded = false;
      impState.visibleLimit = PAGE_SIZE;
      impState.selSlots = [];
      impState.slotAnchor = null;
      impState.pairExpanded = false;
      await renderImporterPanel(toast, onQueueChanged, true);
      toast(tr("toastImpConnected"));
    } catch (err) {
      if (impState.status?.valid && impState.status.game_dir) {
        const inp = host.querySelector("#inpGameDir") || document.getElementById("inpGameDir");
        if (inp) inp.value = impState.status.game_dir;
      }
      toast(err.message);
    }
  };
}

function updateStatusChromeInPlace(host, ctx) {
  const st = normalizeStatus(impState.status);
  const statusGroup = host.querySelector("#impStatusGroup");
  if (statusGroup) statusGroup.innerHTML = buildStatusGroupHtml(st);
  const detectedHost = host.querySelector("#impDetectedHost");
  if (detectedHost) detectedHost.innerHTML = buildDetectedBlockHtml(st);
  const runningHost = host.querySelector("#impRunningHost");
  if (runningHost) runningHost.innerHTML = buildRunningBannerHtml(st);
  const backupHost = host.querySelector("#impBackupHost");
  if (backupHost) backupHost.innerHTML = buildBackupBannerHtml(st);
  const inpDir = host.querySelector("#inpGameDir");
  if (inpDir && document.activeElement !== inpDir) {
    inpDir.value = st.game_dir || "";
  }
  ctx.syncTopbarBusy();
  bindDynamicBarControls(host, ctx, makeConnectPath(host, ctx.toast, ctx.onQueueChanged));
}

function paintImporterPanel(host, toast, onQueueChanged) {
  followSidebarSelection();
  const ctx = createPanelContext(host, toast, onQueueChanged);
  const st = normalizeStatus(impState.status);
  const c = st.counts || {};
  const recoverableCnt = st.recoverable_slots_count ?? c.replaced ?? 0;
  const canRestoreAll = Boolean(st.valid && st.has_backup && recoverableCnt > 0 && !st.game_running && !impState.busy);

  const cats = [
    ["new", tr("impGrp_new"), c.new || 0],
    ["hist", tr("impGrp_hist"), c.hist || 0],
    ["ancient", tr("impGrp_ancient"), c.ancient || 0],
    ["generic", tr("impGrp_generic"), c.generic || 0],
    ["replaced", tr("impGrp_replaced"), c.replaced || 0],
    ["all", tr("impGrp_all"), c.total || 0],
  ];
  const catsHtml = cats
    .map(([key, label, cnt]) => `
      <button type="button" class="imp-cat-btn ${impState.group === key ? "active" : ""}" data-group="${key}">
        <span>${esc(label)}</span>
        <span class="imp-cat-count">${cnt}</span>
      </button>`)
    .join("");

  host.innerHTML = `
    <div class="imp-shell">
      <section class="imp-bar">
        <div class="imp-bar-top">
          <div id="impStatusGroup" class="imp-status-group">${buildStatusGroupHtml(st)}</div>
          <div class="imp-bar-actions">
            <button type="button" id="btnImpRefresh" class="btn btn-ghost btn-sm">${esc(tr("impBtnRefreshSlots"))}</button>
            <button type="button" id="btnImpRestoreAll" class="btn btn-danger-outline btn-sm" title="${esc(tr("impBtnRestoreAllTip"))}" ${canRestoreAll ? "" : "disabled"}>
              ${esc(tr("impBtnRestoreAll"))}
            </button>
          </div>
        </div>
        <div class="imp-path-row">
          <input type="text" id="inpGameDir" class="imp-path-input" value="${esc(st.game_dir || "")}" placeholder="${esc(tr("impPathPlaceholder"))}">
          <button type="button" id="btnImpConnect" class="btn btn-soft-accent btn-sm">${esc(tr("impBtnConnect"))}</button>
          <button type="button" id="btnImpBrowse" class="btn btn-secondary btn-sm">${esc(tr("impBtnBrowse"))}</button>
        </div>
        <div id="impDetectedHost" class="imp-slot-host">${buildDetectedBlockHtml(st)}</div>
        <div id="impRunningHost" class="imp-slot-host">${buildRunningBannerHtml(st)}</div>
      </section>
      <div id="impBackupHost" class="imp-slot-host">${buildBackupBannerHtml(st)}</div>

      ${st.valid ? `
        <section id="impSrcPanel" class="imp-src-panel"></section>
        <section id="impTransferBox" class="imp-transfer"></section>
        <div class="imp-filter-bar">
          <div class="imp-cats" role="tablist">${catsHtml}</div>
          <div class="imp-search-wrap">
            <input type="search" id="inpSlotSearch" class="imp-search" value="${esc(impState.query)}" placeholder="${esc(tr("impSearchPlaceholder"))}">
          </div>
        </div>
        <section class="imp-grid-wrap">
          <div id="impGrid" class="imp-grid"></div>
          <div id="impMoreRow" class="imp-more-row"></div>
        </section>
      ` : `
        <section class="imp-grid-wrap">
          <div class="imp-empty">${esc(tr("impGuideSelectDir"))}</div>
        </section>
      `}
    </div>`;

  // Bind connection bar controls
  const inpDir = host.querySelector("#inpGameDir");
  const connectPath = makeConnectPath(host, toast, onQueueChanged);

  host.querySelector("#btnImpConnect").addEventListener("click", () => connectPath(inpDir.value));
  inpDir.addEventListener("keydown", (e) => {
    if (e.key === "Enter") connectPath(inpDir.value);
  });

  host.querySelector("#btnImpBrowse").addEventListener("click", async () => {
    try {
      const res = await api.importerBrowseGameDir();
      if (res.cancelled) return;
      impState.loaded = false;
      impState.visibleLimit = PAGE_SIZE;
      impState.selSlots = [];
      impState.slotAnchor = null;
      impState.pairExpanded = false;
      await renderImporterPanel(toast, onQueueChanged, true);
      toast(tr("toastImpConnected"));
    } catch (err) {
      toast(err.message);
    }
  });

  host.querySelector("#btnImpRefresh").addEventListener("click", () => {
    renderImporterPanel(toast, onQueueChanged, true);
  });

  bindDynamicBarControls(host, ctx, connectPath);

  host.querySelector("#btnImpRestoreAll").addEventListener("click", async () => {
    const cur = impState.status || {};
    const curRecoverable = cur.recoverable_slots_count ?? cur.counts?.replaced ?? 0;
    const curLegacy = (cur.unrestorable_slots || []).length;
    if (!cur.valid || !cur.has_backup || curRecoverable <= 0 || cur.game_running || impState.busy) return;
    const isPartialMode = cur.backup_mode === "partial" && curLegacy > 0;
    const ok = await openConfirmDialog(
      tr("impConfirmAllTitle"),
      isPartialMode
        ? tr("impConfirmAllPartialMsg", { n: curRecoverable, legacy: curLegacy })
        : tr("impConfirmAllMsg", { n: curRecoverable }),
      tr("impConfirmAllOk"),
    );
    if (!ok) return;
    let needReload = false;
    impState.busy = true;
    ctx.syncTopbarBusy();
    renderTransfer(host, ctx);
    try {
      const res = await api.importerRestoreAll(true);
      if (res?.partial) {
        toast(tr("toastImpRestoredAllPartial", {
          n: res.restored_count ?? curRecoverable,
          legacy: (res.remaining_legacy_slots || []).length || curLegacy,
        }));
      } else {
        toast(tr("toastImpRestoredAll"));
      }
      needReload = true;
    } catch (err) {
      toast(tr("toastImpRestoreFail", { msg: err.message }));
    } finally {
      impState.busy = false;
      if (needReload) {
        impState.loaded = false;
        await renderImporterPanel(toast, onQueueChanged, true);
      } else {
        paintImporterPanel(host, toast, onQueueChanged);
      }
    }
  });

  if (st.valid) {
    renderSourcePanel(host, ctx);
    renderSlotGrid(host, ctx);

    for (const btn of host.querySelectorAll(".imp-cat-btn")) {
      btn.addEventListener("click", () => {
        impState.group = btn.dataset.group;
        impState.visibleLimit = PAGE_SIZE;
        for (const b of host.querySelectorAll(".imp-cat-btn")) {
          b.classList.toggle("active", b === btn);
        }
        renderSlotGrid(host, ctx);
        renderTransfer(host, ctx);
      });
    }

    const inpSearch = host.querySelector("#inpSlotSearch");
    inpSearch.addEventListener("input", (e) => {
      impState.query = e.target.value;
      impState.visibleLimit = PAGE_SIZE;
      renderSlotGrid(host, ctx);
      renderTransfer(host, ctx);
    });
  }
}

async function silentRefreshImporter(host, toast, onQueueChanged) {
  if (impState.busy || impState.loading || impState.silentRefreshing) return;
  const seq = ++silentRefreshSeq;
  impState.silentRefreshing = true;
  const prevSt = normalizeStatus(impState.status);
  const prevStatusJson = JSON.stringify(prevSt);
  const prevOutJson = JSON.stringify(impState.outputSets);
  try {
    const [freshStatus] = await Promise.all([
      api.importerStatus(),
      fetchOutputSets(toast, true),
    ]);
    if (seq !== silentRefreshSeq || impState.busy || !impState.loaded) return;

    const nextSt = normalizeStatus(freshStatus);
    const dirChanged = Boolean(prevSt.valid) !== Boolean(nextSt.valid)
      || (prevSt.game_dir || "").toLowerCase() !== (nextSt.game_dir || "").toLowerCase()
      || (prevSt.rdb_path || "") !== (nextSt.rdb_path || "");
    const slotsChanged = dirChanged
      || (prevSt.counts?.replaced ?? 0) !== (nextSt.counts?.replaced ?? 0)
      || (prevSt.counts?.total ?? 0) !== (nextSt.counts?.total ?? 0)
      || (prevSt.backup_mode || "") !== (nextSt.backup_mode || "")
      || JSON.stringify(prevSt.unrestorable_slots || []) !== JSON.stringify(nextSt.unrestorable_slots || [])
      || JSON.stringify(prevSt.slot_history || {}) !== JSON.stringify(nextSt.slot_history || {});

    impState.status = nextSt;
    if (nextSt.valid && slotsChanged) {
      const slotsRes = await api.importerSlots();
      if (seq !== silentRefreshSeq || impState.busy || !impState.loaded) return;
      impState.slots = slotsRes.slots || [];
      if (dirChanged) {
        impState.selSlots = [];
        impState.slotAnchor = null;
        impState.pairExpanded = false;
      } else {
        const ids = new Set(impState.slots.map((s) => s.id));
        impState.selSlots = impState.selSlots.filter((id) => ids.has(id));
        if (!impState.selSlots.length) {
          impState.slotAnchor = null;
        } else if (impState.slotAnchor && !ids.has(impState.slotAnchor)) {
          impState.slotAnchor = impState.selSlots[impState.selSlots.length - 1] || null;
        }
      }
    } else if (!nextSt.valid) {
      impState.slots = [];
      impState.selSlots = [];
      impState.slotAnchor = null;
      impState.pairExpanded = false;
    }

    const stillOnImporter = state.activeTab === "importer" || host.classList.contains("active");
    if (!stillOnImporter || impState.busy) return;

    const statusChanged = prevStatusJson !== JSON.stringify(nextSt);
    const outputsChanged = prevOutJson !== JSON.stringify(impState.outputSets);
    if (slotsChanged) {
      paintImporterPanel(host, toast, onQueueChanged);
    } else if (statusChanged) {
      const ctx = createPanelContext(host, toast, onQueueChanged);
      updateStatusChromeInPlace(host, ctx);
      if (nextSt.valid) renderSourcePanel(host, ctx);
    } else if (outputsChanged && nextSt.valid) {
      const ctx = createPanelContext(host, toast, onQueueChanged);
      renderSourcePanel(host, ctx);
    }
  } catch {
    // 后台静默刷新失败时不打扰当前视图
  } finally {
    impState.silentRefreshing = false;
  }
}

export async function renderImporterPanel(toast, onQueueChanged, forceReload = false) {
  const host = document.getElementById("panelImporter");
  if (!host) return;

  if (forceReload || (!impState.loaded && !impState.loading)) {
    host.innerHTML = `<div class="imp-empty">${esc(tr("impLoading"))}</div>`;
    await fetchImporterData(toast);
    paintImporterPanel(host, toast, onQueueChanged);
    return;
  }
  if (!impState.loaded) return;

  paintImporterPanel(host, toast, onQueueChanged);
  if (impState.loaded && !impState.busy) {
    void silentRefreshImporter(host, toast, onQueueChanged);
  }
}

export function refreshImporterSourceOnly(toast, onQueueChanged) {
  const host = document.getElementById("panelImporter");
  if (!host || !impState.loaded || !impState.status?.valid) return;
  refreshSourcePanel(host, createPanelContext(host, toast, onQueueChanged));
}
