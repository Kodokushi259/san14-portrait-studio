// 「导入游戏」面板共享状态与工具函数（view_importer.js 与 view_importer_sources.js 共用）

export const PAGE_SIZE = 120;

export const impState = {
  loaded: false,
  loading: false,
  silentRefreshing: false,
  busy: false,
  status: null,
  slots: [],
  group: "new", // new | hist | ancient | generic | replaced | all
  query: "",
  visibleLimit: PAGE_SIZE,
  // 多选：数组顺序即选择顺序，第 i 个素材写入第 i 个槽位
  selSlots: [],
  slotAnchor: null,
  srcKind: "queue", // queue | output
  selSources: [], // "s:<sid>" 队列素材 | "o:<stem>" output 成品
  srcAnchor: null,
  srcTouched: false, // 用户手动挑过素材后，不再跟随左侧队列的选中项
  outputSets: [],
  outputDir: "",
  outputLoaded: false,
  pairExpanded: false,
  progress: null, // { busy, action, done, total, current_face }
};

export function filteredSlots() {
  const q = impState.query.trim().toLowerCase();
  const histMap = impState.status?.slot_history || {};
  return impState.slots.filter((s) => {
    if (impState.group === "replaced") {
      if (!s.replaced) return false;
    } else if (impState.group !== "all") {
      if (s.group !== impState.group) return false;
    }
    if (!q) return true;
    const idFull = `face_${s.id}`.toLowerCase();
    const grid = (s.grid_label || "").toLowerCase();
    const histLabel = String(histMap[s.id]?.label || "").toLowerCase();
    return s.id.toLowerCase().includes(q)
      || idFull.includes(q)
      || grid.includes(q)
      || (histLabel && histLabel.includes(q));
  });
}

export function formatMb(bytes) {
  const mb = Math.max(0, Number(bytes || 0)) / (1024 * 1024);
  if (mb > 0 && mb < 0.1) return mb.toFixed(2);
  return mb.toFixed(1);
}

export function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function slotDisplayLabel(slot) {
  if (!slot) return "—";
  const cleanId = String(slot.id || "").replace(/^face_/i, "");
  return slot.grid_label ? `${cleanId} (${slot.grid_label})` : cleanId;
}

/**
 * 资源管理器式点选：单击只选这一个；Ctrl/⌘ 单击增减；Shift 单击从锚点连选到当前项（按显示顺序追加）。
 * @param {string[]} selected 当前已选（有序）
 * @param {string[]} displayKeys 当前可见列表的键（显示顺序）
 * @returns {{selected: string[], anchor: string|null}}
 */
export function clickSelect(selected, displayKeys, key, anchor, ev) {
  if (ev.shiftKey && anchor && displayKeys.includes(anchor)) {
    const a = displayKeys.indexOf(anchor);
    const b = displayKeys.indexOf(key);
    const [lo, hi] = a <= b ? [a, b] : [b, a];
    const range = a <= b ? displayKeys.slice(lo, hi + 1) : displayKeys.slice(lo, hi + 1).reverse();
    const next = ev.ctrlKey || ev.metaKey ? [...selected] : [];
    for (const k of range) if (!next.includes(k)) next.push(k);
    return { selected: next, anchor };
  }
  if (ev.ctrlKey || ev.metaKey) {
    const next = selected.includes(key) ? selected.filter((k) => k !== key) : [...selected, key];
    return { selected: next, anchor: key };
  }
  return { selected: [key], anchor: key };
}

export function openConfirmDialog(title, message, confirmLabel, opts = {}) {
  const dlg = document.getElementById("dlgConfirm");
  if (!dlg || typeof dlg.showModal !== "function") {
    return Promise.resolve(window.confirm(`${title}\n\n${message}`));
  }
  document.getElementById("dlgConfirmTitle").textContent = title;
  document.getElementById("dlgConfirmMsg").textContent = message;
  const btnOk = document.getElementById("btnConfirmOk");
  btnOk.textContent = confirmLabel;
  btnOk.className = opts?.tone === "primary"
    ? "btn btn-primary btn-sm"
    : "btn btn-danger-outline btn-sm";
  dlg.returnValue = "";
  return new Promise((resolve) => {
    const onClose = () => {
      const ok = dlg.returnValue === "confirm";
      dlg.returnValue = "";
      resolve(ok);
    };
    dlg.addEventListener("close", onClose, { once: true });
    dlg.showModal();
    dlg.querySelector('button[value="cancel"]')?.focus();
  });
}
