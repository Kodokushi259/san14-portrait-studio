import { api, authUrl } from "./api.js";
import { tr } from "./i18n.js";
import { openConfirmDialog } from "./importer_state.js";
import { getSelectedSession, state, upsertSession } from "./state.js";

// 当前画板实例：{ sid, sig, root, dirty, discardChanges, cleanup }
let _editor = null;
let _pendingLeaveConfirm = null;

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

export function hasUnsavedMaskChanges() {
  return Boolean(
    _editor
    && _editor.root.isConnected
    && _editor.dirty
    && state.sessions.some((x) => x.sid === _editor.sid),
  );
}

export async function confirmLeaveMaskIfDirty() {
  if (!hasUnsavedMaskChanges()) return true;
  if (_pendingLeaveConfirm) return _pendingLeaveConfirm;
  _pendingLeaveConfirm = (async () => {
    const ok = await openConfirmDialog(
      tr("mkUnsavedTitle"),
      tr("mkUnsavedMsg"),
      tr("mkUnsavedDiscard"),
    );
    if (ok && _editor) {
      _editor.discardChanges();
    }
    return ok;
  })();
  try {
    return await _pendingLeaveConfirm;
  } finally {
    _pendingLeaveConfirm = null;
  }
}

// 蒙版版本签名：重抠 / 应用蒙版会改 matting_info，单纯微调构图不会
function maskSig(sess) {
  return `${sess.sid}|${sess.has_matte ? 1 : 0}|${JSON.stringify(sess.matting_info || {})}`;
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || el.isContentEditable;
}

export function renderMaskEditor(toast, onApplied) {
  const host = document.getElementById("panelMask");
  const sess = getSelectedSession();
  const sig = sess && sess.has_matte ? maskSig(sess) : null;
  const alive = _editor && _editor.root.isConnected;

  // 同一会话、蒙版未变：不重建画板（简繁切换的文字由 applyI18n 通过 data-i18n 刷新）
  if (alive && sess && _editor.sid === sess.sid && _editor.sig === sig) {
    _editor.toast = toast;
    _editor.onApplied = onApplied;
    return;
  }

  if (_editor) {
    _editor.cleanup();
    _editor = null;
  }

  if (!sess || !sess.has_matte) {
    host.innerHTML = `<div class="empty-state"><p data-i18n="mkEmpty">${esc(tr("mkEmpty"))}</p></div>`;
    return;
  }

  host.innerHTML = `
    <div class="mask-layout">
      <div class="mask-tools">
        <div class="segmented" role="group">
          <button type="button" id="toolKeep" class="seg-btn active" aria-pressed="true" data-i18n="mkKeep" data-i18n-title="mkKeepTip" title="${esc(tr("mkKeepTip"))}">${esc(tr("mkKeep"))}</button>
          <button type="button" id="toolErase" class="seg-btn" aria-pressed="false" data-i18n="mkErase" data-i18n-title="mkEraseTip" title="${esc(tr("mkEraseTip"))}">${esc(tr("mkErase"))}</button>
        </div>
        <label class="ctrl"><span data-i18n="mkRadius">${esc(tr("mkRadius"))}</span> <input type="range" id="rngBrush" min="2" max="120" value="24"><span id="lblBrush" class="mask-val">24</span></label>
        <label class="ctrl" data-i18n-title="mkHardnessTip" title="${esc(tr("mkHardnessTip"))}"><span data-i18n="mkHardness">${esc(tr("mkHardness"))}</span> <input type="range" id="rngHard" min="20" max="100" value="85"><span id="lblHard" class="mask-val">85%</span></label>
        <label class="ctrl"><span data-i18n="mkBg">${esc(tr("mkBg"))}</span>
          <select id="selBg">
            <option value="checker" data-i18n="mkBgChecker">${esc(tr("mkBgChecker"))}</option>
            <option value="#111111" data-i18n="mkBgBlack">${esc(tr("mkBgBlack"))}</option>
            <option value="#f3f4f6" data-i18n="mkBgWhite">${esc(tr("mkBgWhite"))}</option>
            <option value="#ff00aa" data-i18n="mkBgMagenta">${esc(tr("mkBgMagenta"))}</option>
          </select>
        </label>
        <div class="mask-undo-group">
          <button type="button" id="btnUndo" class="btn btn-secondary btn-sm" data-i18n-title="mkUndoTip" title="${esc(tr("mkUndoTip"))}">
            <svg class="ico" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M4.5 8.5h8a4 4 0 1 1 0 8H9"/><path d="M7.5 5.5 4.3 8.5l3.2 3"/></svg>
            <span data-i18n="mkUndo">${esc(tr("mkUndo"))}</span>
          </button>
          <button type="button" id="btnRedo" class="btn btn-secondary btn-sm" data-i18n-title="mkRedoTip" title="${esc(tr("mkRedoTip"))}">
            <svg class="ico" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M15.5 8.5h-8a4 4 0 1 0 0 8H11"/><path d="m12.5 5.5 3.2 3-3.2 3"/></svg>
            <span data-i18n="mkRedo">${esc(tr("mkRedo"))}</span>
          </button>
        </div>
        <span class="mask-shortcut-hint" data-i18n="mkShortcutHint">${esc(tr("mkShortcutHint"))}</span>
        <div class="mask-apply-group">
          <span id="maskDirtyBadge" class="mask-dirty-badge" data-i18n="mkDirtyBadge" hidden>${esc(tr("mkDirtyBadge"))}</span>
          <button type="button" id="btnApplyMask" class="btn btn-soft-accent btn-sm" data-i18n="mkApply">${esc(tr("mkApply"))}</button>
        </div>
      </div>
      <div class="mask-stage" id="maskStage">
        <canvas id="maskCanvas"></canvas>
      </div>
    </div>`;

  const editor = {
    sid: sess.sid,
    sig,
    root: host.firstElementChild,
    dirty: false,
    toast,
    onApplied,
    discardChanges: () => {},
    cleanup: () => {},
  };
  _editor = editor;
  const stage = document.getElementById("maskStage");
  const cnv = document.getElementById("maskCanvas");
  const ctx = cnv.getContext("2d");

  const srcImg = new Image();
  const maskImg = new Image();
  let imgW = 0, imgH = 0;
  const maskCnv = document.createElement("canvas");
  const maskCtx = maskCnv.getContext("2d", { willReadFrequently: true });
  const compCnv = document.createElement("canvas");
  const compCtx = compCnv.getContext("2d");

  let mode = "keep"; // keep | erase
  let radius = 24;
  let hardness = 0.85;
  let bgMode = "checker";
  let scale = 1.0, panX = 0, panY = 0;
  let spaceDown = false, peekOrig = false;
  const undoStack = [];
  const redoStack = [];
  let cleanSnapshot = null;

  let hoverPt = null;

  const syncDirty = () => {
    const dirty = Boolean(
      cleanSnapshot
      && undoStack.length > 0
      && undoStack[undoStack.length - 1] !== cleanSnapshot,
    );
    editor.dirty = dirty;
    const badge = document.getElementById("maskDirtyBadge");
    const btn = document.getElementById("btnApplyMask");
    if (badge) badge.hidden = !dirty;
    if (btn) {
      btn.classList.toggle("btn-primary", dirty);
      btn.classList.toggle("btn-soft-accent", !dirty);
      btn.classList.toggle("mask-apply-dirty", dirty);
    }
  };

  // undoStack 栈顶永远是“当前画布状态”，栈底是初始蒙版；可撤销步数 = 长度 - 1
  const syncHistoryButtons = () => {
    const u = document.getElementById("btnUndo");
    const r = document.getElementById("btnRedo");
    if (u) u.disabled = undoStack.length <= 1;
    if (r) r.disabled = redoStack.length === 0;
  };
  const pushHistory = () => {
    undoStack.push(maskCtx.getImageData(0, 0, imgW, imgH));
    if (undoStack.length > 26) undoStack.shift();
    redoStack.length = 0;
    syncHistoryButtons();
  };

  const fitView = () => {
    const r = stage.getBoundingClientRect();
    cnv.width = Math.max(1, Math.floor(r.width));
    cnv.height = Math.max(1, Math.floor(r.height));
    scale = Math.min((cnv.width - 32) / imgW, (cnv.height - 32) / imgH);
    panX = (cnv.width - imgW * scale) / 2;
    panY = (cnv.height - imgH * scale) / 2;
    draw();
  };

  const draw = () => {
    if (!imgW) return;
    ctx.clearRect(0, 0, cnv.width, cnv.height);
    if (bgMode === "checker") {
      // 柔和冷灰舞台底色，衬托内部亮白棋盘画框
      ctx.fillStyle = "#ECEFF4";
      ctx.fillRect(0, 0, cnv.width, cnv.height);
    } else {
      ctx.fillStyle = bgMode;
      ctx.fillRect(0, 0, cnv.width, cnv.height);
    }

    ctx.save();
    ctx.translate(panX, panY);
    ctx.scale(scale, scale);

    if (bgMode === "checker") {
      ctx.fillStyle = "#FFFFFF";
      ctx.fillRect(0, 0, imgW, imgH);
      const sz = Math.max(10, Math.round(16 / scale));
      ctx.fillStyle = "#EBEEF3";
      for (let y = 0; y < imgH; y += sz * 2) {
        for (let x = 0; x < imgW; x += sz * 2) {
          ctx.fillRect(x, y, Math.min(sz, imgW - x), Math.min(sz, imgH - y));
          if (x + sz < imgW && y + sz < imgH) {
            ctx.fillRect(x + sz, y + sz, Math.min(sz, imgW - x - sz), Math.min(sz, imgH - y - sz));
          }
        }
      }
    }

    if (peekOrig) {
      ctx.drawImage(srcImg, 0, 0);
    } else {
      compCtx.clearRect(0, 0, imgW, imgH);
      compCtx.globalCompositeOperation = "source-over";
      compCtx.drawImage(srcImg, 0, 0);
      compCtx.globalCompositeOperation = "destination-in";
      compCtx.drawImage(maskCnv, 0, 0);
      compCtx.globalCompositeOperation = "source-over";
      ctx.drawImage(compCnv, 0, 0);
    }

    // 图像画框发丝边，避免白色衣物边缘与舞台混淆
    ctx.strokeStyle = bgMode === "#111111" ? "rgba(255, 255, 255, 0.24)" : "rgba(15, 23, 42, 0.16)";
    ctx.lineWidth = 1 / scale;
    ctx.strokeRect(0, 0, imgW, imgH);
    ctx.restore();

    // 笔刷落点预览圈：双层高对比描边，亮/暗/品红底均清晰可见
    if (hoverPt && !panning && !spaceDown) {
      const cx = panX + hoverPt[0] * scale;
      const cy = panY + hoverPt[1] * scale;
      const rr = Math.max(1, radius * scale);
      ctx.save();
      ctx.lineWidth = 2.5;
      ctx.strokeStyle = "rgba(255, 255, 255, 0.92)";
      ctx.beginPath(); ctx.arc(cx, cy, rr, 0, Math.PI * 2); ctx.stroke();
      ctx.lineWidth = 1.4;
      ctx.strokeStyle = mode === "keep" ? "#0F9D68" : "#DC2626";
      ctx.beginPath(); ctx.arc(cx, cy, rr, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
    }
  };

  // 画布像素尺寸跟随舞台显示尺寸（窗口缩放、工具栏换行、首次在隐藏标签页内渲染都会改变尺寸）
  let fitted = false;
  const syncCanvasSize = () => {
    const r = stage.getBoundingClientRect();
    if (r.width < 2 || r.height < 2 || !imgW) return;
    const w = Math.floor(r.width), h = Math.floor(r.height);
    if (!fitted) {
      fitted = true;
      fitView();
      return;
    }
    if (w === cnv.width && h === cnv.height) return;
    panX += (w - cnv.width) / 2;
    panY += (h - cnv.height) / 2;
    cnv.width = w;
    cnv.height = h;
    draw();
  };
  const ro = new ResizeObserver(syncCanvasSize);
  ro.observe(stage);

  const paintDot = (ix, iy) => {
    const r = radius;
    const grad = maskCtx.createRadialGradient(ix, iy, r * hardness, ix, iy, r);
    const alphaColor = mode === "keep" ? "rgba(255,255,255,1)" : "rgba(0,0,0,1)";
    const zeroColor = mode === "keep" ? "rgba(255,255,255,0)" : "rgba(0,0,0,0)";
    grad.addColorStop(0, alphaColor);
    grad.addColorStop(1, zeroColor);

    maskCtx.save();
    maskCtx.globalCompositeOperation = mode === "keep" ? "source-over" : "destination-out";
    maskCtx.fillStyle = mode === "keep" ? grad : (() => {
      const g = maskCtx.createRadialGradient(ix, iy, r * hardness, ix, iy, r);
      g.addColorStop(0, "rgba(0,0,0,1)");
      g.addColorStop(1, "rgba(0,0,0,0)");
      return g;
    })();
    maskCtx.beginPath();
    maskCtx.arc(ix, iy, r, 0, Math.PI * 2);
    maskCtx.fill();
    maskCtx.restore();
  };

  let loadedCount = 0;
  const onReady = () => {
    loadedCount += 1;
    if (loadedCount < 2) return;
    if (_editor !== editor || !editor.root.isConnected) return;
    imgW = srcImg.naturalWidth;
    imgH = srcImg.naturalHeight;
    maskCnv.width = compCnv.width = imgW;
    maskCnv.height = compCnv.height = imgH;
    // 将灰度 mask 转成以 alpha 为载体的遮罩画布
    maskCtx.drawImage(maskImg, 0, 0, imgW, imgH);
    const id = maskCtx.getImageData(0, 0, imgW, imgH);
    for (let i = 0; i < id.data.length; i += 4) {
      id.data[i + 3] = id.data[i];
      id.data[i] = id.data[i + 1] = id.data[i + 2] = 255;
    }
    maskCtx.putImageData(id, 0, 0);
    pushHistory();
    cleanSnapshot = undoStack[undoStack.length - 1];
    syncDirty();
    syncCanvasSize();
  };
  const ts = Date.now();
  srcImg.onload = onReady;
  maskImg.onload = onReady;
  srcImg.src = authUrl(`/api/sessions/${sess.sid}/image/source?t=${ts}`);
  maskImg.src = authUrl(`/api/sessions/${sess.sid}/image/mask?t=${ts}`);

  let drawing = false;
  let panning = false;
  let lastPt = null;
  let lastPan = null;

  // 客户端坐标 → 画布像素坐标（画布显示尺寸与像素尺寸可能不一致，必须按比例换算）
  const toCanvas = (e) => {
    const r = cnv.getBoundingClientRect();
    const sx = r.width ? cnv.width / r.width : 1;
    const sy = r.height ? cnv.height / r.height : 1;
    return [(e.clientX - r.left) * sx, (e.clientY - r.top) * sy];
  };
  const toImg = (e) => {
    const [cx, cy] = toCanvas(e);
    return [(cx - panX) / scale, (cy - panY) / scale];
  };

  cnv.addEventListener("pointerdown", (e) => {
    if (!imgW) return;
    if (e.button === 2) return;
    cnv.setPointerCapture(e.pointerId);
    if (spaceDown || e.button === 1) {
      panning = true;
      lastPan = toCanvas(e);
      return;
    }
    drawing = true;
    const [ix, iy] = toImg(e);
    lastPt = [ix, iy];
    hoverPt = [ix, iy];
    paintDot(ix, iy);
    draw();
  });
  cnv.addEventListener("pointermove", (e) => {
    if (panning && lastPan) {
      const [cx, cy] = toCanvas(e);
      panX += cx - lastPan[0];
      panY += cy - lastPan[1];
      lastPan = [cx, cy];
      draw();
      return;
    }
    hoverPt = toImg(e);
    if (!drawing || !lastPt) {
      draw();
      return;
    }
    const [ix, iy] = hoverPt;
    const dx = ix - lastPt[0], dy = iy - lastPt[1];
    const dist = Math.hypot(dx, dy);
    const step = Math.max(2, radius * 0.25);
    const n = Math.max(1, Math.ceil(dist / step));
    for (let k = 1; k <= n; k++) {
      paintDot(lastPt[0] + (dx * k) / n, lastPt[1] + (dy * k) / n);
    }
    lastPt = [ix, iy];
    draw();
  });
  const endStroke = () => {
    if (drawing) {
      drawing = false;
      lastPt = null;
      pushHistory();
      syncDirty();
    }
    panning = false;
    lastPan = null;
  };
  cnv.addEventListener("pointerup", endStroke);
  cnv.addEventListener("pointercancel", endStroke);
  cnv.addEventListener("lostpointercapture", endStroke);
  cnv.addEventListener("pointerleave", () => {
    if (!drawing) {
      hoverPt = null;
      draw();
    }
  });
  cnv.addEventListener("contextmenu", (e) => e.preventDefault());

  cnv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const [mx, my] = toCanvas(e);
    const factor = e.deltaY < 0 ? 1.14 : 0.88;
    const next = Math.max(0.25, Math.min(8.0, scale * factor));
    panX = mx - ((mx - panX) / scale) * next;
    panY = my - ((my - panY) / scale) * next;
    scale = next;
    draw();
  }, { passive: false });

  const setBrushMode = (nextMode) => {
    mode = nextMode;
    const keepBtn = document.getElementById("toolKeep");
    const eraseBtn = document.getElementById("toolErase");
    keepBtn.classList.toggle("active", mode === "keep");
    keepBtn.setAttribute("aria-pressed", String(mode === "keep"));
    eraseBtn.classList.toggle("active", mode === "erase");
    eraseBtn.setAttribute("aria-pressed", String(mode === "erase"));
    draw();
  };
  document.getElementById("toolKeep").addEventListener("click", () => setBrushMode("keep"));
  document.getElementById("toolErase").addEventListener("click", () => setBrushMode("erase"));

  document.getElementById("rngBrush").addEventListener("input", (e) => {
    radius = Number(e.target.value);
    document.getElementById("lblBrush").textContent = radius;
    draw();
  });
  document.getElementById("rngHard").addEventListener("input", (e) => {
    const val = Number(e.target.value);
    hardness = val / 100.0;
    const lbl = document.getElementById("lblHard");
    if (lbl) lbl.textContent = `${val}%`;
  });
  document.getElementById("selBg").addEventListener("change", (e) => {
    bgMode = e.target.value;
    draw();
  });

  const doUndo = () => {
    if (drawing || undoStack.length <= 1) return;
    redoStack.push(undoStack.pop());
    maskCtx.putImageData(undoStack[undoStack.length - 1], 0, 0);
    syncDirty();
    syncHistoryButtons();
    draw();
  };
  const doRedo = () => {
    if (drawing || !redoStack.length) return;
    const img = redoStack.pop();
    undoStack.push(img);
    maskCtx.putImageData(img, 0, 0);
    syncDirty();
    syncHistoryButtons();
    draw();
  };
  // 点击后立即移走焦点，避免随后的空格 / 回车再次触发按钮
  document.getElementById("btnUndo").addEventListener("click", (e) => { doUndo(); e.currentTarget.blur(); });
  document.getElementById("btnRedo").addEventListener("click", (e) => { doRedo(); e.currentTarget.blur(); });
  syncHistoryButtons();

  // 统一用 e.code 判定物理按键，避免中文输入法 / CapsLock / Shift 改写 e.key
  const onKeyDown = (e) => {
    if (!document.getElementById("panelMask")?.classList.contains("active")) return;
    if (document.querySelector("dialog[open]")) return;
    if (isTypingTarget(e.target)) return;
    const mod = e.ctrlKey || e.metaKey;
    const noMod = !mod && !e.altKey;
    if (noMod && e.code === "Space") {
      // 阻止空格激活当前焦点按钮（如“应用蒙版”）
      e.preventDefault();
      if (!spaceDown) {
        spaceDown = true;
        cnv.style.cursor = "grab";
        draw();
      }
      return;
    }
    if (noMod && e.code === "KeyV") {
      e.preventDefault();
      if (!peekOrig) {
        peekOrig = true;
        draw();
      }
      return;
    }
    if (noMod && e.code === "BracketLeft") {
      e.preventDefault();
      radius = Math.max(2, radius - 4);
      const rng = document.getElementById("rngBrush");
      const lbl = document.getElementById("lblBrush");
      if (rng) rng.value = radius;
      if (lbl) lbl.textContent = radius;
      draw();
      return;
    }
    if (noMod && e.code === "BracketRight") {
      e.preventDefault();
      radius = Math.min(120, radius + 4);
      const rng = document.getElementById("rngBrush");
      const lbl = document.getElementById("lblBrush");
      if (rng) rng.value = radius;
      if (lbl) lbl.textContent = radius;
      draw();
      return;
    }
    if (mod && !e.altKey) {
      if (e.code === "KeyZ" && !e.shiftKey) { e.preventDefault(); if (!e.repeat) doUndo(); }
      else if (e.code === "KeyY" || (e.code === "KeyZ" && e.shiftKey)) { e.preventDefault(); if (!e.repeat) doRedo(); }
    }
  };
  const onKeyUp = (e) => {
    if (e.code === "Space") {
      if (spaceDown && !isTypingTarget(e.target)) e.preventDefault();
      if (spaceDown) {
        spaceDown = false;
        cnv.style.cursor = "crosshair";
        draw();
      }
    }
    if (e.code === "KeyV" && peekOrig) {
      peekOrig = false;
      draw();
    }
  };
  const onBlur = () => {
    const wasDrawing = drawing;
    const changed = spaceDown || peekOrig || drawing || panning;
    spaceDown = false;
    peekOrig = false;
    drawing = false;
    panning = false;
    lastPt = null;
    lastPan = null;
    cnv.style.cursor = "crosshair";
    if (wasDrawing) {
      pushHistory();
      syncDirty();
    }
    if (changed) draw();
  };
  window.addEventListener("keydown", onKeyDown);
  window.addEventListener("keyup", onKeyUp);
  window.addEventListener("blur", onBlur);
  editor.discardChanges = () => {
    if (cleanSnapshot && imgW && imgH) {
      maskCtx.putImageData(cleanSnapshot, 0, 0);
      undoStack.length = 0;
      undoStack.push(cleanSnapshot);
      redoStack.length = 0;
      syncDirty();
      syncHistoryButtons();
      draw();
    } else {
      editor.dirty = false;
      syncDirty();
    }
  };
  editor.cleanup = () => {
    window.removeEventListener("keydown", onKeyDown);
    window.removeEventListener("keyup", onKeyUp);
    window.removeEventListener("blur", onBlur);
    ro.disconnect();
  };

  let applying = false;
  document.getElementById("btnApplyMask").addEventListener("click", () => {
    if (applying || !imgW) return;
    applying = true;
    const btnApply = document.getElementById("btnApplyMask");
    if (btnApply) btnApply.disabled = true;
    maskCnv.toBlob(async (blob) => {
      if (!blob) {
        applying = false;
        if (btnApply) btnApply.disabled = false;
        editor.toast?.(tr("toastMaskExportFail"), { type: "error" });
        return;
      }
      editor.toast?.(tr("toastMaskApplying"));
      try {
        const updated = await api.updateMask(sess.sid, blob);
        upsertSession(updated);
        // 画布已是最新蒙版：同步签名并清除未应用标记，确保 onApplied 切回三视图时不再弹窗拦截
        if (_editor === editor) {
          cleanSnapshot = undoStack[undoStack.length - 1] || null;
          editor.sig = maskSig(updated);
          syncDirty();
        }
        editor.onApplied?.();
        editor.toast?.(tr("toastMaskApplied"));
      } catch (err) {
        editor.toast?.(tr("toastMaskApplyFail", { msg: err.message }), { type: "error" });
      } finally {
        applying = false;
        if (btnApply && btnApply.isConnected) btnApply.disabled = false;
      }
    }, "image/png");
  });
}
