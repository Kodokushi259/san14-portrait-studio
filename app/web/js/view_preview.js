import { api, authUrl } from "./api.js";
import { tr } from "./i18n.js";
import { openConfirmDialog } from "./importer_state.js";
import { getSelectedSession, state, upsertSession } from "./state.js";

const BG_PRESET_IDS = ["auto", "ink_cyan", "ember_gold", "twilight_mist", "jade_night", "parchment", "black"];
const MARGIN_512_LEFT_PCT = (484 / 512) * 100; // 94.53125%
const ANCHOR_2048_X = 320;
const ANCHOR_2048_Y = (10 + 899) / 2;
const SPLIT_GAP = 30;
const DRAG_THRESHOLD_PX = 3;
const LINE_HIT_PX = 9;

let _pv = null;

function hasTuneOverrides(sess) {
  return Boolean(
    sess?.face_override
    || sess?.override_512
    || sess?.override_1024
    || sess?.override_2048
    || sess?.b1_override != null
    || sess?.b2_override != null,
  );
}

function has2048Overrides(sess) {
  const ov = sess?.override_2048;
  const hasPanZoom = Boolean(
    ov && (
      Math.abs(Number(ov.dx || 0)) > 0.01
      || Math.abs(Number(ov.dy || 0)) > 0.01
      || Math.abs(Number(ov.scale ?? 1) - 1) > 0.001
    ),
  );
  return hasPanZoom || sess?.b1_override != null || sess?.b2_override != null;
}

function esc(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function drawRoundedRect(ctx, x, y, w, h, r) {
  ctx.beginPath();
  ctx.moveTo(x + r, y);
  ctx.arcTo(x + w, y, x + w, y + h, r);
  ctx.arcTo(x + w, y + h, x, y + h, r);
  ctx.arcTo(x, y + h, x, y, r);
  ctx.arcTo(x, y, x + w, y, r);
  ctx.closePath();
}

function buildUrls(sid, ts = Date.now()) {
  return {
    img512: authUrl(`/api/sessions/${sid}/image/preview_512?t=${ts}`),
    img512Rgb: authUrl(`/api/sessions/${sid}/image/preview_512_rgb?t=${ts}`),
    img1024: authUrl(`/api/sessions/${sid}/image/preview_1024?t=${ts}`),
    img2048: authUrl(`/api/sessions/${sid}/image/preview_2048?t=${ts}`),
    img2048Rgb: authUrl(`/api/sessions/${sid}/image/preview_2048_rgb?t=${ts}`),
    imgUnit: authUrl(`/api/sessions/${sid}/image/unit_2048?t=${ts}`),
    imgSrc: authUrl(`/api/sessions/${sid}/image/source?t=${ts}`),
  };
}

function buildMetaSummary(sess) {
  const mi = sess.matting_info || {};
  const rawDev = String(mi.device_label || mi.provider || "");
  const isGpu = /gpu|dml|directml|cuda/i.test(rawDev);
  const dev = mi.skipped_matting
    ? tr("pvSkippedAlpha")
    : (isGpu ? tr("pvDevGpu") : tr("pvDevCpu"));
  const sec = String(Number((Number(mi.elapsed_s) || 0).toFixed(2)));
  const text = tr("pvMetaCompact", { sec, dev });

  const deviceLabel = mi.device_label || (mi.skipped_matting ? tr("pvSkippedAlpha") : "-");
  const splitLabel = `${sess.info_2048?.pose_model ? `${sess.info_2048.pose_model} · ` : ""}${sess.info_2048?.b2_source || sess.info_2048?.source || "-"}`;
  const techParts = [
    `${tr("pvModel")}: ${mi.model_id || "-"} (${mi.elapsed_s || 0}s)`,
    `${tr("pvDevice")}: ${deviceLabel}`,
    `${tr("pvSplit")}: ${splitLabel}`,
  ];
  if (sess.align_info?.method) techParts.push(`512: ${sess.align_info.method}`);
  if (sess.info_1024?.mode) techParts.push(`1024: ${sess.info_1024.mode}`);
  if (mi.fallback_reason) techParts.push(mi.fallback_reason);
  return { text, title: techParts.join(" | ") };
}

function setInputValueIfIdle(id, value) {
  const el = document.getElementById(id);
  if (!el || document.activeElement === el) return;
  el.value = String(value);
}

// 统一给数值框绑定 Enter 立即提交 + change 去重，防止 blur 时二次触发接口
function bindNumberInput(id, onChange) {
  const el = document.getElementById(id);
  if (!el) return;
  let skipNextNativeChange = false;
  let lastEnterVal = null;
  let lastEnterAt = 0;

  el.addEventListener("keydown", (e) => {
    if (e.key !== "Enter" || e.isComposing) return;
    e.preventDefault();
    el.dispatchEvent(new Event("change", { bubbles: true }));
    lastEnterVal = el.value;
    lastEnterAt = performance.now();
    skipNextNativeChange = true;
    el.blur();
    skipNextNativeChange = false;
  });

  el.addEventListener("change", (e) => {
    if (skipNextNativeChange) return;
    if (e.isTrusted && lastEnterVal === el.value && performance.now() - lastEnterAt < 80) {
      lastEnterVal = null;
      return;
    }
    onChange(e);
  });
}

function preloadImage(pv, slot, url, cardEl, onLoaded) {
  const tok = (pv.imgTokens[slot] = (pv.imgTokens[slot] || 0) + 1);
  const sid = pv.sid;
  if (cardEl) {
    if (!cardEl._updatingSlots) cardEl._updatingSlots = new Set();
    cardEl._updatingSlots.add(slot);
    cardEl.classList.add("is-updating");
  }
  const finish = () => {
    if (!pv.isAlive() || pv.sid !== sid || pv.imgTokens[slot] !== tok) return false;
    if (cardEl && cardEl._updatingSlots) {
      cardEl._updatingSlots.delete(slot);
      cardEl.classList.toggle("is-updating", cardEl._updatingSlots.size > 0);
    }
    return true;
  };
  const loader = new Image();
  loader.onload = () => {
    const commit = () => {
      if (!finish()) return;
      onLoaded(loader, url);
    };
    if (typeof loader.decode === "function") {
      loader.decode().then(commit, commit);
    } else {
      commit();
    }
  };
  loader.onerror = () => {
    finish();
  };
  loader.src = url;
}

function destroyPreviewController() {
  if (!_pv) return;
  _pv.cleanup();
  _pv = null;
}

function createPanZoomController({
  boxId, imgId, canvasSize, cx, cy, initialBase,
  inpDx, inpDy, inpScale, extraState, onCommit,
}) {
  const box = document.getElementById(boxId);
  const img = document.getElementById(imgId);
  const base = { ...initialBase };
  const cur = { ...initialBase };
  let dragInfo = null;
  let wheelTimer = null;

  const applyTransform = () => {
    const ox = ((cx + base.dx) / canvasSize) * 100;
    const oy = ((cy + base.dy) / canvasSize) * 100;
    const tx = ((cur.dx - base.dx) / canvasSize) * 100;
    const ty = ((cur.dy - base.dy) / canvasSize) * 100;
    const k = cur.scale / Math.max(0.01, base.scale);
    if (Math.abs(tx) < 0.001 && Math.abs(ty) < 0.001 && Math.abs(k - 1) < 0.0005) {
      img.style.transformOrigin = "";
      img.style.transform = "";
    } else {
      img.style.transformOrigin = `${ox.toFixed(3)}% ${oy.toFixed(3)}%`;
      img.style.transform = `translate(${tx.toFixed(3)}%, ${ty.toFixed(3)}%) scale(${k.toFixed(4)})`;
    }
  };

  const syncInputs = (force = false) => {
    const pairs = [
      [inpDx, Math.round(cur.dx)],
      [inpDy, Math.round(cur.dy)],
      [inpScale, cur.scale.toFixed(2)],
    ];
    for (const [id, val] of pairs) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (force || document.activeElement !== el) el.value = String(val);
    }
  };

  const syncTransform = (forceInputs = false) => {
    applyTransform();
    syncInputs(forceInputs);
  };

  const commit = () => onCommit({ ...cur, ...(extraState ? extraState() : {}) });

  box.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    box.style.cursor = "grabbing";
    box.setPointerCapture(e.pointerId);
    dragInfo = { sx: e.clientX, sy: e.clientY, startDx: cur.dx, startDy: cur.dy, moved: false };
  });
  box.addEventListener("pointermove", (e) => {
    if (!dragInfo) return;
    const rect = box.getBoundingClientRect();
    const pxRatio = canvasSize / Math.max(1, rect.width);
    const mdx = (e.clientX - dragInfo.sx) * pxRatio;
    const mdy = (e.clientY - dragInfo.sy) * pxRatio;
    if (Math.hypot(e.clientX - dragInfo.sx, e.clientY - dragInfo.sy) >= DRAG_THRESHOLD_PX) {
      dragInfo.moved = true;
    }
    cur.dx = dragInfo.startDx + mdx;
    cur.dy = dragInfo.startDy + mdy;
    syncTransform(true);
  });
  const endPan = (e) => {
    if (!dragInfo) return;
    box.style.cursor = "grab";
    const moved = dragInfo.moved;
    dragInfo = null;
    try { box.releasePointerCapture(e.pointerId); } catch {}
    if (moved) commit();
  };
  box.addEventListener("pointerup", endPan);
  box.addEventListener("pointercancel", () => {
    dragInfo = null;
    box.style.cursor = "grab";
  });
  box.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.06 : 1 / 1.06;
    cur.scale = Math.max(0.4, Math.min(2.5, Number((cur.scale * factor).toFixed(3))));
    syncTransform(true);
    clearTimeout(wheelTimer);
    wheelTimer = setTimeout(() => {
      wheelTimer = null;
      commit();
    }, 220);
  }, { passive: false });

  for (const [id, key] of [[inpDx, "dx"], [inpDy, "dy"], [inpScale, "scale"]]) {
    bindNumberInput(id, (e) => {
      const v = Number(e.target.value);
      if (!Number.isFinite(v) || e.target.value === "") {
        syncInputs(true);
        return;
      }
      cur[key] = key === "scale" ? Math.max(0.4, Math.min(2.5, v)) : v;
      syncTransform(true);
      commit();
    });
  }

  return {
    cur,
    base,
    isInteracting: () => Boolean(dragInfo || wheelTimer),
    syncFromServer: (nextBase) => {
      base.dx = nextBase.dx;
      base.dy = nextBase.dy;
      base.scale = nextBase.scale;
      if (!dragInfo && !wheelTimer) {
        cur.dx = nextBase.dx;
        cur.dy = nextBase.dy;
        cur.scale = nextBase.scale;
        img.style.transformOrigin = "";
        img.style.transform = "";
        syncInputs(false);
      } else {
        applyTransform();
      }
    },
    revertToBase: () => {
      if (dragInfo || wheelTimer) return;
      cur.dx = base.dx;
      cur.dy = base.dy;
      cur.scale = base.scale;
      img.style.transformOrigin = "";
      img.style.transform = "";
      syncInputs(false);
    },
    cleanup: () => {
      clearTimeout(wheelTimer);
      wheelTimer = null;
    },
  };
}

function updateAnchorRing(sess) {
  const ring = document.getElementById("ovAnchorRing");
  if (!ring) return;
  const anchor = sess.face_override || sess.align_info?.anchor || null;
  const [srcW, srcH] = sess.src_size || [1024, 1024];
  if (!anchor || !srcW || !srcH) {
    ring.hidden = true;
    return;
  }
  ring.hidden = false;
  ring.style.left = `${(anchor.cx / srcW * 100).toFixed(2)}%`;
  ring.style.top = `${(anchor.cy / srcH * 100).toFixed(2)}%`;
  ring.style.width = `${(anchor.box / srcW * 100).toFixed(2)}%`;
  ring.style.height = `${(anchor.box / srcH * 100).toFixed(2)}%`;
}

function updatePreviewInPlace(pv, sess, opts = {}) {
  const { reloadImages = true, scopes = ["512", "1024", "2048"] } = opts;
  const scopeSet = new Set(scopes);
  const needsExport = sess.status === "ready";
  const meta = buildMetaSummary(sess);
  const curBgPreset = sess.params?.bg_preset || state.settings?.bg_preset || "auto";

  const ov512 = {
    dx: Number(sess.override_512?.dx || 0),
    dy: Number(sess.override_512?.dy || 0),
    scale: Number(sess.override_512?.scale ?? 1),
  };
  const fadeDefault = Number(sess.info_1024?.fade_start ?? 694);
  const bottomFadeOn = sess.info_1024?.bottom_fade !== false;
  const ov1024 = {
    dx: Number(sess.override_1024?.dx || 0),
    dy: Number(sess.override_1024?.dy || 0),
    scale: Number(sess.override_1024?.scale ?? 1),
    fade_start: Number(sess.override_1024?.fade_start ?? fadeDefault),
  };
  const ov2048 = {
    dx: Number(sess.override_2048?.dx || 0),
    dy: Number(sess.override_2048?.dy || 0),
    scale: Number(sess.override_2048?.scale ?? 1),
  };

  // 顶栏信息与状态
  const fileEl = document.getElementById("pvFileName");
  if (fileEl) {
    fileEl.textContent = sess.name;
    fileEl.title = sess.name;
  }
  const metaEl = document.getElementById("pvMetaPill");
  if (metaEl) {
    metaEl.textContent = meta.text;
    metaEl.title = meta.title;
  }
  const selBg = document.getElementById("selBgPreset");
  if (selBg) {
    selBg.value = curBgPreset;
  }
  const readyNote = document.getElementById("pvReadyNote");
  if (readyNote) readyNote.hidden = !needsExport;

  const btnExport = document.getElementById("btnExportOne");
  if (btnExport) {
    btnExport.className = `btn ${needsExport ? "btn-primary" : "btn-soft-accent"} btn-sm`;
    btnExport.textContent = tr(needsExport ? "pvExportSaveOne" : "pvExportOne");
  }

  // 512 / 1024 标题 tooltip（隐藏生硬英文技术徽章，悬停仍可排障）
  const head512 = document.getElementById("head512Title");
  if (head512) head512.title = sess.align_info?.method ? `512: ${sess.align_info.method}` : "";
  const head1024 = document.getElementById("head1024Title");
  if (head1024) head1024.title = sess.info_1024?.mode ? `1024: ${sess.info_1024.mode}` : "";

  // 人脸定锚圆环与 1024 渐隐参考线
  updateAnchorRing(sess);
  const fadeLine = document.getElementById("line1024Fade");
  const fadeTag = document.getElementById("line1024FadeTag");
  if (fadeLine) {
    fadeLine.hidden = !bottomFadeOn;
    fadeLine.style.top = `${(ov1024.fade_start / 1024 * 100).toFixed(2)}%`;
  }
  if (fadeTag) {
    fadeTag.textContent = tr("pvFadeFrom", { y: Math.round(ov1024.fade_start) });
  }
  setInputValueIfIdle("inp1024Fade", Math.round(ov1024.fade_start));

  // 同步 512 / 2048 分段按钮与 512 右侧留白标注
  pv.sync512ModeUi();
  pv.sync2048ModeUi();

  // 同步 2048 B1/B2 范围与数值
  pv.split.syncBoundsAndLines(sess);

  if (!reloadImages) {
    pv.pan512.revertToBase();
    pv.pan1024.revertToBase();
    pv.split.revertToBase();
    pv.lastSessObj = sess;
    return;
  }

  pv.latestOv = { ov512, ov1024, ov2048 };
  const nextUrls = buildUrls(sess.sid, Date.now());
  if (scopeSet.has("512")) {
    pv.urls.img512 = nextUrls.img512;
    pv.urls.img512Rgb = nextUrls.img512Rgb;
    const targetUrl = state.preview512Rgb ? pv.urls.img512Rgb : pv.urls.img512;
    const card512 = document.getElementById("card512");
    preloadImage(pv, "img512", targetUrl, card512, (_loader, url) => {
      const im = document.getElementById("img512");
      if (im) im.src = url;
      pv.pan512.syncFromServer(ov512);
    });
  } else {
    pv.pan512.syncFromServer(ov512);
  }

  if (scopeSet.has("1024")) {
    pv.urls.img1024 = nextUrls.img1024;
    const card1024 = document.getElementById("card1024");
    preloadImage(pv, "img1024", pv.urls.img1024, card1024, (_loader, url) => {
      const im = document.getElementById("img1024");
      if (im) im.src = url;
      pv.pan1024.syncFromServer(ov1024);
    });
  } else {
    pv.pan1024.syncFromServer(ov1024);
  }

  if (scopeSet.has("2048")) {
    pv.urls.img2048 = nextUrls.img2048;
    pv.urls.img2048Rgb = nextUrls.img2048Rgb;
    pv.urls.imgUnit = nextUrls.imgUnit;
    const card2048 = document.getElementById("card2048");

    preloadImage(pv, "unit2048", pv.urls.imgUnit, card2048, (loader) => {
      pv.split.applyLoadedUnit(loader, ov2048);
    });

    const mode2048 = state.preview2048Sim ? "breathe" : (state.preview2048Rgb ? "rgb" : "alpha");
    if (mode2048 === "breathe") {
      pv.mountBreatheStage();
    } else {
      const targetUrl = mode2048 === "rgb" ? pv.urls.img2048Rgb : pv.urls.img2048;
      preloadImage(pv, "img2048", targetUrl, card2048, (_loader, url) => {
        const im = document.getElementById("img2048");
        if (im) im.src = url;
      });
    }
  } else {
    pv.split.syncBaseOnly(ov2048);
  }

  pv.lastSessObj = sess;
}

function mountReadyPreview(host, sess, toast, onQueueChanged) {
  destroyPreviewController();

  const urls = buildUrls(sess.sid, Date.now());
  const b1 = Number(sess.info_2048?.B1 ?? 320);
  const b2 = Number(sess.info_2048?.B2 ?? 580);
  const top = Number(sess.info_2048?.content?.[0] ?? 10);
  const bottom = Number(sess.info_2048?.content?.[1] ?? 899);

  const ov512 = { dx: 0, dy: 0, scale: 1, ...(sess.override_512 || {}) };
  const fadeDefault = Number(sess.info_1024?.fade_start ?? 694);
  const bottomFadeOn = sess.info_1024?.bottom_fade !== false;
  const ov1024 = { dx: 0, dy: 0, scale: 1, fade_start: fadeDefault, ...(sess.override_1024 || {}) };
  const ov2048 = { dx: 0, dy: 0, scale: 1, ...(sess.override_2048 || {}) };

  const [srcW, srcH] = sess.src_size || [1024, 1024];
  const srcDimAttrs = srcW > 0 && srcH > 0 ? `width="${Math.round(srcW)}" height="${Math.round(srcH)}"` : "";
  const curBgPreset = sess.params?.bg_preset || state.settings?.bg_preset || "auto";
  const bgOptsHtml = BG_PRESET_IDS
    .map((id) => `<option value="${id}" ${curBgPreset === id ? "selected" : ""}>${esc(tr(`bgShort_${id}`))}</option>`)
    .join("");

  const meta = buildMetaSummary(sess);
  const mode2048 = state.preview2048Sim ? "breathe" : (state.preview2048Rgb ? "rgb" : "alpha");
  const needsExport = sess.status === "ready";
  const title512 = sess.align_info?.method ? `512: ${sess.align_info.method}` : "";
  const title1024 = sess.info_1024?.mode ? `1024: ${sess.info_1024.mode}` : "";

  host.innerHTML = `
    <div class="context-bar">
      <div class="ctx-info">
        <span id="pvFileName" class="ctx-filename" title="${esc(sess.name)}">${esc(sess.name)}</span>
        <div class="ctx-pills">
          <span id="pvMetaPill" class="ctx-pill" title="${esc(meta.title)}">${esc(meta.text)}</span>
        </div>
      </div>

      <div class="ctx-bg-control" title="${esc(tr("pvBgTip"))}">
        <label class="ctx-bg-label" for="selBgPreset">
          <svg class="ico" viewBox="0 0 20 20" fill="none" stroke="currentColor" stroke-width="1.6" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="3" y="3.5" width="14" height="13" rx="2"/><path d="M3.5 13.5 7.5 9.5l3 3 2.5-2.5 3.5 3.5"/></svg>
          <span>${esc(tr("pvBgShared"))}</span>
        </label>
        <select id="selBgPreset">${bgOptsHtml}</select>
      </div>

      <div class="ctx-actions" style="flex-wrap:wrap;justify-content:flex-end;">
        <button type="button" id="btnRematteOne" class="btn btn-secondary btn-sm" title="${esc(tr("pvRematte"))}">${esc(tr("pvRematteShort"))}</button>
        <button type="button" id="btnResetTune" class="btn btn-ghost btn-sm" title="${esc(tr("pvResetTune"))}">${esc(tr("pvResetTuneShort"))}</button>
        <span id="pvReadyNote" class="ctx-pill ctx-pill-stale" title="${esc(tr("pvUnexportedHint"))}" ${needsExport ? "" : "hidden"}>${esc(tr("pvReadyNote"))}</span>
        <button type="button" id="btnExportOne" class="btn ${needsExport ? "btn-primary" : "btn-soft-accent"} btn-sm">${esc(tr(needsExport ? "pvExportSaveOne" : "pvExportOne"))}</button>
      </div>
    </div>

    <div class="preview-grid">
      <article id="card512" class="card preview-card">
        <div class="card-head">
          <div id="head512Title" class="card-title-group" title="${esc(title512)}">
            <h3>${esc(tr("pv512Title"))}</h3>
          </div>
          <div class="card-controls">
            <div class="segmented" role="group" title="${esc(tr("pv512RgbTip"))}">
              <button type="button" id="btn512Alpha" class="seg-btn ${!state.preview512Rgb ? "active" : ""}" aria-pressed="${!state.preview512Rgb}">${esc(tr("pvModeAlpha"))}</button>
              <button type="button" id="btn512Rgb" class="seg-btn ${state.preview512Rgb ? "active" : ""}" aria-pressed="${state.preview512Rgb}">${esc(tr("pvModeRgb"))}</button>
            </div>
            <button type="button" id="btnReset512" class="btn btn-ghost btn-xs">${esc(tr("btnZero"))}</button>
          </div>
        </div>
        <div class="checker-box preview-512-pair">
          <div id="box512" class="stage-frame stage-frame-pan" title="${esc(tr("pv512BoxTip"))}">
            <img id="img512" src="${state.preview512Rgb ? urls.img512Rgb : urls.img512}" alt="512" width="512" height="512" draggable="false" style="user-select:none;">
            <!-- 512.psd 行军/头像圆框：中心 (241.5, 172.5)，放头直径 192px + 外光环 236px -->
            <div class="ov-head-ring" style="left:${(241.5 / 512 * 100).toFixed(2)}%;top:${(172.5 / 512 * 100).toFixed(2)}%;width:${(192 / 512 * 100).toFixed(2)}%;height:${(192 / 512 * 100).toFixed(2)}%;">
              <span class="ov-tag ov-tag-amber" style="top:-21px;left:50%;transform:translateX(-50%);">${esc(tr("pvHeadRing"))}</span>
            </div>
            <div class="ov-halo-ring" style="left:${(241.5 / 512 * 100).toFixed(2)}%;top:${(172.5 / 512 * 100).toFixed(2)}%;width:${(236 / 512 * 100).toFixed(2)}%;height:${(236 / 512 * 100).toFixed(2)}%;"></div>
            <div id="cut512Right" class="ov-right-cut" style="inset-inline-start:${MARGIN_512_LEFT_PCT}%;" ${state.preview512Rgb ? "hidden" : ""}></div>
            <div id="guide512Margin" class="pv-margin-guide" style="left:${MARGIN_512_LEFT_PCT}%;" ${state.preview512Rgb ? "" : "hidden"}></div>
            <span id="badge512Margin" class="pv-margin-badge" title="${esc(tr("pv512MarginTip"))}" ${state.preview512Rgb ? "" : "hidden"}>${esc(tr("pv512MarginLabel"))}</span>
          </div>
          <div id="facePickBox" class="stage-frame stage-frame-pick" title="${esc(tr("pvFacePickTip"))}">
            <img id="imgFaceSrc" src="${urls.imgSrc}" alt="${esc(tr("pvFaceSrcAlt"))}" ${srcDimAttrs} draggable="false">
            <span class="ov-tag ov-tag-corner">${esc(tr("pvFacePickBadge"))}</span>
            <div id="ovAnchorRing" class="ov-anchor-ring" hidden></div>
          </div>
        </div>
        <div class="card-foot">
          <div class="card-inputs">
            <label class="ctrl ctrl-num">X <input type="number" id="inp512Dx" value="${Math.round(ov512.dx)}" min="-300" max="300" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">Y <input type="number" id="inp512Dy" value="${Math.round(ov512.dy)}" min="-300" max="300" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">${esc(tr("pvScale"))} <input type="number" id="inp512Scale" value="${Number(ov512.scale).toFixed(2)}" min="0.4" max="2.5" step="0.05" style="inline-size:64px;"></label>
          </div>
          <span class="card-hint">${esc(tr("pv512Hint"))}</span>
        </div>
      </article>

      <article id="card1024" class="card preview-card">
        <div class="card-head">
          <div id="head1024Title" class="card-title-group" title="${esc(title1024)}">
            <h3>${esc(tr("pv1024Title"))}</h3>
          </div>
          <div class="card-controls">
            <button type="button" id="btnReset1024" class="btn btn-ghost btn-xs">${esc(tr("btnZero"))}</button>
          </div>
        </div>
        <div class="checker-box preview-1024-wrap">
          <div id="box1024" class="stage-frame stage-frame-pan preview-1024-inner" title="${esc(tr("pv1024BoxTip"))}">
            <img id="img1024" src="${urls.img1024}" alt="1024" width="768" height="768" draggable="false" style="user-select:none;">
            <div class="ov-vis-box" style="left:${(239 / 1024 * 100).toFixed(2)}%;top:${(80 / 1024 * 100).toFixed(2)}%;width:${((785 - 239) / 1024 * 100).toFixed(2)}%;height:${((850 - 80) / 1024 * 100).toFixed(2)}%;">
              <span class="ov-tag ov-tag-amber" style="top:4px;left:5px;">${esc(tr("pvVisibleArea"))}</span>
            </div>
            <div id="line1024Fade" class="ov-fade-line" style="top:${(ov1024.fade_start / 1024 * 100).toFixed(2)}%;" ${bottomFadeOn ? "" : "hidden"}>
              <span id="line1024FadeTag" class="ov-tag ov-tag-cyan" style="right:6px;top:-20px;">${esc(tr("pvFadeFrom", { y: Math.round(ov1024.fade_start) }))}</span>
            </div>
          </div>
        </div>
        <div class="card-foot">
          <div class="card-inputs">
            <label class="ctrl ctrl-num">X <input type="number" id="inp1024Dx" value="${Math.round(ov1024.dx)}" min="-500" max="500" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">Y <input type="number" id="inp1024Dy" value="${Math.round(ov1024.dy)}" min="-500" max="500" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">${esc(tr("pvScale"))} <input type="number" id="inp1024Scale" value="${Number(ov1024.scale).toFixed(2)}" min="0.4" max="2.5" step="0.05" style="inline-size:64px;"></label>
            <label class="ctrl ctrl-num">${esc(tr("pvFadeY"))} <input type="number" id="inp1024Fade" value="${Math.round(ov1024.fade_start)}" min="0" max="980" step="10" style="inline-size:64px;"></label>
          </div>
          <span class="card-hint">${esc(tr("pv1024Hint"))}</span>
        </div>
      </article>

      <article id="card2048" class="card card-full preview-card">
        <div class="card-head">
          <div class="card-title-group">
            <h3>${esc(tr("pv2048Title"))}</h3>
            <span class="card-sub" title="${esc(tr("pv2048BoxTip"))}">${esc(tr("pv2048HintShort"))}</span>
          </div>
          <div class="card-controls">
            <label class="ctrl ctrl-num"><span class="dot-b1" aria-hidden="true"></span>B1 <input type="number" id="inpB1" value="${Math.round(b1)}" min="${Math.round(top + 16)}" max="${Math.round(bottom - 16 - SPLIT_GAP)}" style="inline-size:56px;"></label>
            <label class="ctrl ctrl-num"><span class="dot-b2" aria-hidden="true"></span>B2 <input type="number" id="inpB2" value="${Math.round(b2)}" min="${Math.round(top + 16 + SPLIT_GAP)}" max="${Math.round(bottom - 16)}" style="inline-size:56px;"></label>
            <div class="segmented" role="group" title="${esc(tr("pv2048RgbTip"))}">
              <button type="button" id="btn2048Alpha" class="seg-btn ${mode2048 === "alpha" ? "active" : ""}" aria-pressed="${mode2048 === "alpha"}">${esc(tr("pv2048Alpha"))}</button>
              <button type="button" id="btn2048Rgb" class="seg-btn ${mode2048 === "rgb" ? "active" : ""}" aria-pressed="${mode2048 === "rgb"}">${esc(tr("pv2048Rgb"))}</button>
              <button type="button" id="btn2048Sim" class="seg-btn ${mode2048 === "breathe" ? "active" : ""}" aria-pressed="${mode2048 === "breathe"}">${esc(tr("pv2048Sim"))}</button>
            </div>
            <button type="button" id="btnReset2048" class="btn btn-ghost btn-xs">${esc(tr("btnZero"))}</button>
          </div>
        </div>
        <div class="split-2048-layout">
          <div class="checker-box" style="padding:0;position:relative;">
            <canvas id="cnvSplit" width="320" height="512" style="width:320px;height:512px;cursor:grab;touch-action:none;" title="${esc(tr("pv2048BoxTip"))}"></canvas>
          </div>
          <div>
            <div id="tileViewBox" class="checker-box" ${mode2048 === "breathe" ? "hidden" : ""} style="padding:10px;">
              <img id="img2048" src="${state.preview2048Rgb ? urls.img2048Rgb : urls.img2048}" alt="2048" width="1280" height="640">
            </div>
            <div id="breatheAnimBox" class="checker-box" ${mode2048 === "breathe" ? "" : "hidden"} style="padding:10px;">
              <div class="breathe-stage" id="breatheStage"></div>
            </div>
          </div>
        </div>
        <div class="card-foot">
          <div class="card-inputs">
            <label class="ctrl ctrl-num">X <input type="number" id="inp2048Dx" value="${Math.round(ov2048.dx)}" min="-400" max="400" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">Y <input type="number" id="inp2048Dy" value="${Math.round(ov2048.dy)}" min="-600" max="600" style="inline-size:60px;"></label>
            <label class="ctrl ctrl-num">${esc(tr("pvScale"))} <input type="number" id="inp2048Scale" value="${Number(ov2048.scale).toFixed(2)}" min="0.4" max="2.5" step="0.05" style="inline-size:64px;"></label>
          </div>
          <span class="card-hint">${esc(tr("pv2048Hint"))}</span>
        </div>
      </article>
    </div>`;

  updateAnchorRing(sess);

  const pv = {
    sid: sess.sid,
    root: host.firstElementChild,
    toast,
    onQueueChanged,
    urls,
    imgTokens: {},
    lastSessObj: sess,
    latestOv: {
      ov512: { dx: Number(ov512.dx || 0), dy: Number(ov512.dy || 0), scale: Number(ov512.scale || 1) },
      ov1024: { dx: Number(ov1024.dx || 0), dy: Number(ov1024.dy || 0), scale: Number(ov1024.scale || 1), fade_start: Number(ov1024.fade_start ?? fadeDefault) },
      ov2048: { dx: Number(ov2048.dx || 0), dy: Number(ov2048.dy || 0), scale: Number(ov2048.scale || 1) },
    },
    isAlive: () => _pv === pv && Boolean(pv.root?.isConnected),
    sync512ModeUi: () => {},
    sync2048ModeUi: () => {},
    mountBreatheStage: () => {},
    pan512: null,
    pan1024: null,
    split: null,
    cleanup: () => {},
  };
  _pv = pv;

  const refreshAfterMutation = (updated, scopes) => {
    upsertSession(updated);
    pv.onQueueChanged();
    const cur = getSelectedSession();
    if (pv.isAlive() && cur && cur.sid === updated.sid && cur.has_matte) {
      updatePreviewInPlace(pv, cur, { reloadImages: scopes.length > 0, scopes });
    } else {
      renderPreviewPanel(pv.toast, pv.onQueueChanged);
    }
  };

  const revertOnError = () => {
    const cur = getSelectedSession();
    if (pv.isAlive() && cur && cur.sid === pv.sid) {
      updatePreviewInPlace(pv, cur, { reloadImages: false });
    } else {
      renderPreviewPanel(pv.toast, pv.onQueueChanged);
    }
  };

  pv.pan512 = createPanZoomController({
    boxId: "box512",
    imgId: "img512",
    canvasSize: 512,
    cx: 241.5,
    cy: 172.5,
    initialBase: { dx: Number(ov512.dx || 0), dy: Number(ov512.dy || 0), scale: Number(ov512.scale || 1) },
    inpDx: "inp512Dx",
    inpDy: "inp512Dy",
    inpScale: "inp512Scale",
    onCommit: async (ov) => {
      const cur = getSelectedSession();
      if (!cur) return;
      try {
        const updated = await api.recompute(cur.sid, { override_512: ov });
        refreshAfterMutation(updated, ["512"]);
      } catch (err) {
        pv.toast(err.message || tr("toast512Fail"));
        revertOnError();
      }
    },
  });

  pv.pan1024 = createPanZoomController({
    boxId: "box1024",
    imgId: "img1024",
    canvasSize: 1024,
    cx: 512.0,
    cy: 465.0,
    initialBase: { dx: Number(ov1024.dx || 0), dy: Number(ov1024.dy || 0), scale: Number(ov1024.scale || 1) },
    inpDx: "inp1024Dx",
    inpDy: "inp1024Dy",
    inpScale: "inp1024Scale",
    extraState: () => ({ fade_start: Number(document.getElementById("inp1024Fade")?.value || 694) }),
    onCommit: async (ov) => {
      const cur = getSelectedSession();
      if (!cur) return;
      try {
        const updated = await api.recompute(cur.sid, { override_1024: ov });
        refreshAfterMutation(updated, ["1024"]);
      } catch (err) {
        pv.toast(err.message || tr("toast1024Fail"));
        revertOnError();
      }
    },
  });

  bindNumberInput("inp1024Fade", async (e) => {
    const cur = getSelectedSession();
    if (!cur) return;
    const raw = Number(e.target.value);
    const fy = Number.isFinite(raw) ? Math.max(0, Math.min(980, raw)) : Number(cur.info_1024?.fade_start ?? 694);
    e.target.value = String(Math.round(fy));
    const line = document.getElementById("line1024Fade");
    const tag = document.getElementById("line1024FadeTag");
    if (line) line.style.top = `${(fy / 1024 * 100).toFixed(2)}%`;
    if (tag) tag.textContent = tr("pvFadeFrom", { y: Math.round(fy) });
    try {
      const updated = await api.recompute(cur.sid, { override_1024: { ...pv.pan1024.cur, fade_start: fy } });
      refreshAfterMutation(updated, ["1024"]);
    } catch (err) {
      pv.toast(err.message || tr("toastFadeFail"));
      revertOnError();
    }
  });

  // 512 分段切换：透明去背 / 方框实底（同步控制右侧 28px 游戏留白边标注）
  pv.sync512ModeUi = () => {
    const isRgb = Boolean(state.preview512Rgb);
    const bAlpha = document.getElementById("btn512Alpha");
    const bRgb = document.getElementById("btn512Rgb");
    if (bAlpha) {
      bAlpha.classList.toggle("active", !isRgb);
      bAlpha.setAttribute("aria-pressed", String(!isRgb));
    }
    if (bRgb) {
      bRgb.classList.toggle("active", isRgb);
      bRgb.setAttribute("aria-pressed", String(isRgb));
    }
    const cut = document.getElementById("cut512Right");
    const guide = document.getElementById("guide512Margin");
    const badge = document.getElementById("badge512Margin");
    if (cut) cut.hidden = isRgb;
    if (guide) guide.hidden = !isRgb;
    if (badge) badge.hidden = !isRgb;
  };

  const set512Mode = (isRgb) => {
    state.preview512Rgb = isRgb;
    pv.sync512ModeUi();
    const card512 = document.getElementById("card512");
    const targetUrl = isRgb ? pv.urls.img512Rgb : pv.urls.img512;
    preloadImage(pv, "img512", targetUrl, card512, (_loader, url) => {
      const im = document.getElementById("img512");
      if (im) im.src = url;
      if (pv.latestOv?.ov512) pv.pan512.syncFromServer(pv.latestOv.ov512);
    });
  };
  document.getElementById("btn512Alpha").addEventListener("click", () => set512Mode(false));
  document.getElementById("btn512Rgb").addEventListener("click", () => set512Mode(true));

  // 2048 呼吸动效构建器（离屏预加载后再原子替换，避免闪烁）
  pv.mountBreatheStage = () => {
    const stage = document.getElementById("breatheStage");
    if (!stage) return;
    const card2048 = document.getElementById("card2048");
    preloadImage(pv, "breathe", pv.urls.img2048, card2048, (tileImg) => {
      if (!stage.isConnected) return;
      const offsets = [
        { sx: 0, cls: "breathe-anim-upper" },
        { sx: 635, cls: "" },
        { sx: 1272, cls: "breathe-anim-head" },
      ];
      const layers = [];
      for (const idx of [1, 0, 2]) {
        const c = document.createElement("canvas");
        c.width = 640;
        c.height = 1024;
        c.className = `breathe-layer ${offsets[idx].cls}`;
        const cctx = c.getContext("2d");
        cctx.drawImage(
          tileImg,
          offsets[idx].sx * (tileImg.naturalWidth / 2048),
          0,
          640 * (tileImg.naturalWidth / 2048),
          tileImg.naturalHeight,
          0,
          0,
          640,
          1024,
        );
        layers.push(c);
      }
      stage.replaceChildren(...layers);
    });
  };

  // 2048 三态分段切换：透明三段 / 实底三块 / 呼吸动效
  pv.sync2048ModeUi = () => {
    const curMode = state.preview2048Sim ? "breathe" : (state.preview2048Rgb ? "rgb" : "alpha");
    const tileBox = document.getElementById("tileViewBox");
    const animBox = document.getElementById("breatheAnimBox");
    if (tileBox) tileBox.hidden = curMode === "breathe";
    if (animBox) animBox.hidden = curMode !== "breathe";
    for (const [id, m] of [["btn2048Alpha", "alpha"], ["btn2048Rgb", "rgb"], ["btn2048Sim", "breathe"]]) {
      const btn = document.getElementById(id);
      if (!btn) continue;
      btn.classList.toggle("active", curMode === m);
      btn.setAttribute("aria-pressed", String(curMode === m));
    }
  };

  const set2048Mode = (nextMode) => {
    state.preview2048Sim = nextMode === "breathe";
    if (nextMode === "alpha") state.preview2048Rgb = false;
    else if (nextMode === "rgb") state.preview2048Rgb = true;

    pv.sync2048ModeUi();
    if (nextMode === "breathe") {
      pv.mountBreatheStage();
    } else {
      const card2048 = document.getElementById("card2048");
      const targetUrl = nextMode === "rgb" ? pv.urls.img2048Rgb : pv.urls.img2048;
      preloadImage(pv, "img2048", targetUrl, card2048, (_loader, url) => {
        const im = document.getElementById("img2048");
        if (im) im.src = url;
      });
    }
  };
  document.getElementById("btn2048Alpha").addEventListener("click", () => set2048Mode("alpha"));
  document.getElementById("btn2048Rgb").addEventListener("click", () => set2048Mode("rgb"));
  document.getElementById("btn2048Sim").addEventListener("click", () => set2048Mode("breathe"));
  if (mode2048 === "breathe") pv.mountBreatheStage();

  // 顶部共享实底背景预设：选非纯黑预设时同步开启 512 & 2048 实底预览（含 512 右侧留白标注）
  document.getElementById("selBgPreset").addEventListener("change", async (e) => {
    const cur = getSelectedSession();
    if (!cur) return;
    const val = e.target.value;
    const prev512Rgb = state.preview512Rgb;
    const prev2048Rgb = state.preview2048Rgb;
    const prev2048Sim = state.preview2048Sim;
    try {
      if (val !== "black") {
        state.preview512Rgb = true;
        state.preview2048Rgb = true;
        state.preview2048Sim = false;
        pv.sync512ModeUi();
        pv.sync2048ModeUi();
      }
      const updated = await api.recompute(cur.sid, { params: { bg_preset: val } });
      refreshAfterMutation(updated, ["512", "2048"]);
    } catch (err) {
      state.preview512Rgb = prev512Rgb;
      state.preview2048Rgb = prev2048Rgb;
      state.preview2048Sim = prev2048Sim;
      pv.toast(err.message || tr("toastBgFail"));
      revertOnError();
    }
  });

  document.getElementById("btnReset512").addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    try {
      const updated = await api.recompute(cur.sid, { override_512: null });
      refreshAfterMutation(updated, ["512"]);
      pv.toast(tr("toast512Zeroed"));
    } catch (err) {
      pv.toast(err.message || tr("toast512ZeroFail"));
    }
  });

  document.getElementById("btnReset1024").addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    try {
      const updated = await api.recompute(cur.sid, { override_1024: null });
      refreshAfterMutation(updated, ["1024"]);
      pv.toast(tr("toast1024Zeroed"));
    } catch (err) {
      pv.toast(err.message || tr("toast1024ZeroFail"));
    }
  });

  // 绑定 512 人脸点击修正（同步影响 512 与 1024 对齐）
  document.getElementById("facePickBox").addEventListener("click", async (e) => {
    const cur = getSelectedSession();
    if (!cur) return;
    const im = document.getElementById("imgFaceSrc");
    const rect = im.getBoundingClientRect();
    if (!rect.width || !rect.height) return;
    const rx = (e.clientX - rect.left) / rect.width;
    const ry = (e.clientY - rect.top) / rect.height;
    const [w0, h0] = cur.src_size || [1024, 1024];
    const box = Math.max(80, Math.round(Math.min(w0, h0) * 0.18));
    try {
      const updated = await api.recompute(cur.sid, {
        face_override: { cx: rx * w0, cy: ry * h0, box },
        override_512: null,
      });
      refreshAfterMutation(updated, ["512", "1024"]);
      pv.toast(tr("toastRealigned"));
    } catch (err) {
      pv.toast(err.message || tr("toastRealignFail"));
    }
  });

  // 绘制 2048 单块画布：拖彩线调 B1/B2，拖空白处平移构图，滚轮缩放
  const cnv = document.getElementById("cnvSplit");
  const ctx = cnv.getContext("2d");
  let unitImg = new Image();
  let curB1 = b1;
  let curB2 = b2;
  let startB1 = b1;
  let startB2 = b2;
  let splitLo = top + 16;
  let splitHi = bottom - 16;
  const base2048 = { dx: Number(ov2048.dx || 0), dy: Number(ov2048.dy || 0), scale: Number(ov2048.scale || 1) };
  const cur2048 = { ...base2048 };
  let dragging = null; // "b1" | "b2" | "pan"
  let dragStartX = 0;
  let dragStartY = 0;
  let panStart = null;
  let dragMoved = false;
  let wheel2048Timer = null;

  const drawSplit = () => {
    ctx.clearRect(0, 0, 320, 512);
    if (unitImg.complete && unitImg.naturalWidth) {
      const k = cur2048.scale / Math.max(0.01, base2048.scale);
      ctx.save();
      ctx.translate((ANCHOR_2048_X + cur2048.dx) / 2, (ANCHOR_2048_Y + cur2048.dy) / 2);
      ctx.scale(k, k);
      ctx.translate(-(ANCHOR_2048_X + base2048.dx) / 2, -(ANCHOR_2048_Y + base2048.dy) / 2);
      ctx.drawImage(unitImg, 0, 0, 320, 512);
      ctx.restore();
    }
    const drawLine = (yVal, lineColor, textColor, label) => {
      const py = (yVal / 1024) * 512;
      ctx.save();
      ctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
      ctx.lineWidth = 4;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(320, py);
      ctx.stroke();

      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(320, py);
      ctx.stroke();

      const text = `${label}: ${Math.round(yVal)}`;
      ctx.font = '600 11px "Microsoft YaHei UI", system-ui, sans-serif';
      const tw = ctx.measureText(text).width;
      const bw = tw + 12;
      const bh = 19;
      const bx = 7;
      const by = Math.max(4, Math.min(512 - bh - 4, py - bh - 4));

      drawRoundedRect(ctx, bx, by, bw, bh, 5);
      ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
      ctx.fill();
      ctx.strokeStyle = lineColor;
      ctx.lineWidth = 1;
      ctx.stroke();

      ctx.fillStyle = textColor;
      ctx.textBaseline = "middle";
      ctx.fillText(text, bx + 6, by + bh / 2 + 0.5);
      ctx.restore();
    };
    drawLine(curB1, "#D97706", "#92400E", tr("pvB1Label"));
    drawLine(curB2, "#A21CAF", "#701A75", tr("pvB2Label"));
  };
  unitImg.onload = () => {
    if (pv.isAlive()) drawSplit();
  };
  unitImg.src = urls.imgUnit;

  const sync2048Inputs = (force = false) => {
    const pairs = [
      ["inp2048Dx", Math.round(cur2048.dx)],
      ["inp2048Dy", Math.round(cur2048.dy)],
      ["inp2048Scale", cur2048.scale.toFixed(2)],
    ];
    for (const [id, val] of pairs) {
      const el = document.getElementById(id);
      if (!el) continue;
      if (force || document.activeElement !== el) el.value = String(val);
    }
  };

  const applySplit = async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    try {
      const updated = await api.recompute(cur.sid, { b1_override: curB1, b2_override: curB2 });
      refreshAfterMutation(updated, ["2048"]);
    } catch (err) {
      pv.toast(err.message || tr("toastSplitFail"));
      revertOnError();
    }
  };
  const apply2048 = async (ov) => {
    const cur = getSelectedSession();
    if (!cur) return;
    try {
      const updated = await api.recompute(cur.sid, { override_2048: ov });
      refreshAfterMutation(updated, ["2048"]);
    } catch (err) {
      pv.toast(err.message || tr("toast2048Fail"));
      revertOnError();
    }
  };
  const commit2048 = () => apply2048({
    dx: Math.round(cur2048.dx),
    dy: Math.round(cur2048.dy),
    scale: Number(cur2048.scale.toFixed(3)),
  });

  const toUnitY = (e) => {
    const rect = cnv.getBoundingClientRect();
    return ((e.clientY - rect.top) / rect.height) * 1024;
  };
  const hitLine = (e) => {
    const rect = cnv.getBoundingClientRect();
    const pxPerUnit = rect.height / 1024;
    const y = toUnitY(e);
    const d1 = Math.abs(y - curB1) * pxPerUnit;
    const d2 = Math.abs(y - curB2) * pxPerUnit;
    if (Math.min(d1, d2) > LINE_HIT_PX) return null;
    return d1 <= d2 ? "b1" : "b2";
  };

  cnv.addEventListener("pointerdown", (e) => {
    if (e.button !== 0) return;
    dragging = hitLine(e) || "pan";
    dragStartX = e.clientX;
    dragStartY = e.clientY;
    panStart = { dx: cur2048.dx, dy: cur2048.dy };
    startB1 = curB1;
    startB2 = curB2;
    dragMoved = false;
    if (dragging === "pan") cnv.style.cursor = "grabbing";
    cnv.setPointerCapture(e.pointerId);
  });
  cnv.addEventListener("pointermove", (e) => {
    if (!dragging) {
      cnv.style.cursor = hitLine(e) ? "ns-resize" : "grab";
      return;
    }
    if (!dragMoved && Math.hypot(e.clientX - dragStartX, e.clientY - dragStartY) < DRAG_THRESHOLD_PX) return;
    dragMoved = true;
    const rect = cnv.getBoundingClientRect();
    if (dragging === "pan") {
      const unitPerPx = 1024 / Math.max(1, rect.height);
      cur2048.dx = panStart.dx + (e.clientX - dragStartX) * unitPerPx;
      cur2048.dy = panStart.dy + (e.clientY - dragStartY) * unitPerPx;
      sync2048Inputs(true);
      drawSplit();
      return;
    }
    const y1024 = Math.max(splitLo, Math.min(splitHi, toUnitY(e)));
    if (dragging === "b1") {
      curB1 = Math.max(splitLo, Math.min(y1024, curB2 - SPLIT_GAP));
      const inp = document.getElementById("inpB1");
      if (inp) inp.value = String(Math.round(curB1));
    } else {
      curB2 = Math.min(splitHi, Math.max(y1024, curB1 + SPLIT_GAP));
      const inp = document.getElementById("inpB2");
      if (inp) inp.value = String(Math.round(curB2));
    }
    drawSplit();
  });
  const endSplitDrag = () => {
    if (!dragging) return;
    const mode = dragging;
    dragging = null;
    cnv.style.cursor = "grab";
    if (mode === "pan") {
      if (dragMoved) commit2048();
    } else if (dragMoved && (Math.round(curB1) !== Math.round(startB1) || Math.round(curB2) !== Math.round(startB2))) {
      applySplit();
    }
    dragMoved = false;
  };
  cnv.addEventListener("pointerup", endSplitDrag);
  cnv.addEventListener("pointercancel", () => {
    dragging = null;
    dragMoved = false;
    cnv.style.cursor = "grab";
  });

  cnv.addEventListener("wheel", (e) => {
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.06 : 1 / 1.06;
    cur2048.scale = Math.max(0.4, Math.min(2.5, Number((cur2048.scale * factor).toFixed(3))));
    sync2048Inputs(true);
    drawSplit();
    clearTimeout(wheel2048Timer);
    wheel2048Timer = setTimeout(() => {
      wheel2048Timer = null;
      commit2048();
    }, 220);
  }, { passive: false });

  for (const [id, key] of [["inp2048Dx", "dx"], ["inp2048Dy", "dy"], ["inp2048Scale", "scale"]]) {
    bindNumberInput(id, (e) => {
      const v = Number(e.target.value);
      if (!Number.isFinite(v) || e.target.value === "") {
        sync2048Inputs(true);
        return;
      }
      cur2048[key] = key === "scale" ? Math.max(0.4, Math.min(2.5, v)) : v;
      sync2048Inputs(true);
      drawSplit();
      commit2048();
    });
  }

  bindNumberInput("inpB1", (e) => {
    const v = Number(e.target.value);
    if (!Number.isFinite(v) || e.target.value === "") {
      e.target.value = String(Math.round(curB1));
      return;
    }
    curB1 = Math.max(splitLo, Math.min(v, curB2 - SPLIT_GAP));
    e.target.value = String(Math.round(curB1));
    drawSplit();
    applySplit();
  });

  bindNumberInput("inpB2", (e) => {
    const v = Number(e.target.value);
    if (!Number.isFinite(v) || e.target.value === "") {
      e.target.value = String(Math.round(curB2));
      return;
    }
    curB2 = Math.min(splitHi, Math.max(v, curB1 + SPLIT_GAP));
    e.target.value = String(Math.round(curB2));
    drawSplit();
    applySplit();
  });

  pv.split = {
    syncBoundsAndLines: (nextSess) => {
      const nTop = Number(nextSess.info_2048?.content?.[0] ?? 10);
      const nBot = Number(nextSess.info_2048?.content?.[1] ?? 899);
      splitLo = nTop + 16;
      splitHi = nBot - 16;
      const inpB1 = document.getElementById("inpB1");
      const inpB2 = document.getElementById("inpB2");
      if (inpB1) {
        inpB1.min = String(Math.round(splitLo));
        inpB1.max = String(Math.round(splitHi - SPLIT_GAP));
      }
      if (inpB2) {
        inpB2.min = String(Math.round(splitLo + SPLIT_GAP));
        inpB2.max = String(Math.round(splitHi));
      }
      if (dragging !== "b1" && dragging !== "b2") {
        curB1 = Number(nextSess.info_2048?.B1 ?? 320);
        curB2 = Number(nextSess.info_2048?.B2 ?? 580);
        startB1 = curB1;
        startB2 = curB2;
        setInputValueIfIdle("inpB1", Math.round(curB1));
        setInputValueIfIdle("inpB2", Math.round(curB2));
        drawSplit();
      }
    },
    applyLoadedUnit: (nextImg, nextOv) => {
      unitImg = nextImg;
      base2048.dx = nextOv.dx;
      base2048.dy = nextOv.dy;
      base2048.scale = nextOv.scale;
      if (dragging !== "pan" && !wheel2048Timer) {
        cur2048.dx = nextOv.dx;
        cur2048.dy = nextOv.dy;
        cur2048.scale = nextOv.scale;
        sync2048Inputs(false);
      }
      drawSplit();
    },
    syncBaseOnly: (nextOv) => {
      base2048.dx = nextOv.dx;
      base2048.dy = nextOv.dy;
      base2048.scale = nextOv.scale;
      if (dragging !== "pan" && !wheel2048Timer) {
        cur2048.dx = nextOv.dx;
        cur2048.dy = nextOv.dy;
        cur2048.scale = nextOv.scale;
        sync2048Inputs(false);
        drawSplit();
      }
    },
    revertToBase: () => {
      if (dragging || wheel2048Timer) return;
      cur2048.dx = base2048.dx;
      cur2048.dy = base2048.dy;
      cur2048.scale = base2048.scale;
      sync2048Inputs(false);
      drawSplit();
    },
    cleanup: () => {
      clearTimeout(wheel2048Timer);
      wheel2048Timer = null;
    },
  };

  pv.cleanup = () => {
    pv.pan512?.cleanup();
    pv.pan1024?.cleanup();
    pv.split?.cleanup();
  };

  // 2048 归零：有手动微调或手拖切分线时二次确认防误触
  document.getElementById("btnReset2048").addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    if (has2048Overrides(cur)) {
      const ok = await openConfirmDialog(
        tr("pvReset2048Title"),
        tr("pvReset2048Msg"),
        tr("pvReset2048Ok"),
      );
      if (!ok) return;
    } else if (!cur.override_2048 && cur.b1_override == null && cur.b2_override == null) {
      pv.toast(tr("toast2048Zeroed"));
      return;
    }
    try {
      const updated = await api.recompute(cur.sid, {
        override_2048: null,
        b1_override: null,
        b2_override: null,
      });
      refreshAfterMutation(updated, ["2048"]);
      pv.toast(tr("toast2048Zeroed"));
    } catch (err) {
      pv.toast(err.message || tr("toast2048Fail"), { type: "error" });
    }
  });

  document.getElementById("btnRematteOne").addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    if (cur.matting_info?.edited_manually) {
      const ok = await openConfirmDialog(
        tr("pvRematteConfirmTitle"),
        tr("pvRematteConfirmMsg", { name: cur.name }),
        tr("pvRematteConfirmOk"),
      );
      if (!ok) return;
    }
    const toolbarAlpha = document.getElementById("selAlphaMode")?.value || "auto";
    const params = {
      matting_model: document.getElementById("selModel").value,
      alpha_mode: toolbarAlpha === "skip" ? "skip" : "force",
      bottom_fade: document.getElementById("chkBottomFade").checked,
    };
    pv.toast(tr("toastRematting"));
    try {
      const updated = await api.rematte(cur.sid, params);
      refreshAfterMutation(updated, ["512", "1024", "2048"]);
      pv.toast(tr("toastProcessOneDone"), { duration: 5500 });
    } catch (err) {
      pv.toast(tr("toastRematteFail", { msg: err.message }), { type: "error" });
    }
  });

  document.getElementById("btnResetTune").addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur) return;
    if (hasTuneOverrides(cur)) {
      const ok = await openConfirmDialog(
        tr("pvResetTuneConfirmTitle"),
        tr("pvResetTuneConfirmMsg", { name: cur.name }),
        tr("pvResetTuneConfirmOk"),
      );
      if (!ok) return;
    }
    try {
      const updated = await api.recompute(cur.sid, {
        face_override: null,
        override_512: null,
        override_1024: null,
        override_2048: null,
        b1_override: null,
        b2_override: null,
      });
      refreshAfterMutation(updated, ["512", "1024", "2048"]);
      pv.toast(tr("toastResetTuneOk"));
    } catch (err) {
      pv.toast(err.message || tr("toastResetTuneFail"), { type: "error" });
    }
  });

  const btnExportOne = document.getElementById("btnExportOne");
  btnExportOne.addEventListener("click", async () => {
    const cur = getSelectedSession();
    if (!cur || btnExportOne.disabled) return;
    btnExportOne.disabled = true;
    try {
      const updated = await api.exportOne(cur.sid);
      refreshAfterMutation(updated, []);
      pv.toast(tr("toastExported", { stem: updated?.stem || cur.stem }));
      if (state.settings.auto_open_output !== false) {
        api.openOutput().catch(() => {});
      }
    } catch (err) {
      pv.toast(tr("toastExportFail", { msg: err.message }), { type: "error" });
    } finally {
      if (btnExportOne.isConnected) btnExportOne.disabled = false;
    }
  });
}

export function renderPreviewPanel(toast, onQueueChanged) {
  const host = document.getElementById("panelPreview");
  const sess = getSelectedSession();

  if (!sess) {
    const hasModel = state.models.some((m) => m.installed);
    const sameEmpty = host.dataset.renderedKind === "empty"
      && host.dataset.renderedSid === ""
      && host.dataset.renderedLang === state.lang
      && host.dataset.renderedHasModel === String(hasModel);
    if (sameEmpty) return;

    destroyPreviewController();
    host.dataset.renderedSid = "";
    host.dataset.renderedKind = "empty";
    host.dataset.renderedLang = state.lang;
    host.dataset.renderedHasModel = String(hasModel);
    host.innerHTML = `
      <div class="empty-state">
        <div class="empty-inner">
          <p class="empty-title">${esc(tr(hasModel ? "pvReadyTitle" : "pvNoModelTitle"))}</p>
          <div class="onboard-steps">
            <div class="onboard-step"><strong>${esc(tr("pvStep1Title"))}</strong>${esc(tr("pvStep1"))}</div>
            <div class="onboard-step"><strong>${esc(tr("pvStep2Title"))}</strong>${esc(tr("pvStep2"))}</div>
            <div class="onboard-step"><strong>${esc(tr("pvStep3Title"))}</strong>${esc(tr("pvStep3"))}</div>
          </div>
        </div>
      </div>`;
    return;
  }

  if (sess.status === "pending" || !sess.has_matte) {
    const kind = sess.status === "error" ? "error" : "pending";
    const errMsg = sess.status === "error" && sess.error ? String(sess.error) : "";
    const sameWait = host.dataset.renderedKind === kind
      && host.dataset.renderedSid === sess.sid
      && host.dataset.renderedLang === state.lang
      && host.dataset.renderedError === errMsg;
    if (sameWait) return;

    destroyPreviewController();
    host.dataset.renderedSid = sess.sid;
    host.dataset.renderedKind = kind;
    host.dataset.renderedLang = state.lang;
    host.dataset.renderedError = errMsg;
    host.innerHTML = `
      <div class="empty-state">
        <div class="empty-inner">
          <p class="empty-title">${esc(sess.name)}</p>
          <p style="margin:0;color:${kind === "error" ? "var(--err)" : "var(--muted)"};">${esc(errMsg || tr("pvNotGenerated"))}</p>
          <button type="button" id="btnProcessOne" class="btn btn-primary" style="margin-block-start:6px;">${esc(tr("pvProcessOne"))}</button>
        </div>
      </div>`;
    const btnProc = document.getElementById("btnProcessOne");
    btnProc.addEventListener("click", async () => {
      const cur = getSelectedSession();
      if (!cur || btnProc.disabled) return;
      btnProc.disabled = true;
      const params = {
        matting_model: document.getElementById("selModel").value,
        alpha_mode: document.getElementById("selAlphaMode").value,
        bottom_fade: document.getElementById("chkBottomFade").checked,
      };
      toast(tr("toastProcessing"));
      try {
        const updated = await api.rematte(cur.sid, params);
        upsertSession(updated);
        onQueueChanged();
        renderPreviewPanel(toast, onQueueChanged);
        toast(tr("toastProcessOneDone"), { duration: 5500 });
      } catch (err) {
        if (btnProc.isConnected) btnProc.disabled = false;
        toast(tr("toastProcessFail", { msg: err.message }), { type: "error" });
      }
    });
    return;
  }

  // 同 sid + 三视图已挂载 + 同语言：原位无缝刷新，绝不重建 DOM 避免塌陷与闪烁
  if (
    _pv
    && _pv.isAlive()
    && host.dataset.renderedKind === "ready"
    && host.dataset.renderedSid === sess.sid
    && host.dataset.renderedLang === state.lang
  ) {
    _pv.toast = toast;
    _pv.onQueueChanged = onQueueChanged;
    const changed = sess !== _pv.lastSessObj;
    updatePreviewInPlace(_pv, sess, { reloadImages: changed });
    return;
  }

  host.dataset.renderedSid = sess.sid;
  host.dataset.renderedKind = "ready";
  host.dataset.renderedLang = state.lang;
  host.dataset.renderedError = "";
  mountReadyPreview(host, sess, toast, onQueueChanged);
}
