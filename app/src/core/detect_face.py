# -*- coding: utf-8 -*-
"""人脸检测模块：YOLO 首选 + 动漫级联 + Haar/双目兜底（全程内存读取，不写 %TEMP%）。"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from src.core.alpha_utils import ALPHA_TH
from src.core.model_manager import ModelManager, get_model_manager
from src.paths import DETECT_MODELS_DIR

YOLO_MODEL_PATH = DETECT_MODELS_DIR / "face_yolo_v0m.onnx"
ANIME_XML_PATH = DETECT_MODELS_DIR / "lbpcascade_animeface.xml"
YOLO_MIN_CONF = 0.5


def _letterbox(img: np.ndarray, size: int = 640) -> tuple[np.ndarray, float, int, int]:
    h, w = img.shape[:2]
    r = min(size / h, size / w)
    nh, nw = int(round(h * r)), int(round(w * r))
    res = cv2.resize(img, (nw, nh))
    canvas = np.full((size, size, 3), 114, np.uint8)
    top, left = (size - nh) // 2, (size - nw) // 2
    canvas[top:top + nh, left:left + nw] = res
    return canvas, r, top, left


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thr: float = 0.45) -> list[int]:
    idx = np.argsort(-scores)
    keep: list[int] = []
    while idx.size:
        i = int(idx[0])
        keep.append(i)
        if idx.size == 1:
            break
        rest = idx[1:]
        b = boxes[i]
        xx0 = np.maximum(boxes[rest, 0], b[0])
        yy0 = np.maximum(boxes[rest, 1], b[1])
        xx1 = np.minimum(boxes[rest, 2], b[2])
        yy1 = np.minimum(boxes[rest, 3], b[3])
        inter = np.clip(xx1 - xx0, 0, None) * np.clip(yy1 - yy0, 0, None)
        a_i = (b[2] - b[0]) * (b[3] - b[1])
        a_r = (boxes[rest, 2] - boxes[rest, 0]) * (boxes[rest, 3] - boxes[rest, 1])
        iou = inter / np.maximum(1e-9, a_i + a_r - inter)
        idx = rest[iou <= iou_thr]
    return keep


def detect_face_yolo(
    rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    conf: float = 0.25,
    min_px: int = 6,
    manager: ModelManager | None = None,
) -> dict[str, Any] | None:
    """使用 face_yolo_v0m.onnx 检测人脸，可选用 alpha 实心外框过滤误检。"""
    if not YOLO_MODEL_PATH.is_file():
        return None
    mgr = manager or get_model_manager()
    sess = mgr.get_detect_session("face_yolo", YOLO_MODEL_PATH)
    iname = sess.get_inputs()[0].name
    img, r, top, left = _letterbox(rgb, 640)
    x = (img.astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
    y = sess.run(None, {iname: x})[0]
    if y.shape[1] < y.shape[2]:
        y = y.transpose(0, 2, 1)
    det = y[0]
    scores = det[:, 4:].max(axis=1)
    m = scores > conf
    if not m.any():
        return None
    det = det[m]
    scores = scores[m]
    h0, w0 = rgb.shape[:2]
    cx, cy, bw, bh = det[:, 0], det[:, 1], det[:, 2], det[:, 3]
    x0 = (cx - bw / 2.0 - left) / r
    x1 = (cx + bw / 2.0 - left) / r
    y0 = (cy - bh / 2.0 - top) / r
    y1 = (cy + bh / 2.0 - top) / r
    boxes = np.stack(
        [np.clip(x0, 0, w0 - 1), np.clip(y0, 0, h0 - 1), np.clip(x1, 1, w0), np.clip(y1, 1, h0)],
        axis=1,
    )
    ok = (boxes[:, 2] - boxes[:, 0] >= min_px) & (boxes[:, 3] - boxes[:, 1] >= min_px)
    if not ok.any():
        return None
    boxes = boxes[ok]
    scores = scores[ok]
    keep = _nms(boxes, scores)
    boxes = boxes[keep]
    scores = scores[keep]

    if alpha is not None and alpha.shape[:2] == (h0, w0):
        ys, xs = np.where(alpha > ALPHA_TH)
        if len(ys):
            bl, bt, br, bb = float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())
            sel = [
                i
                for i in range(boxes.shape[0])
                if bl <= float((boxes[i, 0] + boxes[i, 2]) / 2.0) <= br
                and bt <= float((boxes[i, 1] + boxes[i, 3]) / 2.0) <= bb
            ]
            if sel:
                boxes = boxes[sel]
                scores = scores[sel]

    b = boxes[0]
    bx0, by0, bx1, by1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
    return {
        "cx": (bx0 + bx1) / 2.0,
        "cy": (by0 + by1) / 2.0,
        "w": float(bx1 - bx0),
        "h": float(by1 - by0),
        "box": float(max(bx1 - bx0, by1 - by0)),
        "conf": float(scores[0]),
        "method": "yolo",
    }


def _size_ok(w: int, h: int, w0: int, h0: int, lo: float = 0.05, hi: float = 0.90) -> bool:
    short = min(w0, h0)
    if w < lo * short or h < lo * short or w > hi * short or h > hi * short:
        return False
    ar = w / float(max(1, h))
    return 0.55 <= ar <= 1.8


def _run_cascade(gray: np.ndarray, clf: cv2.CascadeClassifier | None, scale: float, minn: int, min_sz: tuple[int, int]) -> list[tuple[int, int, int, int]]:
    if clf is None:
        return []
    try:
        boxes = clf.detectMultiScale(gray, scaleFactor=scale, minNeighbors=minn, minSize=min_sz, flags=cv2.CASCADE_SCALE_IMAGE)
    except Exception:
        return []
    return [tuple(int(v) for v in b) for b in boxes]


def detect_face_anime(rgb: np.ndarray, manager: ModelManager | None = None) -> dict[str, Any] | None:
    """使用内存加载的 lbpcascade_animeface.xml 检测二次元人脸。"""
    mgr = manager or get_model_manager()
    clf = mgr.get_cascade("anime", ANIME_XML_PATH)
    if clf is None:
        return None
    h0, w0 = rgb.shape[:2]
    # 超大图降采样提速，再将检测框按比例映射回原图
    scale_ds = min(1.0, 1280.0 / max(w0, h0))
    work = cv2.resize(rgb, (int(round(w0 * scale_ds)), int(round(h0 * scale_ds)))) if scale_ds < 1.0 else rgb
    wh, ww = work.shape[:2]
    g = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    geq = cv2.equalizeHist(g)
    cands: list[tuple[int, int, int, int]] = []
    for gg in (g, geq):
        for sc in (1.1, 1.05, 1.2):
            for mn in (5, 4, 3):
                for b in _run_cascade(gg, clf, sc, mn, (20, 20)):
                    if _size_ok(b[2], b[3], ww, wh):
                        cands.append(b)
    if not cands:
        return None
    x, y, w, h = max(cands, key=lambda b: b[2] * b[3])
    inv = 1.0 / scale_ds
    return {
        "cx": float((x + w / 2.0) * inv),
        "cy": float((y + h / 2.0) * inv),
        "w": float(w * inv),
        "h": float(h * inv),
        "box": float(max(w, h) * inv),
        "conf": 0.9,
        "method": "anime",
    }


def detect_face_haar(rgb: np.ndarray, manager: ModelManager | None = None) -> dict[str, Any] | None:
    """OpenCV 内置 Haar 人脸级联兜底（自动降采样避免大图超时）。"""
    mgr = manager or get_model_manager()
    from pathlib import Path

    haar_dir = Path(cv2.data.haarcascades)
    h0, w0 = rgb.shape[:2]
    scale_ds = min(1.0, 1024.0 / max(w0, h0))
    work = cv2.resize(rgb, (int(round(w0 * scale_ds)), int(round(h0 * scale_ds)))) if scale_ds < 1.0 else rgb
    wh, ww = work.shape[:2]
    g = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    geq = cv2.equalizeHist(g)

    cands: list[tuple[int, int, int, int, float]] = []
    for name, conf in (("haarcascade_frontalface_default.xml", 1.0), ("haarcascade_frontalface_alt2.xml", 0.9)):
        clf = mgr.get_cascade(name, haar_dir / name)
        for gg in (g, geq):
            for mn in (5, 3):
                for b in _run_cascade(gg, clf, 1.1, mn, (24, 24)):
                    if _size_ok(b[2], b[3], ww, wh):
                        cands.append((b[0], b[1], b[2], b[3], conf))
    if not cands:
        return None
    x, y, w, h, conf = max(cands, key=lambda b: (b[4], b[2] * b[3]))
    inv = 1.0 / scale_ds
    return {
        "cx": float((x + w / 2.0) * inv),
        "cy": float((y + h / 2.0) * inv),
        "w": float(w * inv),
        "h": float(h * inv),
        "box": float(max(w, h) * inv),
        "conf": conf,
        "method": "haar",
    }


def detect_face_anchor(
    rgb: np.ndarray,
    alpha: np.ndarray | None = None,
    manager: ModelManager | None = None,
) -> dict[str, Any] | None:
    """三级人脸锚点检测：YOLO(conf>=0.5) -> Anime 级联 -> Haar 兜底。"""
    y = detect_face_yolo(rgb, alpha=alpha, manager=manager)
    if y is not None and y["box"] > 0 and y["conf"] >= YOLO_MIN_CONF:
        return y
    a = detect_face_anime(rgb, manager=manager)
    if a is not None and a["box"] > 0:
        return a
    h = detect_face_haar(rgb, manager=manager)
    if h is not None and h["box"] > 0:
        return h
    return None
