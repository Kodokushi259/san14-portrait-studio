# -*- coding: utf-8 -*-
"""项目路径解析、中文/空格路径安全读写与目录隔离（严禁写入系统 %TEMP%）。"""
from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = 250_000_000  # ~15800x15800 安全上限，防超大恶意图 OOM
MAX_INPUT_SIDE = 4096  # 超 4K 原图自动等比缩放，防止 8GB 低配机 OOM（成品最大仅 1024/2048）

_HERE = Path(__file__).resolve()
APP_DIR = _HERE.parents[1]
ROOT = APP_DIR.parent if APP_DIR.name == "app" else APP_DIR
SRC_DIR = APP_DIR / "src"
WEB_DIR = APP_DIR / "web"
CONFIG_DIR = APP_DIR / "config"
MODELS_DIR = APP_DIR / "models"
MATTING_MODELS_DIR = MODELS_DIR / "matting"
DETECT_MODELS_DIR = MODELS_DIR / "detect"
ASSETS_DIR = APP_DIR / "assets"
INPUT_DIR = ROOT / "input"
OUTPUT_DIR = ROOT / "output"
USERDATA_DIR = APP_DIR / "userdata"
LOGS_DIR = USERDATA_DIR / "logs"
CACHE_DIR = APP_DIR / "_runtime_cache"
EDGE_PROFILE_DIR = USERDATA_DIR / "edge_profile"
WORKSPACE_DIR = USERDATA_DIR / "workspace"  # 素材队列自动保存（原图副本 / 蒙版 / 预览 / 会话清单）
GPU_PROBE_FILE = USERDATA_DIR / ".gpu_probe"


def ensure_runtime_dirs() -> None:
    """确保输入、输出与用户隔离数据目录存在。"""
    for d in (INPUT_DIR, OUTPUT_DIR, USERDATA_DIR, LOGS_DIR, CACHE_DIR, MATTING_MODELS_DIR, DETECT_MODELS_DIR):
        d.mkdir(parents=True, exist_ok=True)


def sanitize_stem(name: str) -> str:
    """清洗输出文件前缀，剔除 Windows 非法文件名字符。"""
    bad = '<>:"/\\|?*'
    cleaned = "".join("_" if (ch in bad or ord(ch) < 32) else ch for ch in name).strip(" .")
    return cleaned or "portrait"


def _bmp32_alpha(p: Path) -> np.ndarray | None:
    """解析 32 位 BI_RGB / BI_BITFIELDS BMP 的 alpha 通道（Pillow 读成 RGB 时会丢弃）；alpha 全 0 视为无透明返回 None。"""
    try:
        data = p.read_bytes()
        if len(data) < 54 or data[:2] != b"BM":
            return None
        off_bits = struct.unpack_from("<I", data, 10)[0]
        hdr_size = struct.unpack_from("<I", data, 14)[0]
        w, h = struct.unpack_from("<ii", data, 18)
        bpp = struct.unpack_from("<H", data, 28)[0]
        comp = struct.unpack_from("<I", data, 30)[0]
        if bpp != 32 or comp not in (0, 3) or w <= 0 or h == 0:
            return None
        a_mask = 0xFF000000
        if comp == 3:
            if hdr_size >= 56:
                a_mask = struct.unpack_from("<I", data, 14 + 52)[0]
            masks = struct.unpack_from("<III", data, 14 + 40) if len(data) >= 66 else (0, 0, 0)
            if not a_mask or any(m & a_mask for m in masks):
                a_mask = 0xFF000000 if not any(m & 0xFF000000 for m in masks) else 0
            if not a_mask:
                return None
        abs_h = abs(h)
        need = off_bits + w * abs_h * 4
        if len(data) < need:
            return None
        px = np.frombuffer(data, dtype="<u4", count=w * abs_h, offset=off_bits).reshape(abs_h, w)
        shift = (a_mask & -a_mask).bit_length() - 1
        maxv = a_mask >> shift
        alpha = ((px & np.uint32(a_mask)) >> np.uint32(shift)).astype(np.float32)
        alpha = np.clip(np.round(alpha * (255.0 / maxv)), 0, 255).astype(np.uint8) if maxv != 255 else alpha.astype(np.uint8)
        if not alpha.any():
            return None
        return np.ascontiguousarray(alpha[::-1] if h > 0 else alpha)
    except Exception:
        return None


def _reduce_for_target(im: Image.Image, max_side: int) -> Image.Image:
    """整数倍 reduce 降采样到不低于 max_side，避免全尺寸 convert("RGBA") 的内存峰值。"""
    if not max_side or max(im.size) <= max_side * 2:
        return im
    factor = int(max(im.size) // max_side)
    if factor < 2:
        return im
    try:
        if im.mode in ("RGB", "L"):
            return im.reduce(factor)
        if im.mode == "RGBA":
            return im.convert("RGBa").reduce(factor).convert("RGBA")
    except Exception:
        pass
    return im


def load_image_rgba(path: str | Path, max_side: int = MAX_INPUT_SIDE) -> np.ndarray:
    """安全读取任意常见格式图片（含 P+tRNS/LA/16bit/CMYK/EXIF 旋转/WebP/动图首帧/32 位 BMP alpha）并返回 RGBA uint8 数组。"""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"素材文件不存在: {p}")
    with Image.open(p) as im:
        if getattr(im, "is_animated", False):
            im.seek(0)
        if im.format == "JPEG" and max_side and max(im.size) > max_side:
            # JPEG 解码时直接按 1/2、1/4、1/8 降采样（结果仍不小于目标尺寸）
            w0, h0 = im.size
            s0 = float(max_side) / float(max(w0, h0))
            im.draft("RGB", (max(1, int(w0 * s0)), max(1, int(h0 * s0))))
        bmp_alpha = _bmp32_alpha(p) if (im.format == "BMP" and im.mode == "RGB") else None
        if bmp_alpha is not None and bmp_alpha.shape == (im.size[1], im.size[0]):
            im = Image.fromarray(np.dstack([np.asarray(im.convert("RGB"), dtype=np.uint8), bmp_alpha]), "RGBA")
        im = ImageOps.exif_transpose(im)
        if im.mode in ("I;16", "I;16B", "I;16L", "I"):
            arr16 = np.array(im, dtype=np.float32)
            mx = float(arr16.max())
            scale = 65535.0 if mx > 255.0 else 255.0
            g = np.clip(arr16 / scale * 255.0, 0, 255).astype(np.uint8)
            im = Image.fromarray(g, "L")
        im = _reduce_for_target(im, max_side)
        rgba_im = im.convert("RGBA")
        if max_side and max(rgba_im.size) > max_side:
            w, h = rgba_im.size
            s = float(max_side) / float(max(w, h))
            nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
            rgba_im = rgba_im.resize((nw, nh), Image.LANCZOS)
        return np.array(rgba_im, dtype=np.uint8)


def has_file_alpha_channel(path: str | Path) -> bool:
    """判断图片文件自身在解码前是否声明了透明通道或 tRNS 透明调色板。"""
    p = Path(path)
    with Image.open(p) as im:
        if getattr(im, "is_animated", False):
            im.seek(0)
        if im.mode in ("RGBA", "LA", "PA", "RGBa", "La") or ("transparency" in im.info):
            return True
        is_bmp_rgb = im.format == "BMP" and im.mode == "RGB"
    return is_bmp_rgb and _bmp32_alpha(p) is not None


def read_bytes_safe(path: str | Path) -> bytes:
    """以二进制方式读取文件，规避底层 C++ 库的非 ASCII 路径缺陷。"""
    return Path(path).read_bytes()


def save_png_rgba(path: str | Path, rgba: np.ndarray) -> Path:
    """安全写出 RGBA PNG（支持中文与空格路径）。"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", bgra)
    if not ok:
        raise RuntimeError(f"PNG 编码失败: {p}")
    buf.tofile(str(p))
    return p


def load_cascade_memory(xml_path: str | Path) -> cv2.CascadeClassifier:
    """通过内存 FileStorage 加载 OpenCV 级联分类器，彻底避免中文路径 empty() 失败。"""
    p = Path(xml_path)
    if not p.is_file():
        raise FileNotFoundError(f"级联文件不存在: {p}")
    xml_text = p.read_text(encoding="utf-8", errors="replace")
    fs = cv2.FileStorage(xml_text, cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
    node = fs.getFirstTopLevelNode()
    clf = cv2.CascadeClassifier()
    if node.empty() or not clf.read(node) or clf.empty():
        raise RuntimeError(f"级联分类器加载失败: {p}")
    return clf
