# -*- coding: utf-8 -*-
"""单图与批量离线处理管线（全内存流转、零子进程、单工作线程互斥保障）。"""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config_store import load_settings
from src.core.align import align_portrait
from src.core.alpha_utils import ALPHA_TH, decon_and_clear_rgb, detect_existing_alpha
from src.core.bg_presets import BG_PRESET_BLACK, resolve_effective_bg_mode
from src.core.bmp_io import save_bmp32
from src.core.export_1024 import render_1024
from src.core.export_2048 import render_2048
from src.core.export_512 import render_512
from src.core.model_manager import ModelManager, get_model_manager
from src.core.output_index import file_sha1, record_export
from src.matting.runner import run_matting
from src.paths import has_file_alpha_channel, load_image_rgba, sanitize_stem

SUPPORTED_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}

# 全局推理序列化锁，防止 Web 并发微调与批处理同时进入 ONNX/OpenCV 触发竞争
_INFER_LOCK = threading.Lock()


def collect_images(folder: Path) -> list[Path]:
    """递归收集文件夹（含子目录）下支持的图片素材，跳过隐藏目录/文件，按相对路径大小写不敏感排序。"""
    if not folder.is_dir():
        return []
    found: list[tuple[str, Path]] = []
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = sorted(
            (d for d in dirnames if not d.startswith(".")),
            key=str.lower,
        )
        cur_dir = Path(dirpath)
        for fname in filenames:
            if fname.startswith("."):
                continue
            p = cur_dir / fname
            if p.suffix.lower() in SUPPORTED_EXTS and p.is_file():
                found.append((p.relative_to(folder).as_posix().lower(), p))
    found.sort(key=lambda item: item[0])
    return [p for _, p in found]


def prepare_matte(
    src_path: Path,
    model_id: str | None = None,
    alpha_mode: str = "auto",
    device_mode: str | None = None,
    manager: ModelManager | None = None,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """读取原图并根据 alpha_mode 决定跳过抠图或调用离线 ONNX 模型抠图。"""
    file_has_alpha = has_file_alpha_channel(src_path)
    src_rgba = load_image_rgba(src_path)
    src_rgb = src_rgba[:, :, :3].copy()
    existing_alpha, existing_reason, _ = detect_existing_alpha(src_rgba, file_has_alpha=file_has_alpha)
    has_orig_bg = not existing_alpha

    use_existing = False
    alpha_reason = ""
    if alpha_mode == "skip":
        use_existing = file_has_alpha and bool((src_rgba[:, :, 3] > ALPHA_TH).any())
        alpha_reason = "用户强制跳过抠图" if use_existing else "源文件无可用透明通道，改走 AI 抠图"
    elif alpha_mode == "auto":
        use_existing, alpha_reason = existing_alpha, existing_reason
    else:
        alpha_reason = "强制 AI 重新抠图"

    if use_existing:
        matte_rgba = decon_and_clear_rgb(src_rgba)
        info = {
            "skipped_matting": True,
            "has_orig_bg": has_orig_bg,
            "reason": alpha_reason,
            "model_id": "existing_alpha",
            "elapsed_s": 0.0,
        }
        return src_rgb, matte_rgba, info

    with _INFER_LOCK:
        matte_rgba, mat_info = run_matting(src_rgb, model_id=model_id, manager=manager, device_mode=device_mode)
    mat_info["skipped_matting"] = False
    mat_info["has_orig_bg"] = has_orig_bg
    mat_info["reason"] = alpha_reason
    return src_rgb, matte_rgba, mat_info


def render_all_from_matte(
    src_rgb: np.ndarray,
    matte_rgba: np.ndarray,
    params: dict[str, Any] | None = None,
    face_override: dict[str, float] | None = None,
    override_512: dict[str, Any] | None = None,
    override_1024: dict[str, Any] | None = None,
    override_2048: dict[str, Any] | None = None,
    b1_override: float | None = None,
    b2_override: float | None = None,
    manager: ModelManager | None = None,
    has_orig_bg: bool = True,
) -> dict[str, Any]:
    """从已知抠图蒙版一次性在内存中生成 512 / 1024 / 2048（用于批处理与交互微调秒级重算）。"""
    cfg = {**load_settings(), **(params or {})}
    mgr = manager or get_model_manager()
    t0 = time.time()
    bg_mode = resolve_effective_bg_mode(
        cfg.get("bg_preset"),
        has_orig_bg=bool(has_orig_bg),
        keep_bg_rgb=cfg.get("keep_bg_rgb"),
    )
    need_orig_bg = bg_mode == "orig"

    with _INFER_LOCK:
        aligned = align_portrait(src_rgb, matte_rgba, face_override=face_override, manager=mgr, keep_bg=need_orig_bg)
        out_512 = render_512(
            aligned["m512_rgba"],
            aligned["aligned_matte"],
            feather_radius=float(cfg.get("feather_512", 2.0)),
            override_512=override_512,
            keep_bg=(bg_mode != BG_PRESET_BLACK),
            bg_preset=bg_mode,
        )
        out_1024, info_1024 = render_1024(
            matte_rgba,
            enable_bottom_fade=bool(cfg.get("bottom_fade", True)),
            fade_start=float(cfg.get("fade_start", 694.0)),
            fade_end=float(cfg.get("fade_end", 1024.0)),
            feather_radius=float(cfg.get("feather_1024", 1.0)),
            face_override=face_override,
            override_1024=override_1024,
            manager=mgr,
        )
        out_2048, unit_2048, info_2048 = render_2048(
            matte_rgba,
            feather_radius=float(cfg.get("feather_2048", 4.0)),
            b1_override=b1_override,
            b2_override=b2_override,
            pose_model_id=cfg.get("pose_model"),
            manager=mgr,
            src_rgb=(src_rgb if need_orig_bg else None),
            keep_bg=(bg_mode != BG_PRESET_BLACK),
            bg_preset=bg_mode,
            override_2048=override_2048,
        )

    return {
        "out_512": out_512,
        "out_1024": out_1024,
        "out_2048": out_2048,
        "unit_2048": unit_2048,
        "align_info": {
            "method": aligned["method"],
            "degraded": aligned["degraded"],
            "anchor": aligned["anchor"],
            "scale": aligned["scale"],
            "bg_mode": bg_mode,
        },
        "info_1024": info_1024,
        "info_2048": info_2048,
        "render_elapsed_s": round(time.time() - t0, 3),
    }


def export_three_bmps(out_dir: Path, stem: str, rendered: dict[str, Any]) -> dict[str, str]:
    """写出标准命名的 512 / 1024 / 2048 三件套 BMP 并返回路径映射。"""
    safe = sanitize_stem(stem)
    out_dir.mkdir(parents=True, exist_ok=True)
    p512 = out_dir / f"{safe}_512.bmp"
    p1024 = out_dir / f"{safe}_1024.bmp"
    p2048 = out_dir / f"{safe}_2048.bmp"
    save_bmp32(p512, rendered["out_512"])
    save_bmp32(p1024, rendered["out_1024"])
    save_bmp32(p2048, rendered["out_2048"])
    return {"512": str(p512), "1024": str(p1024), "2048": str(p2048)}


def process_single_file(
    src_path: Path,
    out_dir: Path,
    params: dict[str, Any] | None = None,
    manager: ModelManager | None = None,
    progress_cb: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """单张图片完整离线端到端处理并写出三件套 BMP。"""
    cfg = {**load_settings(), **(params or {})}
    mgr = manager or get_model_manager()
    t_all = time.time()

    if progress_cb:
        progress_cb("matting", f"正在抠图: {src_path.name}")
    src_rgb, matte_rgba, mat_info = prepare_matte(
        src_path,
        model_id=cfg.get("matting_model"),
        alpha_mode=str(cfg.get("alpha_mode", "auto")),
        device_mode=str(cfg.get("device_mode", "auto")),
        manager=mgr,
    )

    if progress_cb:
        progress_cb("rendering", f"正在重排与切分: {src_path.name}")
    rendered = render_all_from_matte(
        src_rgb,
        matte_rgba,
        params=cfg,
        manager=mgr,
        has_orig_bg=bool(mat_info.get("has_orig_bg", True)),
    )

    if progress_cb:
        progress_cb("exporting", f"正在导出 BMP: {src_path.name}")
    outputs = export_three_bmps(out_dir, src_path.stem, rendered)
    record_export(out_dir, file_sha1(src_path), sanitize_stem(src_path.stem), outputs, src_path.name)

    return {
        "file": src_path.name,
        "outputs": outputs,
        "matting": mat_info,
        "align": rendered["align_info"],
        "info_2048": rendered["info_2048"],
        "total_elapsed_s": round(time.time() - t_all, 2),
    }
