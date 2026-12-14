# -*- coding: utf-8 -*-
"""通用离线 ONNX 抠图推理器（替代原 Photoshop COM 链路）。"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from src.app.diagnostics import get_logger
from src.config_store import load_settings
from src.core.alpha_utils import decon_and_clear_rgb
from src.core.model_manager import (
    ModelManager,
    clear_gpu_probe,
    get_model_manager,
    gpu_busy_enter,
    gpu_busy_exit,
    mark_gpu_runtime_fallback,
)
from src.matting.registry import resolve_model
from src.paths import GPU_PROBE_FILE


def _format_device_label(provider: str, fallback_reason: str) -> str:
    if provider == "DmlExecutionProvider":
        return "GPU (DirectML)"
    if provider == "CUDAExecutionProvider":
        return "GPU (CUDA)"
    if fallback_reason:
        return "CPU (已自动回退)"
    return "CPU"


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


def run_matting(
    rgb: np.ndarray,
    model_id: str | None = None,
    manager: ModelManager | None = None,
    device_mode: str | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """对输入 RGB uint8 图像执行离线 ONNX 抠图（GPU 优先 + 异常自动回退 CPU）。"""
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"期望 RGB 图像，实际形状: {rgb.shape}")
    rgb3 = rgb[:, :, :3]
    h0, w0 = rgb3.shape[:2]

    spec = resolve_model(model_id)
    mgr = manager or get_model_manager()
    eff_device = (device_mode or str(load_settings().get("device_mode", "auto"))).strip().lower()
    t0 = time.time()
    sess = mgr.get_matting_session(
        spec["id"],
        Path(spec["path"]),
        device_mode=eff_device,
        allow_dml=bool(spec.get("allow_dml", True)),
    )

    inp = sess.get_inputs()[0]
    in_name = inp.name
    in_type = inp.type
    shape = inp.shape

    h_in, w_in = spec.get("input_size", [1024, 1024])
    if len(shape) == 4 and isinstance(shape[2], int) and isinstance(shape[3], int):
        h_in, w_in = int(shape[2]), int(shape[3])

    resized = np.array(Image.fromarray(rgb3, "RGB").resize((w_in, h_in), Image.BILINEAR), dtype=np.float32) / 255.0
    mean = np.array(spec.get("mean", [0.485, 0.456, 0.406]), dtype=np.float32)
    std = np.array(spec.get("std", [0.229, 0.224, 0.225]), dtype=np.float32)
    x_f32 = ((resized - mean) / std).transpose(2, 0, 1)[None]
    x = x_f32.astype(np.float16 if "float16" in in_type else np.float32)

    out_idx = int(spec.get("output_index", -1))
    meta_pre = mgr.get_matting_meta()
    using_gpu = meta_pre["provider"] != "CPUExecutionProvider"
    if using_gpu:
        gpu_busy_enter()
        try:
            GPU_PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
            GPU_PROBE_FILE.write_text(f"run:{spec['id']}", encoding="utf-8")
        except Exception:
            pass
    try:
        try:
            outputs = sess.run(None, {in_name: x})
        finally:
            if using_gpu:
                clear_gpu_probe()
                gpu_busy_exit()
    except Exception as gpu_err:
        meta_now = mgr.get_matting_meta()
        if meta_now["provider"] != "CPUExecutionProvider" and eff_device != "gpu_only":
            get_logger().warning("GPU 推理失败 (%s)，自动切回 CPU 重试: %s", meta_now["provider"], gpu_err)
            mark_gpu_runtime_fallback()
            sess = mgr.get_matting_session(
                spec["id"],
                Path(spec["path"]),
                device_mode="cpu",
                force_cpu=True,
                fallback_reason=f"GPU 运行异常已自动切回 CPU: {gpu_err}",
            )
            inp = sess.get_inputs()[0]
            x_retry = x_f32.astype(np.float16 if "float16" in inp.type else np.float32)
            outputs = sess.run(None, {inp.name: x_retry})
        else:
            raise
    pred = np.squeeze(outputs[out_idx]).astype(np.float32)
    if pred.ndim == 3:
        pred = pred[0]

    sig_mode = spec.get("apply_sigmoid", "auto")
    if sig_mode is True or (sig_mode == "auto" and (float(pred.min()) < -0.05 or float(pred.max()) > 1.05)):
        pred = _sigmoid(pred)
    pred = np.clip(pred, 0.0, 1.0)

    alpha_u8 = np.array(
        Image.fromarray((pred * 255.0).round().astype(np.uint8), "L").resize((w0, h0), Image.BILINEAR),
        dtype=np.uint8,
    )
    alpha_u8[alpha_u8 < 3] = 0
    rgba = np.dstack([rgb3, alpha_u8])
    rgba = decon_and_clear_rgb(rgba, alpha_th=1, unmix_fg=True)

    elapsed = round(time.time() - t0, 2)
    meta = mgr.get_matting_meta()
    prov = meta["provider"]
    fb = meta["fallback_reason"]
    info = {
        "model_id": spec["id"],
        "model_name": spec.get("name_zh_hans", spec["id"]),
        "elapsed_s": elapsed,
        "provider": prov,
        "device_label": _format_device_label(prov, fb),
        "fallback_reason": fb,
        "fg_pct": round(float((alpha_u8 > 127).mean()) * 100.0, 1),
        "edge_pct": round(float(((alpha_u8 > 8) & (alpha_u8 < 247)).mean()) * 100.0, 2),
    }
    return rgba, info
