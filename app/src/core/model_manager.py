# -*- coding: utf-8 -*-
"""模型会话单例管理器：跨张缓存 ONNX / OpenCV 级联会话，切换模型显式释放旧内存。"""
from __future__ import annotations

import gc
import threading
from pathlib import Path
from typing import Any

import cv2
import onnxruntime as ort

from src.app.diagnostics import get_logger
from src.paths import GPU_PROBE_FILE, load_cascade_memory, read_bytes_safe

_GPU_PROVIDER_ORDER = ("CUDAExecutionProvider", "DmlExecutionProvider")

# 进程级 GPU 熔断：本进程内一旦发生 GPU→CPU 回退，后续 auto 模式直接走 CPU，不再逐张重建 GPU 会话
_GPU_STATE_LOCK = threading.Lock()
_GPU_RUNTIME_FALLBACK = False
_GPU_BUSY_COUNT = 0


def mark_gpu_runtime_fallback() -> None:
    global _GPU_RUNTIME_FALLBACK
    with _GPU_STATE_LOCK:
        _GPU_RUNTIME_FALLBACK = True


def gpu_runtime_fallback_active() -> bool:
    with _GPU_STATE_LOCK:
        return _GPU_RUNTIME_FALLBACK


def gpu_busy_enter() -> None:
    global _GPU_BUSY_COUNT
    with _GPU_STATE_LOCK:
        _GPU_BUSY_COUNT += 1


def gpu_busy_exit() -> None:
    global _GPU_BUSY_COUNT
    with _GPU_STATE_LOCK:
        _GPU_BUSY_COUNT = max(0, _GPU_BUSY_COUNT - 1)


def _mark_gpu_probe(stage: str) -> None:
    try:
        GPU_PROBE_FILE.parent.mkdir(parents=True, exist_ok=True)
        GPU_PROBE_FILE.write_text(stage, encoding="utf-8")
    except Exception:
        pass


def clear_gpu_probe() -> None:
    try:
        GPU_PROBE_FILE.unlink(missing_ok=True)
    except Exception:
        pass


def clear_gpu_probe_if_idle() -> bool:
    """正常/强制退出时调用：当前没有 GPU 初始化或推理在跑才清除 .gpu_probe，避免强退被误判为显卡崩溃。"""
    with _GPU_STATE_LOCK:
        busy = _GPU_BUSY_COUNT > 0
    if not busy:
        clear_gpu_probe()
    return not busy


def _make_session_opts(opt_level: ort.GraphOptimizationLevel, severity: int = 3) -> ort.SessionOptions:
    opts = ort.SessionOptions()
    opts.graph_optimization_level = opt_level
    opts.log_severity_level = severity
    # 关键：关闭 arena/mem_pattern 既是防止 1024^2 CPU 预占十几 GB 虚存，也是 DirectML 硬性要求
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    return opts


def _preferred_gpu_providers(allow_dml: bool = True) -> list[str]:
    avail = set(ort.get_available_providers())
    allowed = ("CUDAExecutionProvider", "DmlExecutionProvider") if allow_dml else ("CUDAExecutionProvider",)
    return [p for p in allowed if p in avail]


def _load_cpu_session(raw: bytes) -> ort.InferenceSession:
    """加载纯 CPU 会话；若 ORT_ENABLE_ALL 触发图融合兼容错误则静默降级到 ORT_ENABLE_BASIC。"""
    try:
        return ort.InferenceSession(
            raw,
            sess_options=_make_session_opts(ort.GraphOptimizationLevel.ORT_ENABLE_ALL, severity=4),
            providers=["CPUExecutionProvider"],
        )
    except Exception:
        return ort.InferenceSession(
            raw,
            sess_options=_make_session_opts(ort.GraphOptimizationLevel.ORT_ENABLE_BASIC, severity=3),
            providers=["CPUExecutionProvider"],
        )


class ModelManager:
    """线程安全的模型缓存管理器（所有模型均以字节流加载，兼容中文与空格路径）。"""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._matting_key: tuple[str, str] | None = None
        self._matting_sess: ort.InferenceSession | None = None
        self._matting_provider: str = ""
        self._matting_fallback_reason: str = ""
        self._detect_sessions: dict[str, ort.InferenceSession] = {}
        self._cascades: dict[str, cv2.CascadeClassifier] = {}
        self._gpu_guard_tripped: bool = GPU_PROBE_FILE.is_file()

    def get_matting_session(
        self,
        model_id: str,
        model_path: Path,
        device_mode: str = "auto",
        force_cpu: bool = False,
        fallback_reason: str = "",
        allow_dml: bool = True,
    ) -> ort.InferenceSession:
        """获取或加载指定抠图 ONNX 会话；优先 GPU (CUDA/DirectML)，失败或上次硬崩自动回退 CPU。"""
        with self._lock:
            mode = (device_mode or "auto").strip().lower()
            if mode == "gpu_only":
                # 用户显式要求仅用显卡时允许重新尝试并清除旧熔断标志
                self._gpu_guard_tripped = False
                clear_gpu_probe()

            eff_allow_dml = True if mode == "gpu_only" else bool(allow_dml)
            gpu_provs = _preferred_gpu_providers(allow_dml=eff_allow_dml)
            want_cpu = force_cpu or mode == "cpu"
            reason = fallback_reason

            if not want_cpu and mode == "auto" and self._gpu_guard_tripped:
                want_cpu = True
                reason = reason or "检测到上次显卡加速异常退出，已自动切回稳定 CPU 模式（可在设置切回显卡重试）"
            if not want_cpu and mode == "auto" and gpu_runtime_fallback_active():
                want_cpu = True
                reason = reason or self._matting_fallback_reason or "本次运行中显卡加速出错，已固定使用 CPU（可在「模型与设置」中重置显卡熔断）"

            if not want_cpu and not gpu_provs:
                if mode == "gpu_only":
                    raise RuntimeError("当前运行环境未检测到可用的 GPU 加速执行器（CUDA / DirectML）")
                want_cpu = True
                if not allow_dml and "DmlExecutionProvider" in ort.get_available_providers():
                    reason = reason or "该模型在 DirectML 下显存开销过高，已自动切回轻量 CPU 模式"
                else:
                    reason = reason or "未检测到可用 GPU 加速，已自动切回 CPU"

            target_key = (model_id, "cpu" if want_cpu else f"gpu:{gpu_provs[0]}")
            if self._matting_sess is not None and self._matting_key == target_key:
                if reason:
                    self._matting_fallback_reason = reason
                return self._matting_sess

            if self._matting_sess is not None:
                self._matting_sess = None
                self._matting_key = None
                self._matting_provider = ""
                gc.collect()
            if not model_path.is_file():
                raise FileNotFoundError(f"抠图模型不存在: {model_path}")

            raw = read_bytes_safe(model_path)
            sess: ort.InferenceSession | None = None
            active_prov = "CPUExecutionProvider"

            if not want_cpu:
                provs = gpu_provs if mode == "gpu_only" else [*gpu_provs, "CPUExecutionProvider"]
                gpu_busy_enter()
                _mark_gpu_probe(f"init:{model_id}")
                try:
                    sess = ort.InferenceSession(
                        raw,
                        sess_options=_make_session_opts(ort.GraphOptimizationLevel.ORT_ENABLE_ALL),
                        providers=provs,
                    )
                    clear_gpu_probe()
                    gpu_busy_exit()
                    active_prov = sess.get_providers()[0] if sess.get_providers() else gpu_provs[0]
                    reason = "" if active_prov != "CPUExecutionProvider" else (reason or "GPU 不可用，已自动退回 CPU")
                except Exception as exc:
                    clear_gpu_probe()
                    gpu_busy_exit()
                    if mode == "gpu_only":
                        raise RuntimeError(f"GPU 初始化失败（仅显卡模式）: {exc}") from exc
                    get_logger().warning("GPU 会话初始化失败，自动回退 CPU: %s", exc)
                    mark_gpu_runtime_fallback()
                    sess = None
                    reason = f"GPU 初始化失败已自动退回 CPU: {exc}"

            if sess is None:
                sess = _load_cpu_session(raw)
                active_prov = "CPUExecutionProvider"
                target_key = (model_id, "cpu")

            self._matting_sess = sess
            self._matting_key = target_key
            self._matting_provider = active_prov
            self._matting_fallback_reason = reason
            return sess

    def get_matting_meta(self) -> dict[str, str]:
        """返回当前抠图会话的实际执行设备与自动回退原因。"""
        with self._lock:
            return {
                "provider": self._matting_provider or "CPUExecutionProvider",
                "fallback_reason": self._matting_fallback_reason,
            }

    def get_detect_session(self, key: str, model_path: Path) -> ort.InferenceSession:
        """获取或加载人脸 / 姿态检测 ONNX 会话（轻量模型锁定 CPU，避开 DirectML 动态算子兼容坑）。"""
        with self._lock:
            if key in self._detect_sessions:
                return self._detect_sessions[key]
            if not model_path.is_file():
                raise FileNotFoundError(f"检测模型不存在: {model_path}")
            raw = read_bytes_safe(model_path)
            sess = _load_cpu_session(raw)
            self._detect_sessions[key] = sess
            return sess

    def get_cascade(self, key: str, xml_path: Path) -> cv2.CascadeClassifier | None:
        """从内存加载 OpenCV CascadeClassifier（不写临时文件）。"""
        with self._lock:
            if key in self._cascades:
                return self._cascades[key]
            if not xml_path.is_file():
                return None
            try:
                clf = load_cascade_memory(xml_path)
                self._cascades[key] = clf
                return clf
            except Exception:
                return None

    def reset_gpu_guard(self) -> None:
        """清除跨进程硬崩熔断（.gpu_probe）的内存态标志。"""
        with self._lock:
            self._gpu_guard_tripped = False

    def gpu_guard_tripped(self) -> bool:
        with self._lock:
            return self._gpu_guard_tripped

    def release_matting(self) -> None:
        """显式释放当前抠图大模型内存。"""
        with self._lock:
            if self._matting_sess is not None:
                self._matting_sess = None
                self._matting_key = None
                self._matting_provider = ""
                self._matting_fallback_reason = ""
                gc.collect()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "loaded_matting": self._matting_key[0] if self._matting_key else None,
                "matting_provider": self._matting_provider,
                "fallback_reason": self._matting_fallback_reason,
                "gpu_crash_guard_tripped": self._gpu_guard_tripped,
                "available_providers": ort.get_available_providers(),
                "loaded_detect": sorted(self._detect_sessions.keys()),
                "loaded_cascades": sorted(self._cascades.keys()),
            }


_DEFAULT_MANAGER = ModelManager()


def get_model_manager() -> ModelManager:
    """返回全局默认 ModelManager 单例。"""
    return _DEFAULT_MANAGER


def gpu_guard_tripped() -> bool:
    """任一熔断生效即为 True：上次硬崩遗留 .gpu_probe、启动时已熔断，或本进程已发生 GPU→CPU 回退。"""
    return GPU_PROBE_FILE.is_file() or _DEFAULT_MANAGER.gpu_guard_tripped() or gpu_runtime_fallback_active()


def reset_gpu_guard() -> None:
    """POST /api/system/reset-gpu-guard：清除 .gpu_probe、启动熔断与进程级回退标志，下张图重新尝试显卡。"""
    global _GPU_RUNTIME_FALLBACK
    clear_gpu_probe()
    with _GPU_STATE_LOCK:
        _GPU_RUNTIME_FALLBACK = False
    _DEFAULT_MANAGER.reset_gpu_guard()
