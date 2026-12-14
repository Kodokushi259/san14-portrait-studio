# -*- coding: utf-8 -*-
"""日志记录、启动自检、弹窗提示与脱敏诊断导出。"""
from __future__ import annotations

import ctypes
import getpass
import json
import logging
import platform
import re
import sys
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Any

from src.matting.registry import list_models, list_pose_models
from src.paths import APP_DIR, GPU_PROBE_FILE, LOGS_DIR, ROOT, USERDATA_DIR

LOG_FILE = LOGS_DIR / "app.log"
_LOGGER: logging.Logger | None = None


def get_logger() -> logging.Logger:
    global _LOGGER
    if _LOGGER is not None:
        return _LOGGER
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("san14_v2")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fh = RotatingFileHandler(LOG_FILE, maxBytes=1_000_000, backupCount=3, encoding="utf-8")
        fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    _LOGGER = logger
    return logger


def show_error_box(title: str, message: str) -> None:
    """在 pythonw 无控制台环境下用 Win32 原生弹窗显示启动/运行时致命错误。"""
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, str(message), str(title), 0x10)
            return
        except Exception:
            pass
    sys.stderr.write(f"[{title}] {message}\n")


def _get_ram_gb() -> float | None:
    if sys.platform != "win32":
        return None
    try:
        class MEMSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        st = MEMSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st)):
            return round(st.ullTotalPhys / (1024**3), 1)
    except Exception:
        pass
    return None


def _check_avx() -> bool | None:
    if sys.platform != "win32":
        return None
    try:
        # PF_AVX_INSTRUCTIONS_AVAILABLE = 39
        return bool(ctypes.windll.kernel32.IsProcessorFeaturePresent(39))
    except Exception:
        return None


def _check_root_writable() -> bool:
    """检测程序根目录是否可写（拦住 Program Files 只读目录或压缩包内直接双击）。"""
    probe = USERDATA_DIR / ".write_probe"
    try:
        USERDATA_DIR.mkdir(parents=True, exist_ok=True)
        probe.write_text("ok", encoding="utf-8")
        probe.unlink(missing_ok=True)
        return True
    except Exception:
        return False


def _path_pattern(path_text: str) -> str:
    """把路径转成不区分正反斜杠（含重复斜杠，如 JSON 转义后的 \\\\）的正则。"""
    parts = [re.escape(seg) for seg in re.split(r"[\\/]+", path_text.strip("\\/")) if seg]
    return r"[\\/]+".join(parts)


def _redact(text: str) -> str:
    """不区分大小写地全局脱敏 home 路径与用户名（正反斜杠变体均覆盖）。"""
    try:
        home = str(Path.home())
    except Exception:
        home = ""
    if home and len(home) > 3:
        text = re.sub(_path_pattern(home), "<HOME>", text, flags=re.IGNORECASE)
    try:
        user = getpass.getuser()
    except Exception:
        user = ""
    # 过短的用户名（如 "a"）全局替换会把正常日志打烂，此时只替换路径段里的用户名
    if user and len(user) >= 3:
        text = re.sub(re.escape(user), "<USER>", text, flags=re.IGNORECASE)
    elif user:
        text = re.sub(r"([\\/]+)" + re.escape(user) + r"(?=[\\/]|$)", r"\1<USER>", text, flags=re.IGNORECASE)
    return text


def preflight_check() -> list[str]:
    """运行启动前环境自检（写权限、路径长度、AVX、ONNX DLL），返回阻断问题列表。"""
    issues: list[str] = []
    if not _check_root_writable():
        issues.append(
            f"当前程序目录无写入权限：\n{ROOT}\n"
            "请先将压缩包完整解压到非系统盘浅层目录（如 D:\\San14_v2\\），\n"
            "不要放在 Program Files 等受保护目录，也不要在压缩包预览窗口中直接双击运行。"
        )
    if len(str(ROOT)) > 180:
        issues.append(f"当前目录路径过长（{len(str(ROOT))} 字符），建议移动到浅层目录（如 D:\\San14\\）以防路径超限。")
    if _check_avx() is False:
        issues.append(
            "检测到当前 CPU 不支持 AVX 指令集（老旧处理器或受限虚拟机）。\n"
            "内置 ONNX 推理运行库需要支持 AVX 的 64 位处理器，无法在当前机器上运行 AI 抠图。"
        )
    try:
        import onnxruntime as ort  # noqa: F401
    except Exception as e:
        issues.append(
            "ONNX 推理运行库加载失败（可能缺少 VC++ 2015-2022 运行库 msvcp140.dll）：\n"
            f"详情: {e}\n请确保解压了完整压缩包，或安装微软 VC++ 运行库。"
        )
    if not issues:
        ram = _get_ram_gb()
        if ram is not None and ram < 4.5:
            get_logger().warning("检测到本机内存较小: %.1f GB", ram)
        if not any(m["installed"] for m in list_models()):
            get_logger().info("当前未检测到内置抠图模型（精简版模式）：可在工作台点击「国内镜像一键下载」，或直接处理自带透明通道 PNG。")
    return issues


def get_process_memory_mb() -> tuple[float, float]:
    """返回当前进程 (WorkingSet_MB, PrivateMemory_MB)。"""
    if sys.platform != "win32":
        return 0.0, 0.0
    try:
        from ctypes import wintypes

        class PMC_EX(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
                ("PrivateUsage", ctypes.c_size_t),
            ]

        psapi = ctypes.WinDLL("psapi")
        k32 = ctypes.WinDLL("kernel32")
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC_EX), wintypes.DWORD]
        c = PMC_EX()
        c.cb = ctypes.sizeof(c)
        if psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
            return round(c.WorkingSetSize / 1024 / 1024, 1), round(c.PrivateUsage / 1024 / 1024, 1)
    except Exception:
        pass
    return 0.0, 0.0


def read_recent_logs(tail: int = 120) -> str:
    """读取最近日志并脱敏用户名路径。"""
    if not LOG_FILE.is_file():
        return ""
    lines = LOG_FILE.read_text(encoding="utf-8", errors="replace").splitlines()
    return _redact("\n".join(lines[-tail:]))


def collect_diagnostics() -> dict[str, Any]:
    """收集脱敏诊断信息（系统、硬件、版本号、模型状态与最近日志）。"""
    ver_file = APP_DIR / "version.json"
    ver = json.loads(ver_file.read_text(encoding="utf-8")) if ver_file.is_file() else {}
    models = [
        {"id": m["id"], "installed": m["installed"], "size_mb": m.get("actual_size_mb")}
        for m in list_models()
    ]
    pose_models = [
        {"id": m["id"], "installed": m["installed"], "size_mb": m.get("actual_size_mb")}
        for m in list_pose_models()
    ]
    ws_mb, pm_mb = get_process_memory_mb()
    ort_ver, ort_provs = "", []
    try:
        import onnxruntime as ort

        ort_ver = str(ort.__version__)
        ort_provs = list(ort.get_available_providers())
    except Exception:
        pass
    return {
        "app": ver,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "ort_version": ort_ver,
        "ort_providers": ort_provs,
        "ram_gb": _get_ram_gb(),
        "proc_mem_mb": {"working_set": ws_mb, "private": pm_mb},
        "avx_supported": _check_avx(),
        "gpu_crash_guard_tripped": GPU_PROBE_FILE.is_file(),
        "root_len": len(str(ROOT)),
        "models": models,
        "pose_models": pose_models,
        "log_tail": read_recent_logs(80),
    }
