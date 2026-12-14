# -*- coding: utf-8 -*-
"""零第三方依赖的桌面启动兜底入口：捕获 pythonw 无控制台下的任何早期崩溃并弹窗提示。"""
from __future__ import annotations

import ctypes
import os
import sys
import traceback
from pathlib import Path


def _show_fatal_box(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
            return
        except Exception:
            pass
    sys.stderr.write(f"[{title}]\n{message}\n")


_APP_DIR = Path(__file__).resolve().parents[2]
_VC_DLLS = ("msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll")


def _try_write_boot_log(tb_text: str) -> str:
    log_path = _APP_DIR / "userdata" / "logs" / "boot_error.log"
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text(tb_text, encoding="utf-8")
        return f"\n\n错误日志已保存至：\n{log_path}"
    except Exception:
        return "\n\n（当前程序目录不可写，无法保存错误日志。请将整个文件夹移动到非系统盘如 D:\\San14_v2\\ 后重试。）"


def _early_preflight() -> list[str]:
    """导入 numpy/cv2/onnxruntime 之前的纯标准库 + ctypes 自检（AVX、目录写权限、VC++ 运行库）。"""
    issues: list[str] = []
    probe_dir = _APP_DIR / "userdata"
    try:
        probe_dir.mkdir(parents=True, exist_ok=True)
        probe = probe_dir / ".write_probe"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
    except Exception:
        issues.append(
            f"当前程序目录无写入权限：\n{_APP_DIR}\n"
            "请先将压缩包完整解压到非系统盘浅层目录（如 D:\\San14_v2\\），\n"
            "不要放在 Program Files 等受保护目录，也不要在压缩包预览窗口中直接双击运行。"
        )
    if sys.platform != "win32":
        return issues
    try:
        # PF_AVX_INSTRUCTIONS_AVAILABLE = 39
        if not ctypes.windll.kernel32.IsProcessorFeaturePresent(39):
            issues.append(
                "检测到当前 CPU 不支持 AVX 指令集（老旧处理器或受限虚拟机）。\n"
                "内置 ONNX 推理运行库需要支持 AVX 的 64 位处理器，无法在当前机器上运行。"
            )
    except Exception:
        pass
    search_dirs = [
        Path(sys.executable).resolve().parent,
        _APP_DIR / "runtime" / "python" / "Lib" / "site-packages" / "onnxruntime" / "capi",
        Path(os.environ.get("SystemRoot", "C:\\Windows")) / "System32",
    ]
    missing = [dll for dll in _VC_DLLS if not any((d / dll).is_file() for d in search_dirs)]
    if missing:
        issues.append(
            f"缺少 VC++ 2015-2022 运行库文件：{', '.join(missing)}\n"
            "请确保完整解压了压缩包（杀毒软件可能隔离了 DLL），或安装微软 VC++ 2015-2022 x64 运行库。"
        )
    return issues


def main() -> int:
    issues = _early_preflight()
    if issues:
        msg = "\n\n".join(issues)
        hint = _try_write_boot_log("[early preflight]\n" + msg + "\n")
        _show_fatal_box("San14 呼吸立绘工具 · 启动检查未通过", msg + hint)
        return 2
    try:
        from src.app.server import run_server

        return int(run_server())
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    except BaseException:
        tb = traceback.format_exc()
        hint = _try_write_boot_log(tb)
        tail = "\n".join(tb.strip().splitlines()[-12:])
        msg = (
            "San14 呼吸立绘工具启动失败。\n\n"
            "常见原因：\n"
            "1. 未完整解压压缩包，或放在 Program Files 等只读目录；\n"
            "2. 杀毒软件拦截了内置运行库文件；\n"
            "3. 系统缺少 VC++ 2015-2022 运行库或 CPU 不支持 AVX。\n\n"
            f"错误摘要：\n{tail}{hint}"
        )
        _show_fatal_box("San14 呼吸立绘工具 · 启动异常", msg)
        return 1


if __name__ == "__main__":
    sys.exit(main())
