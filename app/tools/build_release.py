# -*- coding: utf-8 -*-
"""一条龙发版打包与完整性自检脚本：产出干净「完整版 + 精简版」并实测包内冒烟。"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent if APP_DIR.name == "app" else APP_DIR
DEFAULT_RUNTIME_SRC = APP_DIR / "runtime" / "python"
SYS32 = Path(r"C:\Windows\System32")

VCPP_DLLS = (
    "msvcp140.dll",
    "msvcp140_1.dll",
    "msvcp140_2.dll",
    "vcruntime140.dll",
    "vcruntime140_1.dll",
    "vcruntime140_threads.dll",
    "concrt140.dll",
    "vcomp140.dll",
)

KEEP_SITE_PKGS = {
    "numpy",
    "numpy.libs",
    "cv2",
    "PIL",
    "onnxruntime",
    "flatbuffers",
    "packaging",
    "google",
}

KEEP_DIST_INFO_PREFIXES = (
    "numpy-",
    "opencv_python-",
    "pillow-",
    "onnxruntime-",
    "onnxruntime_directml-",
    "flatbuffers-",
    "packaging-",
    "protobuf-",
)

DROP_RUNTIME_DIRS = ("include", "libs", "Scripts", "share")
DROP_STDLIB_DIRS = ("test", "tests", "ensurepip", "idlelib", "turtledemo", "tkinter")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def dir_size_mb(path: Path) -> float:
    total = 0
    for p in path.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return round(total / 1024 / 1024, 2)


def _ignore_junk(_dir: str, names: list[str]) -> set[str]:
    return {n for n in names if n in ("__pycache__", ".pytest_cache", ".git") or n.endswith((".pyc", ".pyo"))}


def copy_slim_runtime(src_rt: Path, dst_rt: Path) -> None:
    """拷贝并精简 Python 运行时，保留 *.dist-info 许可证并随包部署 VC++ DLL。"""
    if not src_rt.is_dir():
        raise FileNotFoundError(
            f"找不到便携 Python 运行时目录: {src_rt}（请放置于 app/runtime/python 或通过 --runtime-src 指定）"
        )
    if dst_rt.exists():
        shutil.rmtree(dst_rt)

    dst_rt.mkdir(parents=True, exist_ok=True)
    for item in src_rt.iterdir():
        if item.name in DROP_RUNTIME_DIRS:
            continue
        dst_item = dst_rt / item.name
        if item.is_file():
            shutil.copy2(item, dst_item)
        elif item.name == "DLLs":
            shutil.copytree(item, dst_item, ignore=_ignore_junk)
        elif item.name == "Lib":
            dst_lib = dst_rt / "Lib"
            dst_lib.mkdir(parents=True, exist_ok=True)
            for lib_entry in item.iterdir():
                if lib_entry.name == "site-packages":
                    continue
                if lib_entry.name in DROP_STDLIB_DIRS:
                    continue
                if lib_entry.is_file():
                    shutil.copy2(lib_entry, dst_lib / lib_entry.name)
                else:
                    shutil.copytree(lib_entry, dst_lib / lib_entry.name, ignore=_ignore_junk)

    src_sp = src_rt / "Lib" / "site-packages"
    dst_sp = dst_rt / "Lib" / "site-packages"
    dst_sp.mkdir(parents=True, exist_ok=True)
    for entry in src_sp.iterdir():
        nm = entry.name
        keep = (
            nm in KEEP_SITE_PKGS
            or any(nm.startswith(pref) and nm.endswith(".dist-info") for pref in KEEP_DIST_INFO_PREFIXES)
            or (nm.endswith(".pth") and "pywin32" not in nm.lower() and "distutils" not in nm.lower())
        )
        if not keep:
            continue
        dst_entry = dst_sp / nm
        if entry.is_file():
            shutil.copy2(entry, dst_entry)
        else:
            shutil.copytree(entry, dst_entry, ignore=_ignore_junk)

    # 移除 cv2 中体积巨大且本项目不用的视频编解码 ffmpeg DLL (~25MB)
    for dll in (dst_sp / "cv2").glob("opencv_videoio_ffmpeg*.dll"):
        dll.unlink()

    # app-local 部署 VC++ 2015-2022 运行库 DLL
    ort_capi = dst_sp / "onnxruntime" / "capi"
    for dll_name in VCPP_DLLS:
        src_dll = SYS32 / dll_name
        if src_dll.is_file():
            shutil.copy2(src_dll, dst_rt / dll_name)
            if ort_capi.is_dir():
                shutil.copy2(src_dll, ort_capi / dll_name)
        else:
            print(f"[WARN] System32 未找到 {dll_name}，跳过", flush=True)


def _app_version() -> str:
    ver_p = APP_DIR / "version.json"
    if ver_p.is_file():
        try:
            ver = str(json.loads(ver_p.read_text(encoding="utf-8")).get("version", "")).strip()
            if ver:
                return ver
        except Exception:
            pass
    return "2.1.0"


def generate_third_party_notices(pkg_root: Path, include_matting: bool) -> str:
    """汇总开源运行库、检测/抠图模型与第三方工具声明，生成 THIRD_PARTY_NOTICES.txt。"""
    app_ver = _app_version()
    lines = [
        "THIRD-PARTY SOFTWARE NOTICES AND INFORMATION",
        "=" * 64,
        "",
        f"本软件包（San14 呼吸立绘工具 v{app_ver}）包含以下第三方开源软件与模型：",
        "",
        "1. 免责声明",
        "   - 本工具为玩家交流制作的免费开源《三国志14》MOD 辅助工具，非 KOEI TECMO 官方软件。",
        "   - 用户应对所处理和导入的图片素材版权合规自行负责。",
        "",
        "2. 内置功能说明",
        "   - 本工具已内置纯 Python/NumPy 《三国志14》ScreenLayout.rdb / G1T / BC3 增量导入与还原引擎，不再附带任何第三方外部 exe。",
        "",
        "3. AI 模型与授权",
        "   - lbpcascade_animeface.xml: nagadomi/lbpcascade_animeface (MIT License)",
        "   - face_yolo_v0m.onnx: HuggingFace 公开人脸检测权重",
    ]
    reg_p = pkg_root / "models" / "registry.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8")) if reg_p.is_file() else {}
    for entry in reg.get("pose_models", []):
        fn = entry.get("filename", "")
        if (pkg_root / "models" / "detect" / fn).is_file():
            lines.append(f"   - {fn}: {entry.get('name_zh_hans', fn)} ({entry.get('license', 'Apache-2.0')})")
    if include_matting:
        for entry in reg.get("matting_models", []):
            fn = entry.get("filename", "")
            lic = entry.get("license", "MIT")
            lines.append(f"   - {fn}: {entry.get('name_zh_hans', fn)} ({lic})")
    lines += ["", "4. Python 运行库依赖许可（从 dist-info 自动汇总）", "-" * 64]

    sp = pkg_root / "runtime" / "python" / "Lib" / "site-packages"
    for di in sorted(sp.glob("*.dist-info")):
        meta = di / "METADATA"
        name, ver, lic = di.name, "", ""
        if meta.is_file():
            for ln in meta.read_text(encoding="utf-8", errors="replace").splitlines():
                if ln.startswith("Name: "):
                    name = ln[6:].strip()
                elif ln.startswith("Version: "):
                    ver = ln[9:].strip()
                elif ln.startswith("License: ") and not lic:
                    lic = ln[9:].strip()
                elif ln.startswith("License-Expression: ") and not lic:
                    lic = ln[20:].strip()
        lines.append(f"- {name} {ver} | License: {lic or '见对应 dist-info'}")
        for lf in sorted(di.glob("LICENSE*")) + sorted(di.glob("COPYING*")):
            if lf.is_file():
                txt = lf.read_text(encoding="utf-8", errors="replace").strip()
                lines.append("  " + "\n  ".join(txt.splitlines()[:12]))
    text = "\n".join(lines) + "\n"
    (pkg_root / "THIRD_PARTY_NOTICES.txt").write_text(text, encoding="utf-8")
    return text


def verify_registry_hashes(pkg_root: Path, include_matting: bool) -> None:
    reg_p = pkg_root / "models" / "registry.json"
    reg = json.loads(reg_p.read_text(encoding="utf-8"))
    for entry in reg.get("matting_models", []):
        mp = pkg_root / "models" / "matting" / entry["filename"]
        if include_matting:
            if not mp.is_file():
                raise FileNotFoundError(f"完整版缺少内置模型: {mp}")
            got = sha256_file(mp)
            exp = entry.get("sha256", "")
            if exp and got != exp:
                raise RuntimeError(f"模型 SHA256 校验失败: {mp.name} ({got} != {exp})")
            print(f"  [OK] 模型校验通过: {mp.name} ({dir_size_mb_file(mp)} MB)", flush=True)
    default_pose = reg.get("default_pose", "rtmo_s_body7")
    for entry in reg.get("pose_models", []):
        pp = pkg_root / "models" / "detect" / entry["filename"]
        if include_matting or entry.get("id") == default_pose:
            if not pp.is_file():
                raise FileNotFoundError(f"缺少内置姿态模型: {pp}")
        if pp.is_file():
            got = sha256_file(pp)
            exp = entry.get("sha256", "")
            if exp and got != exp:
                raise RuntimeError(f"姿态模型 SHA256 校验失败: {pp.name} ({got} != {exp})")
            print(f"  [OK] 姿态模型校验通过: {pp.name} ({dir_size_mb_file(pp)} MB)", flush=True)


def dir_size_mb_file(p: Path) -> float:
    return round(p.stat().st_size / 1024 / 1024, 2)


def assemble_package(dst_pkg: Path, slim_rt_src: Path, include_matting: bool) -> None:
    """组装单个干净发版包（根部只留启动脚本、说明与 input/output，其余全部收纳进 app/）。"""
    if dst_pkg.exists():
        shutil.rmtree(dst_pkg)
    dst_pkg.mkdir(parents=True, exist_ok=True)
    dst_app = dst_pkg / "app"
    dst_app.mkdir(parents=True, exist_ok=True)

    # 1. 根目录仅保留入口 bat 与 PDF 使用说明（面向不懂 Markdown 的普通玩家），以及 input / output
    pdf_manual = ROOT / "使用说明.pdf"
    md_manual = ROOT / "使用说明.md"
    if not pdf_manual.is_file() or (md_manual.is_file() and md_manual.stat().st_mtime > pdf_manual.stat().st_mtime):
        from render_manual_pdf import render_manual_pdf

        render_manual_pdf(md_manual, pdf_manual)
    for fn in ("启动工具.bat", "使用说明.pdf"):
        shutil.copy2(ROOT / fn, dst_pkg / fn)
    (dst_pkg / "input").mkdir(exist_ok=True)
    (dst_pkg / "output").mkdir(exist_ok=True)

    # 2. 其余程序/资源/许可证/运行时统一收纳进 app/
    for fn in ("requirements.txt", "version.json"):
        shutil.copy2(APP_DIR / fn, dst_app / fn)
    lic_src = ROOT / "LICENSE" if (ROOT / "LICENSE").is_file() else APP_DIR / "LICENSE"
    shutil.copy2(lic_src, dst_app / "LICENSE")

    (dst_app / "config").mkdir(exist_ok=True)
    shutil.copy2(APP_DIR / "config" / "settings.default.json", dst_app / "config" / "settings.default.json")

    (dst_app / "assets").mkdir(exist_ok=True)

    shutil.copytree(APP_DIR / "src", dst_app / "src", ignore=_ignore_junk)
    shutil.copytree(APP_DIR / "web", dst_app / "web", ignore=_ignore_junk)

    reg_src = APP_DIR / "models" / "registry.json"
    reg_data = json.loads(reg_src.read_text(encoding="utf-8"))
    default_pose_fn = next(
        (m["filename"] for m in reg_data.get("pose_models", []) if m.get("id") == reg_data.get("default_pose")),
        "rtmo_s_body7.onnx",
    )
    optional_pose_fns = {
        m["filename"] for m in reg_data.get("pose_models", []) if m["filename"] != default_pose_fn
    }

    def _ignore_detect(dir_path: str, names: list[str]) -> set[str]:
        ignored = _ignore_junk(dir_path, names)
        if not include_matting:
            ignored |= {n for n in names if n in optional_pose_fns}
        return ignored

    shutil.copytree(APP_DIR / "models" / "detect", dst_app / "models" / "detect", ignore=_ignore_detect)
    shutil.copytree(APP_DIR / "models" / "LICENSES", dst_app / "models" / "LICENSES", ignore=_ignore_junk)
    shutil.copy2(reg_src, dst_app / "models" / "registry.json")
    (dst_app / "models" / "matting").mkdir(parents=True, exist_ok=True)
    if include_matting:
        for entry in reg_data.get("matting_models", []):
            fn = entry["filename"]
            src_m = APP_DIR / "models" / "matting" / fn
            if not src_m.is_file():
                raise FileNotFoundError(f"打包完整版失败，缺少注册模型文件: {src_m}")
            shutil.copy2(src_m, dst_app / "models" / "matting" / fn)

    shutil.copytree(slim_rt_src, dst_app / "runtime" / "python", ignore=_ignore_junk)

    generate_third_party_notices(dst_app, include_matting=include_matting)
    verify_registry_hashes(dst_app, include_matting=include_matting)


def run_smoke_test(pkg_root: Path, include_matting: bool) -> None:
    """用发版包自身的精简 runtime 在隔离中文+空格路径下跑全套离线冒烟自检。"""
    app_root = pkg_root / "app"
    py = app_root / "runtime" / "python" / "python.exe"
    env = {**os.environ, "PYTHONPATH": str(app_root)}
    smoke_dir = pkg_root / "_smoke_check"
    in_d = smoke_dir / "输入 样本"
    out_d = smoke_dir / "输出 成品"
    in_d.mkdir(parents=True, exist_ok=True)
    out_d.mkdir(parents=True, exist_ok=True)

    try:
        chk_code = (
            "import sys, numpy, cv2, PIL, onnxruntime\n"
            "from src.app import launcher, server, cli, diagnostics\n"
            "from src.core import pipeline, export_512, export_1024, export_2048\n"
            "from src.importer import bc3_codec, rdb_writer, san14_rdb\n"
            "for bad in ('scipy', 'mediapipe', 'win32com', 'mcp'):\n"
            "    try:\n"
            "        __import__(bad)\n"
            "        raise RuntimeError('不应存在冗余库: ' + bad)\n"
            "    except ImportError:\n"
            "        pass\n"
            "print('[OK] 精简运行时导入校验通过')\n"
        )
        r = subprocess.run([str(py), "-c", chk_code], cwd=str(pkg_root), env=env, capture_output=True, text=True, encoding="utf-8")
        if r.returncode != 0:
            raise RuntimeError(f"运行时导入校验失败:\n{r.stdout}\n{r.stderr}")
        print(r.stdout.strip(), flush=True)

        gen_code = (
            "import numpy as np; from PIL import Image; from pathlib import Path\n"
            f"p = Path({str(in_d / '测试 武将.png')!r})\n"
            "arr = np.zeros((480, 320, 4), dtype=np.uint8)\n"
            "arr[40:440, 80:240] = [190, 150, 130, 255]\n"
            "Image.fromarray(arr, 'RGBA').save(p)\n"
        )
        subprocess.run([str(py), "-c", gen_code], cwd=str(pkg_root), env=env, check=True)
        cli_cmd = [str(py), "-m", "src.app.cli", "--in", str(in_d), "--out", str(out_d), "--no-open"]
        r2 = subprocess.run(cli_cmd, cwd=str(pkg_root), env=env, capture_output=True, text=True, encoding="utf-8")
        if r2.returncode != 0:
            raise RuntimeError(f"CLI 冒烟失败:\n{r2.stdout}\n{r2.stderr}")
        for suf, exp_sz in (("512", 1_048_632), ("1024", 4_194_360), ("2048", 8_388_664)):
            bp = out_d / f"测试 武将_{suf}.bmp"
            if not bp.is_file() or bp.stat().st_size != exp_sz:
                raise RuntimeError(f"冒烟产物异常: {bp}")

        if include_matting:
            rgb_p = in_d / "测试 人物RGB.png"
            gen_rgb = (
                "import numpy as np; from PIL import Image\n"
                "arr = np.full((512, 360, 3), 25, dtype=np.uint8)\n"
                "arr[60:460, 110:250] = [210, 180, 160]\n"
                "arr[90:160, 145:215] = [235, 200, 180]\n"
                f"Image.fromarray(arr, 'RGB').save({str(rgb_p)!r})\n"
            )
            subprocess.run([str(py), "-c", gen_rgb], cwd=str(pkg_root), env=env, check=True)
            cli_cmd2 = [
                str(py), "-m", "src.app.cli",
                "--in", str(in_d), "--out", str(out_d),
                "--no-open",
            ]
            r3 = subprocess.run(cli_cmd2, cwd=str(pkg_root), env=env, capture_output=True, text=True, encoding="utf-8")
            if r3.returncode != 0:
                raise RuntimeError(f"完整版 ONNX 抠图冒烟失败:\n{r3.stdout}\n{r3.stderr}")
            for suf, exp_sz in (("512", 1_048_632), ("1024", 4_194_360), ("2048", 8_388_664)):
                bp = out_d / f"测试 人物RGB_{suf}.bmp"
                if not bp.is_file() or bp.stat().st_size != exp_sz:
                    raise RuntimeError(f"完整版 ONNX 冒烟产物异常: {bp}")
        print(f"  [OK] 发版包冒烟出图通过 ({'完整版' if include_matting else '精简版'})", flush=True)
    finally:
        shutil.rmtree(smoke_dir, ignore_errors=True)
        shutil.rmtree(app_root / "userdata", ignore_errors=True)
        shutil.rmtree(app_root / "_runtime_cache", ignore_errors=True)
        for pc in pkg_root.rglob("__pycache__"):
            shutil.rmtree(pc, ignore_errors=True)


def main() -> int:
    app_ver = _app_version()
    ap = argparse.ArgumentParser(description=f"San14 呼吸立绘 v{app_ver} 发版打包工具")
    ap.add_argument("--runtime-src", default=str(DEFAULT_RUNTIME_SRC), help="基线 python 运行时目录")
    ap.add_argument("--dist-dir", default=str(ROOT / "dist"), help="输出目录")
    ap.add_argument("--smoke-test", action="store_true", help="打完包后在包内运行冒烟自检")
    ap.add_argument("--zip", action="store_true", help="同时生成 .zip 分发压缩包与 SHA256SUMS.txt")
    args = ap.parse_args()

    dist_dir = Path(args.dist_dir).resolve()
    dist_dir.mkdir(parents=True, exist_ok=True)
    slim_cache = dist_dir / "_slim_runtime_cache"

    print("[INFO] 正在构建精简版 Python 运行时...", flush=True)
    copy_slim_runtime(Path(args.runtime_src), slim_cache)
    print(f"  [OK] 精简运行时大小: {dir_size_mb(slim_cache)} MB", flush=True)

    # 纯 ASCII 发版目录与 zip 名，防止繁中/英文系统解压出现乱码目录
    full_pkg = dist_dir / f"San14_Portrait_v{app_ver}_Full"
    lite_pkg = dist_dir / f"San14_Portrait_v{app_ver}_Lite"

    print("\n[INFO] 正在组装完整版（含双离线 MIT 抠图模型）...", flush=True)
    assemble_package(full_pkg, slim_cache, include_matting=True)
    print(f"  [OK] 完整版总大小: {dir_size_mb(full_pkg)} MB", flush=True)

    print("\n[INFO] 正在组装精简版（不含抠图大模型）...", flush=True)
    assemble_package(lite_pkg, slim_cache, include_matting=False)
    print(f"  [OK] 精简版总大小: {dir_size_mb(lite_pkg)} MB", flush=True)

    shutil.rmtree(slim_cache, ignore_errors=True)

    if args.smoke_test:
        print("\n[INFO] 正在对两个发版包运行孤立冒烟测试...", flush=True)
        run_smoke_test(full_pkg, include_matting=True)
        run_smoke_test(lite_pkg, include_matting=False)

    if args.zip:
        sums = []
        for pkg in (full_pkg, lite_pkg):
            zbase = str(dist_dir / pkg.name)
            print(f"[INFO] 正在压缩 {pkg.name}.zip ...", flush=True)
            zpath = Path(shutil.make_archive(zbase, "zip", root_dir=str(dist_dir), base_dir=pkg.name))
            h = sha256_file(zpath)
            sums.append(f"{h}  {zpath.name}  ({dir_size_mb_file(zpath)} MB)")
        (dist_dir / "SHA256SUMS.txt").write_text("\n".join(sums) + "\n", encoding="utf-8")
        print("[OK] 已生成 SHA256SUMS.txt", flush=True)

    print("\n[OK] 发版打包完成:", dist_dir, flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
