# -*- coding: utf-8 -*-
"""抠图模型注册表管理：解析 models/registry.json、扫描自定义 ONNX 与导入。"""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any

from src.paths import DETECT_MODELS_DIR, MATTING_MODELS_DIR, MODELS_DIR

REGISTRY_PATH = MODELS_DIR / "registry.json"
CUSTOM_META_PATH = MATTING_MODELS_DIR / "custom_models.json"


def _read_registry() -> dict[str, Any]:
    if not REGISTRY_PATH.is_file():
        return {}
    try:
        data = json.loads(REGISTRY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _build_builtin_entries(section: str, target_dir: Path, kind: str) -> tuple[list[dict[str, Any]], set[str]]:
    raw = _read_registry()
    items: list[dict[str, Any]] = []
    known_files: set[str] = set()
    for entry in raw.get(section, []):
        fn = entry["filename"]
        known_files.add(fn)
        fpath = target_dir / fn
        installed = fpath.is_file()
        part_path = target_dir / f"{fn}.part"
        actual_mb = round(fpath.stat().st_size / 1024 / 1024, 1) if installed else entry.get("size_mb", 0)
        items.append({
            **entry,
            "kind": kind,
            "path": str(fpath),
            "installed": installed,
            "has_part": part_path.is_file(),
            "actual_size_mb": actual_mb,
            "custom": False,
        })
    return items, known_files


def builtin_model_filenames() -> set[str]:
    """返回 registry.json 内全部内置（抠图 + 姿态）模型文件名，供导入时防重名覆盖。"""
    raw = _read_registry()
    names: set[str] = set()
    for section in ("matting_models", "pose_models"):
        for entry in raw.get(section, []) or []:
            fn = entry.get("filename") if isinstance(entry, dict) else None
            if fn:
                names.add(str(fn))
    return names


def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _load_custom_entries() -> list[dict[str, Any]]:
    if not CUSTOM_META_PATH.is_file():
        return []
    try:
        data = json.loads(CUSTOM_META_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def list_models() -> list[dict[str, Any]]:
    """列出全部注册抠图模型与 models/matting/ 下自定义放入的 .onnx 文件。"""
    items, known_files = _build_builtin_entries("matting_models", MATTING_MODELS_DIR, "matting")

    for entry in _load_custom_entries():
        fn = entry.get("filename", "")
        if not fn or fn in known_files:
            continue
        known_files.add(fn)
        fpath = MATTING_MODELS_DIR / fn
        items.append({
            **entry,
            "path": str(fpath),
            "installed": fpath.is_file(),
            "actual_size_mb": round(fpath.stat().st_size / 1024 / 1024, 1) if fpath.is_file() else 0,
            "custom": True,
        })

    if MATTING_MODELS_DIR.is_dir():
        for p in sorted(MATTING_MODELS_DIR.glob("*.onnx")):
            if p.name in known_files:
                continue
            stem = p.stem
            items.append({
                "id": f"custom_{stem}",
                "tier": "custom",
                "name_zh_hans": f"自定义模型 ({p.name})",
                "name_zh_hant": f"自訂模型 ({p.name})",
                "filename": p.name,
                "size_mb": round(p.stat().st_size / 1024 / 1024, 1),
                "actual_size_mb": round(p.stat().st_size / 1024 / 1024, 1),
                "input_size": [1024, 1024],
                "mean": [0.485, 0.456, 0.406],
                "std": [0.229, 0.224, 0.225],
                "apply_sigmoid": "auto",
                "output_index": -1,
                "license": "用户自备",
                "path": str(p),
                "installed": True,
                "custom": True,
                "description_zh_hans": "用户本地放入 models/matting/ 的自定义 ONNX 模型",
                "description_zh_hant": "用戶本地放入 models/matting/ 的自訂 ONNX 模型",
            })
    return items


def list_pose_models() -> list[dict[str, Any]]:
    """列出全部注册的 2048 姿态切分模型及本地安装/续传状态。"""
    items, _ = _build_builtin_entries("pose_models", DETECT_MODELS_DIR, "pose")
    return items


def list_all_models() -> list[dict[str, Any]]:
    """合并抠图与姿态模型列表，供下载器按 ID 统一检索。"""
    return list_models() + list_pose_models()


def resolve_pose_model(model_id: str | None = None) -> dict[str, Any] | None:
    """解析目标 2048 姿态模型；缺失时回退默认轻量子模型或任意已安装姿态模型。"""
    installed = [m for m in list_pose_models() if m.get("installed")]
    if not installed:
        return None
    if model_id:
        for m in installed:
            if m["id"] == model_id:
                return m
    default_id = _read_registry().get("default_pose")
    for m in installed:
        if m["id"] == default_id:
            return m
    return installed[0]


def resolve_model(model_id: str | None = None) -> dict[str, Any]:
    """解析目标抠图模型；若目标未安装则自动回退到任意已安装模型。"""
    models = list_models()
    installed = [m for m in models if m["installed"]]
    if not installed:
        raise FileNotFoundError(
            "未检测到任何离线抠图 ONNX 模型！请在工作台主界面点击「国内镜像一键下载」（推荐 BiRefNet_lite_512_fp16.onnx），"
            f"或手动将模型放入 {MATTING_MODELS_DIR} 后重试（透明 PNG 可选「跳过抠图」直接处理）。"
        )
    if model_id:
        for m in installed:
            if m["id"] == model_id:
                return m
    # 尝试读取 registry 默认模型
    if REGISTRY_PATH.is_file():
        default_id = json.loads(REGISTRY_PATH.read_text(encoding="utf-8")).get("default_matting")
        for m in installed:
            if m["id"] == default_id:
                return m
    return installed[0]


def register_custom_model(
    src_onnx: Path,
    name: str = "",
    input_size: int = 1024,
    mean: list[float] | None = None,
    std: list[float] | None = None,
    apply_sigmoid: str | bool = "auto",
) -> dict[str, Any]:
    """导入本地自定义 ONNX 文件到 models/matting/ 并登记元数据。"""
    if not src_onnx.is_file() or src_onnx.suffix.lower() != ".onnx":
        raise ValueError(f"无效 ONNX 模型文件: {src_onnx}")
    MATTING_MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dst = MATTING_MODELS_DIR / src_onnx.name
    if src_onnx.resolve() != dst.resolve():
        shutil.copy2(src_onnx, dst)

    entries = [e for e in _load_custom_entries() if e.get("filename") != dst.name]
    display = name.strip() or dst.stem
    entry = {
        "id": f"custom_{dst.stem}",
        "tier": "custom",
        "name_zh_hans": display,
        "name_zh_hant": display,
        "filename": dst.name,
        "size_mb": round(dst.stat().st_size / 1024 / 1024, 1),
        "input_size": [int(input_size), int(input_size)],
        "mean": mean or [0.485, 0.456, 0.406],
        "std": std or [0.229, 0.224, 0.225],
        "apply_sigmoid": apply_sigmoid,
        "output_index": -1,
        "license": "用户导入",
        "sha256": compute_sha256(dst),
        "description_zh_hans": f"用户导入模型（输入 {input_size}x{input_size}）",
        "description_zh_hant": f"用戶導入模型（輸入 {input_size}x{input_size}）",
    }
    entries.append(entry)
    CUSTOM_META_PATH.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return resolve_model(entry["id"])
