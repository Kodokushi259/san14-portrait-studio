# SAN14 Portrait Studio (San14 呼吸立绘工具)

[简体中文](README.md) | **English**

An offline portrait cutout, breathing-sprite generator, and one-click game importer for **Romance of the Three Kingdoms XIV (RTK14 / San14)** players and modders. No Photoshop required — powered by local ONNX AI matting, an interactive mask editor, and a pure-Python `ScreenLayout.rdb` / G1T / BC3 incremental importer (zero external `.exe` dependencies).

> **UI Language Note**: The built-in web workbench currently provides **Simplified Chinese / Traditional Chinese** UI. PRs adding English translations to [`app/web/js/i18n.js`](app/web/js/i18n.js) are welcome.

## Quick Links

| Goal | Where to look / Run |
|---|---|
| Ready-to-use portable Windows builds | Download from GitHub Releases (`Full` with bundled models / `Lite` with in-app downloader) |
| Full player manual (Chinese) | [`使用说明.md`](使用说明.md) (rendered to PDF in release packages) |
| Run Web Workbench from source | See **Run from Source** below (portable users double-click `启动工具.bat`) |
| Headless CLI batch conversion (`input/` -> `output/`) | `set PYTHONPATH=app && python -m src.app.cli` |
| Build Full + Lite portable release packages | `python app/tools/build_release.py --smoke-test --zip` |
| Model sources & third-party licenses | [`app/models/LICENSES/README.txt`](app/models/LICENSES/README.txt) |
| Engineering conventions & code budgets | [`app/AGENTS.md`](app/AGENTS.md) |

## Key Features

- **Spec-accurate RTK14 BMP trio**: Generates `512`, `1024`, and `2048` 32-bit transparent BMPs matching official game specs (preserved opaque RGB backdrop for `512`/`2048`, straight-alpha edge bleed for `1024`).
- **Open-source offline AI matting & pose slicing**: Supports **BiRefNet-lite 512** / **BEN2** (MIT) for cutout and **RTMO-s / RTMO-m Body7** (Apache-2.0) for `2048` neck/waist breathing seams. Automatically accelerates on AMD / NVIDIA / Intel GPUs via Windows DirectML with automatic CPU fallback.
- **Zero-build native HTML5/Canvas workbench**: Interactive drag/zoom alignment across all 3 views, draggable B1/B2 seam guides with live breathing preview, brush-based mask refinement, 5 procedural classical ink backdrops, content-based deduplication, and rework tuning recall.
- **Built-in one-click game importer**: Writes directly to an incremental package (e.g. `ScreenLayout.rdb.bin80`) without modifying the original 2 GB game archive, with backup protection, single/batch restore, and compatibility with major MOD packs.

## Run from Source

- **Requirements**: Windows 10 / 11 (x64), Python 3.10+.
- **Install dependencies**:

```powershell
pip install -r app/requirements.txt
```

- **Launch local workbench**:

```powershell
$env:PYTHONPATH = "app"
python -m src.app.launcher
```

- **Download ONNX models**: Large `.onnx` model weights are excluded from Git. Open **Models & Settings** in the workbench to download models with automatic SHA256 verification (supports HuggingFace and domestic mirror). See [`app/models/registry.json`](app/models/registry.json).

## Directory Layout

```text
.
├── 启动工具.bat              # Portable Windows launcher (uses app/runtime/python)
├── 使用说明.md               # User manual source (compiled to PDF on release build)
├── input/                    # Default batch input folder
├── output/                   # Default 512/1024/2048 BMP output folder
└── app/
    ├── src/                  # Core Python pipeline (core / matting / importer / app)
    ├── web/                  # Zero-build HTML5 / Canvas web workbench
    ├── config/               # Default settings (settings.default.json)
    ├── models/               # Model registry, lightweight animeface cascade & licenses
    ├── tests/                # unittest regression suite & file-size budget guard
    └── tools/                # Release bundler (build_release.py) & PDF manual renderer
```

## Testing & Packaging

Run the full regression test suite from `app/`:

```powershell
cd app
python -m unittest discover -s tests -v
```

With an embedded Python runtime in `app/runtime/python/` (or via `--runtime-src`), build and smoke-test both Full and Lite portable archives:

```powershell
python app/tools/build_release.py --smoke-test --zip
```

## Disclaimer, License & Credits

- Fan-made free and open-source modding utility for *Romance of the Three Kingdoms XIV*; not affiliated with KOEI TECMO. Users are responsible for the copyright compliance of their own artwork.
- Source code is licensed under the [MIT License](LICENSE). Third-party model licenses are listed in [`app/models/LICENSES/README.txt`](app/models/LICENSES/README.txt).
- Special thanks to **似曾ぅ相识** (breathing sprite layout specifications) and **程序员江小凡** (early `bin80` incremental pack reference).
