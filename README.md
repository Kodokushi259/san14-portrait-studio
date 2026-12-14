# San14 呼吸立绘工具 (SAN14 Portrait Studio)

**简体中文** | [English](README_EN.md)

面向《三国志14》玩家与 MOD 作者的纯离线呼吸立绘转换与一键导入工具：无需 Photoshop，内置本地 ONNX AI 抠图、交互式细抠蒙版画板，以及零外部 `.exe` 的纯 Python `ScreenLayout.rdb` / G1T / BC3 增量导入引擎。

## 快速导航

| 想做什么 | 看这里 / 跑这里 |
|---|---|
| 普通玩家开箱使用（完整说明） | [使用说明.md](使用说明.md)（发版包内自动附带排版 PDF） |
| 启动本地图形工作台（源码） | 见下方「源码运行」，便携包用户直接双击 `启动工具.bat` |
| 命令行批量转换（`input/` -> `output/`） | `set PYTHONPATH=app && python -m src.app.cli` |
| 打包「完整版 + 精简版」便携发版包 | `python app/tools/build_release.py --smoke-test --zip` |
| 模型来源与第三方开源授权清单 | [app/models/LICENSES/README.txt](app/models/LICENSES/README.txt) |
| 工程目录规范与代码门禁 | [app/AGENTS.md](app/AGENTS.md) |

## 核心特性

- **官方规格三件套直出**：一键生成《三国志14》所需的 `512` / `1024` / `2048` 32-bit 透明 BMP，保留 512/2048 实底 RGB 与 1024 非预乘 Straight-Alpha 边缘细节。
- **全开源离线 AI 抠图与姿态切分**：支持 BiRefNet-lite 512 / BEN2（MIT）与 RTMO Body7（Apache-2.0），Win10/11 DirectML 全显卡自动加速，低显存或老显卡自动回退 CPU。
- **零构建原生 Web 工作台**：简繁双语界面，支持三视图平移/缩放、2048 颈线/腰线拖拽与呼吸动效预览、交互式蒙版精修画板、5 款程序化古风氛围底图、按图去重与返工微调召回。
- **内置一键导入游戏**：直接写入独立增量包（如 `ScreenLayout.rdb.bin80`），不改动官方原版大包，支持单槽/批量写入与安全还原，并兼容曲海金戈等大型 MOD 基线。

## 源码运行

- **系统要求**：Windows 10 / 11 (x64)，Python 3.10+。
- **安装依赖**：

```powershell
pip install -r app/requirements.txt
```

- **启动本地工作台**：

```powershell
$env:PYTHONPATH = "app"
python -m src.app.launcher
```

- **模型权重获取**：为保持源码仓库轻量，大体积 `.onnx` 模型权重不随 Git 分发。启动工作台后可在「模型与设置」中一键下载（支持 HuggingFace 官方源与国内镜像，自动校验 SHA256），注册清单见 [app/models/registry.json](app/models/registry.json)。

## 目录结构

```text
.
├── 启动工具.bat              # 便携版双击启动入口（依赖 app/runtime/python）
├── 使用说明.md               # 面向玩家的使用说明书源码（打包时渲染为 PDF）
├── input/                    # 默认批量输入目录
├── output/                   # 默认三件套输出目录
└── app/
    ├── src/                  # Python 核心管线（core / matting / importer / app）
    ├── web/                  # 零构建原生 HTML5 / Canvas 前端工作台
    ├── config/               # 默认配置 settings.default.json
    ├── models/               # 模型注册表 registry.json、轻量级联与授权说明
    ├── tests/                # unittest 回归测试与代码体量门禁
    └── tools/                # 发版打包（build_release.py）与 PDF 渲染脚本
```

## 测试与发版自检

在 `app/` 目录下运行全量单元测试（含代码体量门禁）：

```powershell
cd app
python -m unittest discover -s tests -v
```

准备便携 Python 运行时于 `app/runtime/python/`（或用 `--runtime-src` 指定）后，打包完整版与精简版并跑孤立冒烟验证：

```powershell
python app/tools/build_release.py --smoke-test --zip
```

## 免责声明、许可与致谢

- 本项目为玩家交流制作的免费开源《三国志14》MOD 辅助工具，非 KOEI TECMO 官方软件；请自行确保所处理图片素材的版权合规。
- 项目源码以 [MIT License](LICENSE) 开源；模型与依赖许可详见 [app/models/LICENSES/README.txt](app/models/LICENSES/README.txt)。
- 特别致谢：**似曾ぅ相识**（呼吸图版式与尺寸参数参考）、**程序员江小凡**（早期 `bin80` 增量包思路参考）。
