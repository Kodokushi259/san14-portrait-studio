# San14 呼吸立绘工具 v2.1.0 · 工程规范

## 目录与写入边界
- 仓库根目录保留面向开发与开源展示的 `README.md`、`LICENSE`、`使用说明.md`、`启动工具.bat`、`input/` 与 `output/`；核心程序与资源（`src/`、`web/`、`tests/`、`tools/`、`models/`、`assets/`、`config/`、`runtime/`、`userdata/`、`_runtime_cache/`）统一收纳在 `app/` 目录下。
- 发版打包由 `app/tools/build_release.py` 组装，面向玩家的便携包根目录仅保留 `启动工具.bat`、`使用说明.pdf`（自动由 `使用说明.md` 渲染）、`input/`、`output/` 与 `app/`。
- `.bat` 批处理必须保持纯 ASCII + CRLF（禁止 `chcp 65001` 与中文 echo），所有中文由 Python / Web UI 输出。

## 代码体量与门禁
- `src/` 与 `tools/` 单文件软线 800 行、硬线 1500 行；新增/重构超 800 行前须按 `code-file-budget` 规范拆分。
- 交付前必跑全量单测（含代码体量门禁）：
  - `python -m unittest discover -s tests -v`
  - 静态扫描确认无遗留 PS/COM/SciPy/`gettempdir` 引用。

## 高频工程铁律
- **[中文路径安全]** Why: OpenCV `CascadeClassifier` 等底层 C++ 接口在 Windows 非 ASCII 路径下返回空模型 | Rule: 禁止直接传文件绝对路径给底层级联，必须经 `cv2.FileStorage(..., cv2.FILE_STORAGE_MEMORY)` 或内存 `bytes` 加载。
- **[合规与干净分发]** Why: 完整版随包附带双 MIT 抠图模型与 Apache-2.0 姿态模型且依赖 `onnxruntime` C++ 运行库 | Rule: `build_release.py` 必须保留 `*.dist-info` 并生成 `THIRD_PARTY_NOTICES.txt`，随包 app-local 部署 VC++ DLL，发版禁止带入 `userdata/`、`_runtime_cache/`、`__pycache__`。
- **[线程与生命周期]** Why: 推理后端非全线程安全，且最小化时 Chromium 定时器会被节流 | Rule: 所有模型推理走单工作线程队列或全局推理锁；有批处理任务进行时禁止心跳自动退出。
