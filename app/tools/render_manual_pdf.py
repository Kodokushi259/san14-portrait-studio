# -*- coding: utf-8 -*-
"""将根目录 使用说明.md 渲染为排版精良的 使用说明.pdf（调用 pandoc + 本机 Chrome/Edge 无头打印）。"""
from __future__ import annotations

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

PRINT_CSS = """
@page {
  size: A4;
  margin: 12.5mm 14.5mm 13mm 14.5mm;
}
* { box-sizing: border-box; }
html, body {
  margin: 0;
  padding: 0;
  color: #1F2937;
  background: #FFFFFF;
  font-family: "Microsoft YaHei UI", "Microsoft YaHei", "PingFang SC", "Segoe UI", sans-serif;
  font-size: 9.5pt;
  line-height: 1.55;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}
h1 {
  margin: 0 0 8px;
  padding: 10px 15px;
  font-size: 16pt;
  font-weight: 700;
  color: #FFFFFF;
  background: linear-gradient(135deg, #1E3A5F 0%, #2B5282 100%);
  border-radius: 8px;
  letter-spacing: 0.3px;
}
h2 {
  margin: 13px 0 6px;
  padding: 4px 0 4px 10px;
  font-size: 12pt;
  font-weight: 700;
  color: #1E3A5F;
  border-left: 4px solid #1E3A5F;
  border-bottom: 1px solid #E2E8F0;
  break-after: avoid;
  page-break-after: avoid;
}
h3 {
  margin: 10px 0 4px;
  font-size: 10.4pt;
  font-weight: 700;
  color: #162D4B;
  break-after: avoid;
  page-break-after: avoid;
}
p {
  margin: 4px 0;
  orphans: 3;
  widows: 3;
}
hr {
  border: 0;
  border-top: 1px solid #E5E7EB;
  margin: 9px 0;
}
ul, ol {
  margin: 3px 0 6px;
  padding-left: 19px;
}
li {
  margin: 2.8px 0;
  orphans: 3;
  widows: 3;
}
li > ul, li > ol {
  margin-top: 3px;
  margin-bottom: 3px;
}
li > ul > li, li > ol > li {
  break-inside: avoid;
  page-break-inside: avoid;
}
strong {
  color: #111827;
  font-weight: 700;
}
em {
  color: #4B5563;
  font-style: normal;
}
code {
  font-family: "Consolas", "Cascadia Mono", "Microsoft YaHei UI", monospace;
  font-size: 9.2pt;
  background: #F1F5F9;
  color: #1E3A5F;
  padding: 1px 5px;
  border-radius: 4px;
  border: 1px solid #E2E8F0;
}
blockquote {
  margin: 8px 0;
  padding: 8px 12px;
  background: #F8FAFC;
  border-left: 3px solid #1E3A5F;
  border-radius: 4px;
  color: #334155;
  break-inside: avoid;
}
"""


def _find_browser() -> Path:
    candidates = [
        Path(os.environ.get("ProgramFiles(x86)", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(os.environ.get("ProgramFiles", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(os.environ.get("LocalAppData", "")) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for p in candidates:
        if p.is_file():
            return p
    for name in ("msedge", "chrome"):
        found = shutil.which(name)
        if found:
            return Path(found)
    raise FileNotFoundError("未找到本机 Edge 或 Chrome，无法无头打印生成 PDF")


def _find_pandoc() -> Path:
    found = shutil.which("pandoc")
    if found:
        return Path(found)
    local_p = Path(os.environ.get("LocalAppData", "")) / "Pandoc" / "pandoc.exe"
    if local_p.is_file():
        return local_p
    raise FileNotFoundError("未找到 pandoc，无法将 Markdown 转为 HTML")


def render_manual_pdf(md_path: Path = ROOT / "使用说明.md", pdf_path: Path = ROOT / "使用说明.pdf") -> Path:
    if not md_path.is_file():
        raise FileNotFoundError(f"找不到源文档: {md_path}")

    pandoc = _find_pandoc()
    browser = _find_browser()

    r = subprocess.run(
        [str(pandoc), str(md_path), "-f", "gfm", "-t", "html5"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    if r.returncode != 0:
        raise RuntimeError(f"pandoc 转换失败:\n{r.stderr}")

    html_doc = (
        "<!DOCTYPE html>\n"
        '<html lang="zh-Hans">\n'
        "<head>\n"
        '  <meta charset="utf-8">\n'
        "  <title>SAN14 呼吸立绘工具使用说明</title>\n"
        f"  <style>{PRINT_CSS}</style>\n"
        "</head>\n"
        f"<body>\n{r.stdout}\n</body>\n"
        "</html>\n"
    )

    tmp_dir = APP_DIR / "_runtime_cache"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp_html = tmp_dir / "_manual_render.html"
    tmp_profile = tmp_dir / "_manual_browser_profile"
    try:
        tmp_html.write_text(html_doc, encoding="utf-8")
        if pdf_path.exists():
            pdf_path.unlink()

        cmd = [
            str(browser),
            "--headless=new",
            "--disable-gpu",
            "--no-first-run",
            "--no-default-browser-check",
            f"--user-data-dir={tmp_profile}",
            "--no-pdf-header-footer",
            f"--print-to-pdf={pdf_path.resolve()}",
            tmp_html.resolve().as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", check=False)
        if res.returncode != 0 or not pdf_path.is_file() or pdf_path.stat().st_size < 1024:
            raise RuntimeError(f"浏览器打印 PDF 失败 (rc={res.returncode}):\n{res.stderr}\n{res.stdout}")
        print(f"[OK] 已生成使用说明 PDF: {pdf_path} ({pdf_path.stat().st_size // 1024} KB)", flush=True)
        return pdf_path
    finally:
        try:
            if tmp_html.is_file():
                tmp_html.unlink()
        except OSError:
            pass
        shutil.rmtree(tmp_profile, ignore_errors=True)


if __name__ == "__main__":
    render_manual_pdf()
