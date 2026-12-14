# -*- coding: utf-8 -*-
"""代码文件体量棘轮门禁：保证 src/ 与 tools/ 单文件不超过 1500 行硬线。"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TARGET_DIRS = [ROOT / "src", ROOT / "tools"]
HARD_LIMIT = 1500
SOFT_LIMIT = 800
EXEMPT_RE = re.compile(r"#\s*budget-exempt:\s*(.+)")
VAGUE_REASONS = ("暂时不拆", "以后再说", "todo", "later", "skip")
CODE_EXTS = {".py", ".js", ".mjs", ".css"}


def _has_valid_exemption(lines: list[str]) -> bool:
    for line in lines[:40]:
        m = EXEMPT_RE.search(line)
        if m and len(m.group(1).strip()) >= 12 and not any(v in m.group(1).lower() for v in VAGUE_REASONS):
            return True
    return False


class TestCodeBudget(unittest.TestCase):
    def test_code_file_line_budget(self) -> None:
        files = []
        for d in TARGET_DIRS:
            if d.is_dir():
                for p in sorted(d.rglob("*")):
                    if p.is_file() and p.suffix.lower() in CODE_EXTS and "__pycache__" not in p.parts:
                        files.append(p)
        self.assertTrue(len(files) > 0, "未找到 src/ 或 tools/ 下的代码文件")
        for f in files:
            lines = f.read_text(encoding="utf-8", errors="replace").splitlines()
            cnt = len(lines)
            if cnt > HARD_LIMIT:
                self.assertTrue(
                    _has_valid_exemption(lines),
                    f"{f.relative_to(ROOT)} ({cnt} 行) 超过 {HARD_LIMIT} 硬线且前 40 行缺少 # budget-exempt: 说明",
                )


if __name__ == "__main__":
    unittest.main()
