"""Kiểm tra vệ sinh repository: không file nào được Git theo dõi chứa secret thật."""

from __future__ import annotations

from pathlib import Path
import subprocess

PROJECT_ROOT = Path(__file__).resolve().parents[1]
# Ghép chuỗi để chính file test này không tự khớp mẫu.
SECRET_MARKERS = (
    "AI" + "za",
    "GOOGLE" + "_API_KEY=",
    "LLAMA" + "_CLOUD_API_KEY=",
    "POSTGRES" + "_PASSWORD=",
    "NEO4J" + "_PASSWORD=",
)
# File mẫu cấu hình được phép có tên biến (giá trị rỗng hoặc giả).
ALLOWED_FILES = {".env.example"}
BINARY_SUFFIXES = {".png", ".jpg", ".jpeg", ".ico", ".pdf", ".svg", ".woff", ".woff2"}


def test_tracked_files_contain_no_secrets() -> None:
    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()

    findings: list[str] = []
    for rel_path in tracked:
        path = PROJECT_ROOT / rel_path
        if rel_path in ALLOWED_FILES or path.suffix.lower() in BINARY_SUFFIXES:
            continue
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        findings.extend(f"{rel_path}:{marker}" for marker in SECRET_MARKERS if marker in text)

    assert findings == []
