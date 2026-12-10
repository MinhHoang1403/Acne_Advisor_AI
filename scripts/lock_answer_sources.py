"""Ghi mã băm mã nguồn của đường trả lời vào ``data/answer_source_lock.json``.

Vì sao cần: ``pipeline_fingerprint`` được ghép từ các chuỗi version khai báo tay
(``src/observability/versioning.py``). Sửa prompt, agent hay retrieval mà quên đổi version
thì fingerprint vẫn y nguyên dù hành vi đã khác, và không còn chứng minh được hệ thống
đang chạy khớp bản đã đánh giá. ``tests/test_answer_source_lock.py`` so mã băm hiện tại
với tệp khóa này; lệch là CI báo lỗi, buộc người sửa quyết định có chủ đích:

- Sửa làm đổi hành vi trả lời: đổi version tương ứng (fingerprint đổi) rồi chạy lại lệnh này.
- Sửa không đổi hành vi (comment, đổi tên nội bộ): chỉ chạy lại lệnh này.

Chạy: ``python scripts/lock_answer_sources.py``
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
LOCK_PATH = PROJECT_ROOT / "data" / "answer_source_lock.json"

# Mã nguồn quyết định câu trả lời ở runtime: agent, truy xuất, tri thức, kiểm tra chất
# lượng, cache câu trả lời, gọi LLM, ngân sách thời gian và bảng version. Không gồm API,
# đăng nhập, database, ingestion (đã được build ID của kho tri thức đại diện) và tracing.
# Danh mục đồ thị lâm sàng là dữ liệu nhưng quyết định điểm neo truy xuất và không thuộc
# build ID, nên được khóa cùng mã nguồn.
ANSWER_SOURCE_ROOTS = (
    "src/agent",
    "src/retrieval",
    "src/knowledge",
    "src/quality",
    "src/cache",
    "src/integrations",
    "src/resilience",
    "src/observability/versioning.py",
    "data/taxonomy/clinical_graph_catalog.yaml",
)


def answer_source_files() -> list[Path]:
    """Danh sách file thuộc đường trả lời (``.py`` trong thư mục và file chỉ định), sắp xếp ổn định."""

    files: set[Path] = set()
    for root in ANSWER_SOURCE_ROOTS:
        path = PROJECT_ROOT / root
        if path.is_file():
            files.add(path)
        else:
            files.update(path.rglob("*.py"))
    return sorted(files, key=lambda item: item.relative_to(PROJECT_ROOT).as_posix())


def answer_source_digest() -> str:
    """SHA-256 của đường dẫn và nội dung từng file (chuẩn hóa xuống dòng về LF).

    Chuẩn hóa CRLF → LF để Windows (git autocrlf) và CI Linux cho cùng một mã băm.
    """

    digest = hashlib.sha256()
    for path in answer_source_files():
        digest.update(path.relative_to(PROJECT_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes().replace(b"\r\n", b"\n"))
        digest.update(b"\0")
    return digest.hexdigest()


def main() -> int:
    sys.path.insert(0, str(PROJECT_ROOT))
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    from src.observability.versioning import current_pipeline_fingerprint

    payload = {
        "pipeline_fingerprint": current_pipeline_fingerprint(),
        "source_digest": answer_source_digest(),
        "source_roots": list(ANSWER_SOURCE_ROOTS),
        "file_count": len(answer_source_files()),
    }
    LOCK_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Đã ghi {LOCK_PATH.relative_to(PROJECT_ROOT).as_posix()}: {payload['file_count']} file, "
          f"fingerprint {payload['pipeline_fingerprint']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
