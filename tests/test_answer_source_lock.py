"""Chặn việc sửa mã nguồn đường trả lời mà không cập nhật version/khóa (xem scripts/lock_answer_sources.py)."""

from __future__ import annotations

import json

from scripts.lock_answer_sources import LOCK_PATH, answer_source_digest


def test_answer_sources_match_the_recorded_lock() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    assert answer_source_digest() == lock["source_digest"], (
        "Mã nguồn đường trả lời (agent/retrieval/knowledge/quality/cache/integrations/"
        "resilience/versioning, danh mục đồ thị lâm sàng) đã đổi so với "
        "data/answer_source_lock.json. "
        "Nếu thay đổi làm đổi hành vi trả lời: đổi version tương ứng trong "
        "src/observability/versioning.py rồi chạy `python scripts/lock_answer_sources.py`. "
        "Nếu không đổi hành vi (comment, đổi tên nội bộ): chỉ cần chạy lại lệnh đó."
    )


def test_lock_records_a_pipeline_fingerprint() -> None:
    lock = json.loads(LOCK_PATH.read_text(encoding="utf-8"))

    assert len(lock["pipeline_fingerprint"]) == 24
    assert lock["file_count"] > 0
