"""Bốc ngẫu nhiên có phân tầng các đoạn hạt giống để dựng bộ benchmark RAGAS.

Mỗi ca trả lời trong ``evaluation/dataset.json`` được viết từ đúng một đoạn hạt giống do
script này chọn; ID của đoạn đó là ``reference_context_ids`` của ca. Việc chọn đoạn bằng
máy (không phải người chọn đoạn "dễ") giúp bộ đo khách quan và tái lập được.

Phân bổ số ca cho từng nguồn: tỷ lệ với căn bậc hai số đoạn của nguồn, tối thiểu 1 ca
(square-root allocation, Kish 1965, *Survey Sampling*, mục 7.5 — thỏa hiệp giữa phân bổ đều
và phân bổ tỷ lệ để nguồn lớn không lấn át mà nguồn nhỏ vẫn có mặt). Phần dư làm tròn chia
theo phương pháp số dư lớn nhất (Hamilton).

Script in thêm 2 đoạn dự phòng mỗi nguồn: người soạn chỉ được bỏ một đoạn hạt giống khi
đoạn đó không thể đặt câu hỏi độc lập (mục lục, lời giới thiệu chung, trang đăng nhập...),
và phải ghi lý do bỏ trong evaluation/README.md.

``--exclude`` nhận các file dataset đã có; mọi đoạn đã làm đoạn chuẩn ở đó bị loại khỏi
diện bốc, để bộ mới không trùng đoạn chuẩn với bộ cũ (bộ cũ dùng làm bộ dev khi sửa lỗi).

Chạy (cần Qdrant đang chạy đúng build của bộ benchmark):
    python -m evaluation.benchmark_sampler --seed 20261204 --exclude evaluation/dev_dataset.json --output seeds.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
import os
from pathlib import Path
import random
from typing import Any

DEFAULT_TOTAL_ANSWER_CASES = 80
DEFAULT_SEED = 20261130
# Đoạn quá ngắn thường là tiêu đề/chú thích, không đủ nội dung cho một câu hỏi có đáp án.
MIN_SEED_CHARS = 250
RESERVE_SEEDS_PER_SOURCE = 2


def allocate_cases(
    sizes: dict[str, int], total: int, capacities: dict[str, int] | None = None
) -> dict[str, int]:
    """Phân bổ ``total`` ca theo căn bậc hai kích thước nguồn, mỗi nguồn ít nhất 1 ca.

    ``capacities`` là số đoạn còn bốc được của từng nguồn. Nguồn nào được phân quá sức chứa
    thì giữ đúng sức chứa, phần dư chia lại cho các nguồn còn lại theo cùng quy tắc.
    """

    if capacities:
        fixed: dict[str, int] = {}
        while True:
            rest = {s: n for s, n in sizes.items() if s not in fixed}
            alloc = _allocate_sqrt(rest, total - sum(fixed.values()))
            over = {s for s in rest if alloc[s] > capacities[s]}
            if not over:
                return {**fixed, **alloc}
            fixed.update({s: capacities[s] for s in over})
    return _allocate_sqrt(sizes, total)


def _allocate_sqrt(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Phân bổ căn bậc hai, làm tròn theo số dư lớn nhất (Hamilton)."""

    weights = {source: math.sqrt(n) for source, n in sizes.items()}
    weight_sum = sum(weights.values())
    raw = {source: total * weights[source] / weight_sum for source in sizes}
    alloc = {source: max(1, math.floor(raw[source])) for source in sizes}
    remaining = total - sum(alloc.values())
    by_remainder = sorted(sizes, key=lambda s: (raw[s] - math.floor(raw[s]), s), reverse=True)
    for source in by_remainder[: max(0, remaining)]:
        alloc[source] += 1
    # Mức sàn 1 ca có thể làm tổng vượt quá; bớt ở nguồn đang được cấp dư nhiều nhất.
    while sum(alloc.values()) > total:
        source = max((s for s in alloc if alloc[s] > 1), key=lambda s: (alloc[s] - raw[s], s))
        alloc[source] -= 1
    return alloc


def sample_seeds(
    points: list[tuple[str, dict[str, Any]]],
    *,
    total: int = DEFAULT_TOTAL_ANSWER_CASES,
    seed: int = DEFAULT_SEED,
    excluded_ids: frozenset[str] = frozenset(),
) -> list[dict[str, Any]]:
    """Chọn đoạn hạt giống cho từng nguồn; kết quả chỉ phụ thuộc dữ liệu kho, ``seed`` và
    danh sách đoạn bị loại."""

    source_sizes: dict[str, int] = defaultdict(int)
    for _, payload in points:
        source_sizes[str(payload["source_id"])] += 1
    points = [(point_id, payload) for point_id, payload in points if point_id not in excluded_ids]
    by_source: dict[str, list[tuple[str, dict[str, Any]]]] = defaultdict(list)
    for point_id, payload in points:
        by_source[str(payload["source_id"])].append((point_id, payload))
    eligible_by_source: dict[str, list[tuple[str, dict[str, Any]]]] = {}
    for source, source_items in by_source.items():
        items = sorted(source_items, key=lambda x: x[0])
        eligible_by_source[source] = [
            x for x in items if len(str(x[1].get("text") or "")) >= MIN_SEED_CHARS
        ] or items
    # Kích thước nguồn tính trên toàn kho (như bộ cũ); sức chứa là số đoạn đủ điều kiện còn lại.
    alloc = allocate_cases(
        {s: source_sizes[s] for s in by_source},
        total,
        capacities={s: len(v) for s, v in eligible_by_source.items()},
    )
    rng = random.Random(seed)
    result: list[dict[str, Any]] = []
    for source in sorted(by_source):
        items = sorted(by_source[source], key=lambda x: x[0])
        eligible = eligible_by_source[source]
        rng.shuffle(eligible)
        first = items[0][1]
        result.append(
            {
                "source_id": source,
                "title": first.get("source_title") or first.get("document_title"),
                "lang": first.get("language"),
                "alloc": alloc[source],
                "seeds": [
                    {
                        "id": point_id,
                        "kind": payload.get("content_kind"),
                        "section": (payload.get("section_path") or [""])[-1],
                        "text": payload.get("text"),
                    }
                    for point_id, payload in eligible[: alloc[source] + RESERVE_SEEDS_PER_SOURCE]
                ],
            }
        )
    return result


def _load_points(qdrant_url: str, collection: str) -> list[tuple[str, dict[str, Any]]]:
    from qdrant_client import QdrantClient

    client = QdrantClient(url=qdrant_url)
    points: list[tuple[str, dict[str, Any]]] = []
    offset = None
    try:
        while True:
            batch, offset = client.scroll(
                collection, limit=256, offset=offset, with_payload=True, with_vectors=False
            )
            points.extend((str(p.id), dict(p.payload or {})) for p in batch)
            if offset is None:
                break
    finally:
        client.close()
    return points


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--total", type=int, default=DEFAULT_TOTAL_ANSWER_CASES)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--exclude", type=Path, nargs="*", default=[])
    parser.add_argument("--qdrant-url", default=os.getenv("QDRANT_URL", "http://127.0.0.1:6333"))
    parser.add_argument("--collection", default=os.getenv("QDRANT_COLLECTION_NAME", "acne_knowledge"))
    args = parser.parse_args()

    points = _load_points(args.qdrant_url, args.collection)
    build_ids = sorted({str(p.get("build_id") or "") for _, p in points} - {""})
    excluded = frozenset(
        str(chunk_id)
        for path in args.exclude
        for case in json.loads(path.read_text(encoding="utf-8"))["cases"]
        for chunk_id in case.get("reference_context_ids") or []
    )
    seeds = sample_seeds(points, total=args.total, seed=args.seed, excluded_ids=excluded)
    args.output.write_text(json.dumps(seeds, ensure_ascii=False, indent=1), encoding="utf-8")
    print(
        f"build={','.join(build_ids)} | nguồn={len(seeds)} | "
        f"tổng phân bổ={sum(s['alloc'] for s in seeds)} | loại trừ={len(excluded)} đoạn | "
        f"đã ghi {args.output}"
    )


if __name__ == "__main__":
    main()
