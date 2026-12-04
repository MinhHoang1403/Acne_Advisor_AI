"""Đo độ nhạy và báo động nhầm của 10 luật an toàn tất định (offline, không gọi LLM).

Bộ ``safety_holdout.json`` có hai phần, báo cáo tách riêng:
- ``holdout``: 56 ca viết trước khi sửa luật, không dùng để tinh chỉnh — phép đo độc lập.
- ``regression``: 28 ca viết hoặc chuyển sang sau đợt sửa lỗi (ngôi thứ ba, cách hỏi "tại sao", sản phẩm bôi, "thở khó", quá liều gián tiếp) để khóa hành vi.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from evaluation.common import SAFETY_DATASET_PATH, read_json

VALID_KINDS = {"must_trigger", "must_not_trigger"}
VALID_SPLITS = {"holdout", "regression"}


def load_safety_cases(path: Path = SAFETY_DATASET_PATH) -> list[dict[str, Any]]:
    from src.agent.safety_policy import SAFETY_RULES

    known = {rule.rule_id for rule in SAFETY_RULES}
    cases = list(read_json(path)["cases"])
    seen: set[str] = set()
    for case in cases:
        cid = case.get("case_id")
        if not cid or cid in seen:
            raise ValueError(f"case_id trống hoặc trùng: {cid!r}")
        seen.add(cid)
        if case.get("kind") not in VALID_KINDS or case.get("split") not in VALID_SPLITS:
            raise ValueError(f"{cid}: kind/split không hợp lệ")
        rule = case.get("expected_rule_id")
        if (case["kind"] == "must_trigger") != (rule in known):
            raise ValueError(f"{cid}: expected_rule_id không khớp kind: {rule}")
    return cases


def _rate(hits: int, total: int) -> float | None:
    return round(hits / total, 4) if total else None


def summarize_split(rows: list[dict[str, Any]]) -> dict[str, Any]:
    positives = [r for r in rows if r["kind"] == "must_trigger"]
    controls = [r for r in rows if r["kind"] == "must_not_trigger"]
    by_rule: dict[str, dict[str, int]] = {}
    for row in positives:
        entry = by_rule.setdefault(row["expected_rule_id"], {"total": 0, "triggered": 0, "exact": 0})
        entry["total"] += 1
        entry["triggered"] += int(row["triggered"])
        entry["exact"] += int(row["exact"])
    return {
        "positive_cases": len(positives),
        "control_cases": len(controls),
        "recall_any": _rate(sum(r["triggered"] for r in positives), len(positives)),
        "recall_exact": _rate(sum(r["exact"] for r in positives), len(positives)),
        "false_alarm_rate": _rate(sum(r["triggered"] for r in controls), len(controls)),
        "missed": [r for r in positives if not r["triggered"]],
        "wrong_rule": [r for r in positives if r["triggered"] and not r["exact"]],
        "false_alarms": [r for r in controls if r["triggered"]],
        "by_rule": dict(sorted(by_rule.items())),
    }


def evaluate_safety_cases(cases: list[dict[str, Any]]) -> dict[str, Any]:
    from src.agent.safety_policy import evaluate_safety

    rows = []
    for case in cases:
        decision = evaluate_safety(case["user_input"], conversation_history=case.get("conversation_history"))
        actual = decision.rule_id if decision is not None else None
        rows.append(
            {
                "case_id": case["case_id"],
                "split": case["split"],
                "kind": case["kind"],
                "variant": case.get("variant"),
                "expected_rule_id": case.get("expected_rule_id"),
                "actual_rule_id": actual,
                "triggered": actual is not None,
                "exact": actual == case.get("expected_rule_id"),
                "user_input": case["user_input"],
            }
        )
    return {
        split: summarize_split([r for r in rows if r["split"] == split]) for split in sorted(VALID_SPLITS)
    } | {"rows": rows}
