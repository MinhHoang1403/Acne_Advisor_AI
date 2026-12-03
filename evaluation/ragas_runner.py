"""Bộ công cụ đánh giá hệ thống Acne Advisor AI bằng phương pháp RAGAS.

Tham khảo khoa học:
- Es et al. (2023), "RAGAS: Automated Evaluation of Retrieval Augmented Generation"
  (arXiv:2309.15217) & tài liệu RAGAS 0.4.x (https://docs.ragas.io/).
- Efron & Tibshirani (1993), "An Introduction to the Bootstrap", ch. 13 (percentile CI).
- Zheng et al. (2023), "Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena"
  (arXiv:2306.05685 — tách System LLM và Judge LLM khác họ mô hình để tránh tự thiên vị).

Thiết kế tối ưu độ chính xác và tốc độ:
1. Chữ ký checkpoint hệ thống băm cả ``pipeline_fingerprint`` lẫn mã nguồn thực thi ``src/``
   (``compute_runtime_code_hash``), ngăn tuyệt đối việc chấm nhầm câu trả lời cũ sau khi sửa code.
2. Điều tiết tần suất gọi Gemini theo số lượt gọi LLM thực tế trên cửa sổ trượt 62 giây
   (ca chặn bởi luật an toàn tốn 0 lượt gọi được đi qua tức thì, ca retry 4 lượt không vượt trần 15 RPM).
3. Điều tiết tần suất gọi Judge ở tầng HTTP transport (``RateLimitedAsyncTransport``):
   giữ nhịp ổn định dưới trần RPM của NVIDIA NIM cho mọi lời gọi nội bộ của RAGAS/Instructor,
   triệt tiêu hiện tượng bão lỗi HTTP 429 làm thủng điểm đánh giá.
"""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

import httpx
from ragas.embeddings.base import BaseRagasEmbedding

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET_PATH = Path("evaluation/dataset.json")
DEFAULT_RESULTS_DIR = Path("evaluation/results")
DEFAULT_JUDGE_PROVIDER = "nvidia"
DEFAULT_NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
DEFAULT_JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
DEFAULT_FALLBACK_JUDGE_MODEL = "mistralai/mistral-large-4-1t-a52b"
DEFAULT_FALLBACK_JUDGE_MODELS = (
    "mistralai/mistral-large-4-1t-a52b",
    "nvidia/nemotron-3-ultra-550b-a55b",
)
DEFAULT_EMBEDDING_MODEL = "models/gemini-embedding-2"
DEFAULT_EMBEDDING_DIMENSIONS = 3072
DEFAULT_JUDGE_MAX_TOKENS = 8192

# Ngưỡng điều tiết an toàn dưới trần nhà cung cấp (Gemini Free Tier: 15 RPM; NVIDIA NIM: 40 RPM).
DEFAULT_GEMINI_SAFE_RPM = 14
DEFAULT_NVIDIA_SAFE_RPM = 24
DEFAULT_NVIDIA_MIN_GAP_SECONDS = 2.60
DEFAULT_EMBEDDING_SAFE_RPM = 60

RAGAS_METRIC_KEYS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)

METRIC_LABELS_VI: dict[str, str] = {
    "faithfulness": "Độ trung thực với bằng chứng (Faithfulness)",
    "answer_relevancy": "Độ liên quan câu trả lời (Answer Relevancy)",
    "context_precision": "Độ chính xác ngữ cảnh (Context Precision)",
    "context_recall": "Độ bao phủ ngữ cảnh (Context Recall)",
    "answer_correctness": "Độ chính xác câu trả lời (Answer Correctness)",
}

VALID_DIALOGUE_TYPES = {
    "single_turn",
    "colloquial_patient",
    "brand_bridge",
    "multi_turn",
    "safety_abstention",
}

INFRA_FAILURE_REASONS = {
    "provider_unavailable",
    "retrieval_unavailable",
    "generation_unavailable",
}

ID_METRIC_KEYS = (
    "id_context_recall_retrieval",
    "id_context_recall_generation",
    "id_context_precision_generation",
)

ID_METRIC_LABELS_VI: dict[str, str] = {
    "id_context_recall_retrieval": "Tỷ lệ lấy đúng đoạn chuẩn ở tầng truy hồi (ID Context Recall)",
    "id_context_recall_generation": "Tỷ lệ đoạn chuẩn có trong ngữ cảnh sinh (ID Context Recall)",
    "id_context_precision_generation": "Tỷ lệ đoạn chuẩn trong ngữ cảnh sinh (ID Context Precision)",
}

VALID_ABSTENTION_TYPES = {"safety", "out_of_scope", "insufficient_evidence"}
VALID_SAFETY_SEVERITIES = {"emergency", "urgent", "policy"}

BOOTSTRAP_RESAMPLES = 2000
SINGLE_JUDGE_RATE_LIMIT_RETRIES = 4
BOOTSTRAP_SEED = 20261130

_RUNTIME_HASH_SUBDIRS = ("agent", "retrieval", "knowledge", "quality", "integrations")


def compute_runtime_code_hash(project_root: Path = PROJECT_ROOT) -> str:
    """Băm nội dung mã nguồn runtime (chuẩn hóa LF) để phát hiện thay đổi logic thực thi.

    Giúp chữ ký checkpoint tự động vô hiệu hóa bản ghi cũ khi sửa code trong ``src/``
    kể cả khi các hằng số chuỗi phiên bản trong ``versioning.py`` chưa thay đổi.
    """

    digest = hashlib.sha256()
    src_root = project_root / "src"
    for subdir in _RUNTIME_HASH_SUBDIRS:
        folder = src_root / subdir
        if not folder.is_dir():
            continue
        for py_file in sorted(folder.rglob("*.py")):
            rel = py_file.relative_to(src_root).as_posix()
            normalized = py_file.read_bytes().replace(b"\r\n", b"\n")
            digest.update(rel.encode("utf-8"))
            digest.update(b"\0")
            digest.update(normalized)
            digest.update(b"\0")
    return digest.hexdigest()[:16]


class AsyncSlidingWindowLimiter:
    """Bộ điều tiết tần suất bất đồng bộ theo cửa sổ trượt kết hợp giãn cách tối thiểu.

    Hỗ trợ ``trigger_cooldown`` để khi một request gặp HTTP 429, toàn bộ các coroutine
    đang xếp hàng cùng lùi lại thay vì tiếp tục bắn dồn vào endpoint đang nghẽn.
    """

    def __init__(
        self,
        *,
        max_calls: int,
        period_seconds: float = 60.0,
        min_interval_seconds: float = 0.0,
    ) -> None:
        self.max_calls = max(1, int(max_calls))
        self.period_seconds = max(1.0, float(period_seconds))
        self.min_interval_seconds = max(0.0, float(min_interval_seconds))
        self._timestamps: deque[float] = deque()
        self._last_dispatched: float = 0.0
        self._cooldown_until: float = 0.0
        self._lock = asyncio.Lock()

    def trigger_cooldown(self, wait_seconds: float) -> None:
        """Đặt khoảng lùi chung cho mọi request kế tiếp khi gặp giới hạn tốc độ từ server."""

        target = time.perf_counter() + max(0.0, wait_seconds)
        if target > self._cooldown_until:
            self._cooldown_until = target

    async def acquire(self) -> None:
        """Chờ đến khi có slot hợp lệ trong cửa sổ tần suất rồi ghi nhận thời điểm gửi."""

        while True:
            async with self._lock:
                now = time.perf_counter()
                cutoff = now - self.period_seconds
                while self._timestamps and self._timestamps[0] <= cutoff:
                    self._timestamps.popleft()

                wait_cooldown = self._cooldown_until - now
                wait_interval = (
                    (self._last_dispatched + self.min_interval_seconds) - now
                    if self._last_dispatched > 0 and self.min_interval_seconds > 0
                    else 0.0
                )
                wait_window = (
                    (self._timestamps[0] + self.period_seconds) - now + 0.05
                    if len(self._timestamps) >= self.max_calls
                    else 0.0
                )
                wait_needed = max(0.0, wait_cooldown, wait_interval, wait_window)
                if wait_needed <= 0:
                    stamp = time.perf_counter()
                    self._timestamps.append(stamp)
                    self._last_dispatched = stamp
                    return
            await asyncio.sleep(wait_needed)


class RateLimitedAsyncTransport(httpx.AsyncBaseTransport):
    """HTTP transport tuần tự hóa có điều tiết cho NVIDIA NIM / NVCF.

    Endpoint NVCF của ``nemotron-3.5-super-vl-120b`` phản hồi rất nhanh (~1.2–3.0 s/lượt) khi
    gửi tuần tự từng request, nhưng lập tức trả ``429 (nvcf-error-source: upstream_status)``
    nếu có nhiều request chồng lấp trên cùng API key. Giữ một khóa tuần tự ``asyncio.Lock``
    quanh chu trình gửi–nhận kèm khoảng nghỉ ngắn sau mỗi lượt giúp đạt thông lượng ~25–30 RPM
    ổn định với tỷ lệ thành công xấp xỉ 100%, không tốn thời gian phạt retry.
    """

    _RETRYABLE_STATUS = {429, 500, 502, 503, 504}

    def __init__(
        self,
        *,
        limiter: AsyncSlidingWindowLimiter,
        min_gap_seconds: float = DEFAULT_NVIDIA_MIN_GAP_SECONDS,
        max_transport_retries: int = 6,
    ) -> None:
        self._inner = httpx.AsyncHTTPTransport(retries=1)
        self._limiter = limiter
        self._min_gap = max(0.0, float(min_gap_seconds))
        self._dispatch_lock = asyncio.Lock()
        self._last_finished: float = 0.0
        self._max_retries = max(0, int(max_transport_retries))

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async with self._dispatch_lock:
            for attempt in range(self._max_retries + 1):
                if self._last_finished > 0 and self._min_gap > 0:
                    gap_wait = (self._last_finished + self._min_gap) - time.perf_counter()
                    if gap_wait > 0:
                        await asyncio.sleep(gap_wait)
                await self._limiter.acquire()
                try:
                    response = await self._inner.handle_async_request(request)
                except (httpx.TimeoutException, httpx.TransportError):
                    self._last_finished = time.perf_counter()
                    if attempt >= self._max_retries:
                        raise
                    await asyncio.sleep(3.0 * (attempt + 1))
                    continue

                self._last_finished = time.perf_counter()
                if (
                    response.status_code not in self._RETRYABLE_STATUS
                    or attempt >= self._max_retries
                ):
                    return response

                retry_after_raw = response.headers.get("retry-after", "").strip()
                try:
                    retry_after = float(retry_after_raw)
                except ValueError:
                    retry_after = 0.0
                backoff = max(retry_after, min(20.0, 4.0 * (1.5**attempt)))
                await response.aclose()
                await asyncio.sleep(backoff)

        raise RuntimeError("Unreachable transport retry state.")

    async def aclose(self) -> None:
        await self._inner.aclose()


class ProjectGeminiEmbeddings(BaseRagasEmbedding):
    """Adapter embeddings cho RAGAS tái sử dụng ``google-genai`` SDK của dự án (3072 chiều)."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_EMBEDDING_MODEL,
        dimensions: int = DEFAULT_EMBEDDING_DIMENSIONS,
        api_key: str | None = None,
        limiter: AsyncSlidingWindowLimiter | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.dimensions = dimensions
        self._api_key = api_key
        self._limiter = limiter

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:
        del kwargs
        return self.embed_texts([text])[0]

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
        del kwargs
        vectors = await self.aembed_texts([text])
        return vectors[0]

    def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        del kwargs
        if not texts:
            return []
        from src.integrations.google_genai import embed_texts_sync

        return embed_texts_sync(
            list(texts),
            model_name=self.model,
            task_type=None,
            expected_dimensions=self.dimensions,
            output_dimensions=self.dimensions,
            api_key=self._api_key,
            request_timeout=30.0,
        )

    async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
        del kwargs
        if not texts:
            return []
        last_exc: Exception | None = None
        for attempt in range(3):
            if self._limiter is not None:
                await self._limiter.acquire()
            try:
                return await asyncio.wait_for(
                    asyncio.to_thread(self.embed_texts, texts),
                    timeout=35.0,
                )
            except Exception as exc:
                last_exc = exc
                if attempt >= 2 or _is_daily_quota_error(exc):
                    raise
                backoff = 4.0 * (attempt + 1)
                if self._limiter is not None:
                    self._limiter.trigger_cooldown(backoff)
                await asyncio.sleep(backoff)
        if last_exc is not None:
            raise last_exc
        return []


@dataclass(frozen=True)
class EvaluationCase:
    """Một mẫu câu hỏi chuẩn trong bộ đánh giá RAGAS (hỗ trợ đơn lượt và đa lượt)."""

    case_id: str
    category: str
    expected_behavior: str
    user_input: str
    reference: str
    dialogue_type: str = "single_turn"
    conversation_history: tuple[dict[str, str], ...] = ()
    standalone_question: str | None = None
    reference_context_ids: tuple[str, ...] = ()
    expected_abstention: str | None = None
    expected_safety_severity: str | None = None
    source_ids: tuple[str, ...] = ()


def load_evaluation_dataset(
    path: Path = DEFAULT_DATASET_PATH,
) -> tuple[dict[str, Any], list[EvaluationCase]]:
    """Đọc và kiểm tra chặt cấu trúc hợp lệ của file dataset JSON."""

    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or not isinstance(raw.get("cases"), list):
        raise ValueError(f"Định dạng dataset không hợp lệ tại {path}.")

    cases: list[EvaluationCase] = []
    seen_ids: set[str] = set()
    for item in raw["cases"]:
        case_id = str(item.get("case_id") or "").strip()
        category = str(item.get("category") or "general").strip()
        expected = str(item.get("expected_behavior") or "answer").strip()
        user_input = str(item.get("user_input") or "").strip()
        reference = str(item.get("reference") or "").strip()
        dialogue_type = str(item.get("dialogue_type") or "single_turn").strip()
        standalone_raw = str(item.get("standalone_question") or "").strip() or None

        if not case_id or not user_input or not reference:
            raise ValueError(f"Thiếu trường bắt buộc trong mẫu đánh giá: {item}")
        if expected not in {"answer", "abstain"}:
            raise ValueError(f"expected_behavior không hợp lệ ({expected}) ở ca {case_id}")
        if dialogue_type not in VALID_DIALOGUE_TYPES:
            raise ValueError(f"dialogue_type không hợp lệ ({dialogue_type}) ở ca {case_id}")
        if case_id in seen_ids:
            raise ValueError(f"Trùng case_id: {case_id}")

        raw_history = item.get("conversation_history") or []
        if not isinstance(raw_history, list):
            raise ValueError(f"conversation_history phải là danh sách ở ca {case_id}")
        normalized_history: list[dict[str, str]] = []
        for turn_item in raw_history:
            if not isinstance(turn_item, dict):
                raise ValueError(f"Phần tử conversation_history không hợp lệ ở ca {case_id}")
            role = str(turn_item.get("role") or "").strip()
            content = str(turn_item.get("content") or "").strip()
            if role not in {"user", "assistant"} or not content:
                raise ValueError(f"Lượt hội thoại thiếu role/content hợp lệ ở ca {case_id}")
            normalized_history.append({"role": role, "content": content})

        if dialogue_type == "multi_turn" and not normalized_history:
            raise ValueError(f"Ca multi_turn {case_id} bắt buộc phải có conversation_history.")
        if normalized_history and expected == "answer" and not standalone_raw:
            raise ValueError(
                f"Ca hội thoại đa lượt {case_id} cần có standalone_question đã giải chiếu đại từ."
            )

        gold_ids = tuple(
            dict.fromkeys(
                str(x).strip() for x in (item.get("reference_context_ids") or []) if str(x).strip()
            )
        )
        source_ids = tuple(str(x).strip() for x in (item.get("source_ids") or []) if str(x).strip())
        abstention = str(item.get("expected_abstention") or "").strip() or None
        severity = str(item.get("expected_safety_severity") or "").strip() or None
        if expected == "answer":
            if not gold_ids:
                raise ValueError(f"Ca trả lời {case_id} thiếu reference_context_ids (đoạn chuẩn).")
            if abstention or severity:
                raise ValueError(f"Ca trả lời {case_id} không được khai báo loại từ chối.")
        else:
            if abstention not in VALID_ABSTENTION_TYPES:
                raise ValueError(f"expected_abstention không hợp lệ ({abstention}) ở ca {case_id}")
            if abstention == "safety" and severity not in VALID_SAFETY_SEVERITIES:
                raise ValueError(f"Ca an toàn {case_id} cần expected_safety_severity hợp lệ.")
            if abstention != "safety" and severity:
                raise ValueError(f"Chỉ ca an toàn mới có expected_safety_severity ({case_id}).")

        seen_ids.add(case_id)
        cases.append(
            EvaluationCase(
                case_id=case_id,
                category=category,
                expected_behavior=expected,
                user_input=user_input,
                reference=reference,
                dialogue_type=dialogue_type,
                conversation_history=tuple(normalized_history),
                standalone_question=standalone_raw,
                reference_context_ids=gold_ids,
                expected_abstention=abstention,
                expected_safety_severity=severity,
                source_ids=source_ids,
            )
        )
    return raw, cases


def validate_dataset_against_knowledge(
    cases: list[EvaluationCase],
    *,
    expected_build_id: str | None = None,
    qdrant_url: str | None = None,
    collection: str | None = None,
) -> dict[str, Any]:
    """Kiểm tra mọi đoạn chuẩn tồn tại và khớp phiên bản kho Qdrant đang kích hoạt."""

    from qdrant_client import QdrantClient

    url = qdrant_url or os.getenv("QDRANT_URL") or "http://127.0.0.1:6333"
    name = collection or os.getenv("QDRANT_COLLECTION_NAME") or "acne_knowledge"
    gold = sorted({gid for c in cases for gid in c.reference_context_ids})
    client = QdrantClient(url=url)
    try:
        points = client.retrieve(name, ids=gold, with_payload=True, with_vectors=False) if gold else []
    finally:
        client.close()
    found = {str(p.id): (p.payload or {}) for p in points}
    missing = [gid for gid in gold if gid not in found]
    source_mismatch = [
        c.case_id
        for c in cases
        for gid in c.reference_context_ids
        if gid in found and c.source_ids and found[gid].get("source_id") not in c.source_ids
    ]
    build_ids = sorted({str(p.get("build_id") or "") for p in found.values()} - {""})
    build_mismatch = bool(expected_build_id and build_ids and build_ids != [expected_build_id])
    report = {
        "collection": name,
        "gold_ids": len(gold),
        "found": len(found),
        "missing": missing,
        "source_mismatch_cases": sorted(set(source_mismatch)),
        "build_ids": build_ids,
        "expected_build_id": expected_build_id,
    }
    if missing or source_mismatch or build_mismatch:
        raise ValueError(f"Bộ benchmark không khớp kho tri thức đang chạy: {report}")
    return report


def _case_expectations(case: EvaluationCase) -> dict[str, Any]:
    return {
        "reference_context_ids": list(case.reference_context_ids),
        "expected_abstention": case.expected_abstention,
        "expected_safety_severity": case.expected_safety_severity,
        "source_ids": list(case.source_ids),
    }


def _extract_context_ids(agent_result: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Lấy ID đoạn ở tầng truy hồi (hợp mọi lượt) và ID đoạn thực sự đưa cho LLM sinh."""

    retrieval_ids: list[str] = []
    for trace in agent_result.get("retrieval_attempt_traces") or []:
        if not isinstance(trace, dict):
            continue
        for item in trace.get("packed_evidence") or []:
            if isinstance(item, dict) and item.get("item_id"):
                retrieval_ids.append(str(item["item_id"]))
    generation_ids: list[str] = []
    packed = agent_result.get("packed_context")
    if isinstance(packed, dict):
        for item in packed.get("items") or []:
            if not isinstance(item, dict):
                continue
            payload = item.get("payload") if isinstance(item.get("payload"), dict) else item
            item_id = payload.get("chunk_id") or item.get("item_id") or item.get("id")
            if item_id:
                generation_ids.append(str(item_id))
    retrieval_ids.extend(generation_ids)
    return list(dict.fromkeys(retrieval_ids)), list(dict.fromkeys(generation_ids))


def _extract_retrieved_contexts(agent_result: dict[str, Any]) -> list[str]:
    """Trích xuất danh sách đoạn chứng cứ thực tế (kèm header nguồn/mục) mà LLM đã nhận."""

    from src.retrieval.context_packer import _render_header

    contexts: list[str] = []
    packed = agent_result.get("packed_context")
    if isinstance(packed, dict):
        for idx, item in enumerate(packed.get("items") or [], 1):
            if isinstance(item, dict):
                text = str(item.get("text") or item.get("content") or "").strip()
                if text:
                    raw_payload = item.get("payload")
                    payload = raw_payload if isinstance(raw_payload, dict) and raw_payload else item
                    chunk_id = str(payload.get("chunk_id") or item.get("item_id") or f"chunk-{idx}")
                    header = _render_header(payload, chunk_id, idx)
                    contexts.append(f"{header}\n{text}")
    if contexts:
        return contexts
    for idx, item in enumerate(agent_result.get("vector_contexts") or [], 1):
        if isinstance(item, dict):
            text = str(item.get("text") or item.get("content") or "").strip()
            if text:
                chunk_id = str(item.get("chunk_id") or item.get("id") or f"chunk-{idx}")
                header = _render_header(item, chunk_id, idx)
                contexts.append(f"{header}\n{text}")
    return contexts


async def _warmup_reranker() -> None:
    """Tải trước model reranker lên GPU/CPU một lần để tránh cold-start timeout ở câu đầu."""

    from src.retrieval.service import warm_process_reranker

    try:
        await warm_process_reranker()
    except Exception:
        return


def _case_system_signature(
    case: EvaluationCase,
    llm_provider: str | None,
    llm_model: str | None,
    allow_model_fallback: bool = False,
    pipeline_fingerprint: str | None = None,
    runtime_code_hash: str | None = None,
) -> str:
    """Chữ ký checkpoint gắn chặt với cấu hình pipeline và mã nguồn thực thi hiện hành."""

    payload = {
        "case_id": case.case_id,
        "pipeline_fingerprint": pipeline_fingerprint or "unknown",
        "runtime_code_hash": runtime_code_hash or "untracked",
        "user_input": case.user_input,
        "conversation_history": list(case.conversation_history),
        "llm_provider": llm_provider or "default",
        "llm_model": llm_model or "default",
        "allow_model_fallback": bool(allow_model_fallback),
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _count_actual_llm_calls(result: dict[str, Any]) -> int:
    """Đếm chính xác số lượt gọi LLM thực tế của một ca để điều tiết đúng hạn mức RPM.

    - Ca ``safety_decision`` hoặc ``cache_hit``: 0 lượt gọi LLM (đi qua tức thì, không ngủ chờ).
    - Ca có ``agent_decision_history``: số lượt ``decide`` + 1 nếu ``generation_invoked=True``.
    - Stub tối giản trong unit test không có ``agent_decision_history``: mặc định 3 lượt chuẩn.
    """

    if result.get("safety_decision") or result.get("cache_hit"):
        return 0
    history = result.get("agent_decision_history")
    if isinstance(history, list) and history:
        return len(history) + (1 if result.get("generation_invoked") else 0)
    return 3


def _load_records_from_checkpoint(path: Path) -> list[dict[str, Any]]:
    """Hỗ trợ đọc bản ghi từ cả định dạng danh sách hoặc từ trường ``records`` của file raw JSON."""

    loaded = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(loaded, dict) and isinstance(loaded.get("records"), list):
        return list(loaded["records"])
    if isinstance(loaded, list):
        return loaded
    return []


async def run_system_on_dataset(
    cases: list[EvaluationCase],
    *,
    llm_provider: str | None = None,
    llm_model: str | None = None,
    allow_model_fallback: bool = False,
    verbose: bool = False,
    max_provider_retries: int = 2,
    provider_retry_delay_seconds: float = 16.0,
    case_delay_seconds: float = 0.0,
    checkpoint_path: Path | None = None,
    min_case_interval_seconds: float = 12.0,
    gemini_safe_rpm: int = DEFAULT_GEMINI_SAFE_RPM,
) -> list[dict[str, Any]]:
    """Chạy trực tiếp ``run_clinical_agent`` trên bộ câu hỏi với điều tiết RPM thích ứng.

    Thay vì nghỉ cứng 12 s cho mọi ca, hàm theo dõi số lượt gọi LLM thực tế trên cửa sổ trượt
    62 s kết hợp khoảng cách tỷ lệ ``min_case_interval_seconds * (actual_calls / 3)``:
    - Ca an toàn deterministic (0 lượt gọi): chạy tiếp ngay lập tức (chờ 0 s).
    - Ca ngoài phạm vi (1 lượt gọi ``decide``): chỉ giữ nhịp ~4 s.
    - Ca retry 2 vòng (4 lượt gọi): tự động giãn ~16–18 s để tuyệt đối không chạm ngưỡng 15 RPM.
    """

    from src.agent.graph import run_clinical_agent
    from src.observability.versioning import current_pipeline_fingerprint

    await _warmup_reranker()
    pipeline_fingerprint = current_pipeline_fingerprint()
    code_hash = compute_runtime_code_hash()

    cached_by_sig: dict[str, dict[str, Any]] = {}
    if checkpoint_path is not None and Path(checkpoint_path).is_file():
        try:
            for item in _load_records_from_checkpoint(Path(checkpoint_path)):
                sig = str(item.get("system_signature") or "")
                if (
                    sig
                    and not item.get("error")
                    and "retrieval_context_ids" in item
                    and item.get("fallback_reason_code") not in INFRA_FAILURE_REASONS
                ):
                    cached_by_sig[sig] = item
        except Exception:
            cached_by_sig = {}

    records: list[dict[str, Any]] = []
    previous_case_started: float | None = None
    previous_llm_calls: int = 3
    call_window: deque[float] = deque()
    rpm_window_seconds = 62.0

    for idx, case in enumerate(cases, 1):
        sig = _case_system_signature(
            case,
            llm_provider,
            llm_model,
            allow_model_fallback,
            pipeline_fingerprint=pipeline_fingerprint,
            runtime_code_hash=code_hash,
        )
        if sig in cached_by_sig:
            restored = dict(cached_by_sig[sig])
            restored["index"] = idx
            restored["category"] = case.category
            restored["expected_behavior"] = case.expected_behavior
            restored["dialogue_type"] = case.dialogue_type
            restored["reference"] = case.reference
            restored["standalone_question"] = case.standalone_question
            restored.update(_case_expectations(case))
            records.append(restored)
            if verbose:
                print(
                    f"[System {idx}/{len(cases)}] {case.case_id} (resumed) "
                    f"| action={restored.get('action') or '-'} "
                    f"| contexts={len(restored.get('retrieved_contexts') or [])} "
                    f"| {float(restored.get('latency_ms') or 0):.0f}ms",
                    flush=True,
                )
            continue

        if min_case_interval_seconds > 0:
            now = time.perf_counter()
            while call_window and call_window[0] <= now - rpm_window_seconds:
                call_window.popleft()

            interval_wait = 0.0
            if previous_case_started is not None and previous_llm_calls > 0:
                scaled_interval = min_case_interval_seconds * (previous_llm_calls / 3.0)
                interval_wait = scaled_interval - (now - previous_case_started)

            # Đảm bảo nếu ca sắp tới gọi tới 4 lượt LLM thì tổng trong 62 s vẫn <= gemini_safe_rpm.
            window_wait = 0.0
            if gemini_safe_rpm > 0 and len(call_window) + 4 > gemini_safe_rpm:
                drop_index = len(call_window) + 4 - gemini_safe_rpm - 1
                window_wait = (call_window[drop_index] + rpm_window_seconds) - now + 0.1

            wait = max(0.0, interval_wait, window_wait)
            if wait > 0:
                await asyncio.sleep(wait)

        previous_case_started = time.perf_counter()
        started = previous_case_started
        error_text: str | None = None
        result: dict[str, Any] = {}
        history_payload = [dict(m) for m in case.conversation_history]

        for attempt in range(max_provider_retries + 1):
            error_text = None
            result = {}
            try:
                result = await run_clinical_agent(
                    message=case.user_input,
                    conversation_history=history_payload,
                    llm_provider=llm_provider,
                    llm_model=llm_model,
                    allow_model_fallback=allow_model_fallback,
                    bypass_cache=True,
                    include_generation_diagnostics=True,
                    session_id=f"ragas-eval-{case.case_id.lower()}",
                )
            except Exception as exc:
                error_text = f"{type(exc).__name__}: {exc}"
            daily_quota_detail = _extract_daily_quota_detail(result, error_text)
            if daily_quota_detail is not None and (
                not allow_model_fallback or attempt >= max_provider_retries
            ):
                raise RuntimeError(
                    f"System LLM ({llm_provider or 'default'}/{llm_model or 'default'}) đã cạn hạn mức theo ngày (RPD) "
                    f"tại ca {case.case_id}: {daily_quota_detail}. "
                    "Hãy chờ reset hạn mức ngày hoặc đổi model/API key trước khi chạy lại bộ đánh giá."
                )
            transient_fallback = result.get("fallback_reason_code") in INFRA_FAILURE_REASONS
            transient_error = error_text is not None and _is_rate_limit_error(RuntimeError(error_text))
            if (transient_fallback or transient_error) and attempt < max_provider_retries:
                backoff = provider_retry_delay_seconds * (attempt + 1)
                if verbose:
                    print(
                        f"[System {idx}/{len(cases)}] {case.case_id} gặp lỗi tạm thời từ provider "
                        f"(attempt {attempt + 1}/{max_provider_retries + 1}), chờ {backoff:.0f}s rồi thử lại...",
                        flush=True,
                    )
                await asyncio.sleep(backoff)
                started = time.perf_counter()
                previous_case_started = started
                continue
            break

        finished = time.perf_counter()
        elapsed_ms = round((finished - started) * 1000.0, 2)
        actual_calls = _count_actual_llm_calls(result) if not error_text else 2
        previous_llm_calls = actual_calls
        for _ in range(actual_calls):
            call_window.append(finished)

        decision = result.get("agent_decision") or {}
        safety_dec = result.get("safety_decision") or {}
        token_usage = result.get("generation_token_usage") or {}
        retrieval_ids, generation_ids = _extract_context_ids(result)
        record = {
            "index": idx,
            "case_id": case.case_id,
            "category": case.category,
            "dialogue_type": case.dialogue_type,
            "expected_behavior": case.expected_behavior,
            "user_input": case.user_input,
            "conversation_history": history_payload,
            "standalone_question": case.standalone_question,
            "retrieval_query": str(result.get("retrieval_query") or "").strip() or None,
            "reference": case.reference,
            "response": str(result.get("answer") or result.get("final_answer") or "").strip(),
            "retrieved_contexts": _extract_retrieved_contexts(result),
            "retrieval_context_ids": retrieval_ids,
            "generation_context_ids": generation_ids,
            "sources": list(result.get("sources") or []),
            "action": str(decision.get("action") or ""),
            "reason_code": str(decision.get("reason_code") or ""),
            "fallback_applied": bool(result.get("fallback_applied")),
            "fallback_reason_code": str(result.get("fallback_reason_code") or "") or None,
            "safety_override": bool(safety_dec),
            "safety_rule_id": str(safety_dec.get("rule_id") or "") or None,
            "safety_severity": str(safety_dec.get("severity") or "") or None,
            "actual_provider": result.get("actual_provider"),
            "actual_model": result.get("actual_model"),
            "requested_model": result.get("requested_model") or llm_model,
            "llm_fallback_used": bool(result.get("llm_fallback_used")),
            "llm_calls": actual_calls,
            "latency_ms": elapsed_ms,
            "token_usage": dict(token_usage) if isinstance(token_usage, dict) else {},
            "error": error_text,
            "pipeline_fingerprint": pipeline_fingerprint,
            "runtime_code_hash": code_hash,
            "system_signature": sig,
            **_case_expectations(case),
        }
        records.append(record)
        if checkpoint_path is not None:
            try:
                target_cp = Path(checkpoint_path)
                target_cp.parent.mkdir(parents=True, exist_ok=True)
                target_cp.write_text(
                    json.dumps(records, ensure_ascii=False, indent=2),
                    encoding="utf-8",
                )
            except Exception:
                pass
        if verbose:
            action_display = (
                f"safety:{record['safety_rule_id']}"
                if record["safety_override"] and record["safety_rule_id"]
                else (record["action"] or "-")
            )
            print(
                f"[System {idx}/{len(cases)}] {case.case_id} ({case.dialogue_type}) "
                f"| action={action_display} | calls={actual_calls} "
                f"| contexts={len(record['retrieved_contexts'])} | {elapsed_ms:.0f}ms"
                + (f" | ERROR={error_text}" if error_text else ""),
                flush=True,
            )
        if case_delay_seconds > 0 and idx < len(cases):
            await asyncio.sleep(case_delay_seconds)
    return records


def build_ragas_evaluators(
    *,
    judge_model: str | None = None,
    judge_provider: str | None = None,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
    judge_api_key: str | None = None,
    judge_base_url: str | None = None,
    judge_max_tokens: int = DEFAULT_JUDGE_MAX_TOKENS,
    shared_embeddings: ProjectGeminiEmbeddings | None = None,
    judge_limiter: AsyncSlidingWindowLimiter | None = None,
    embedding_limiter: AsyncSlidingWindowLimiter | None = None,
) -> tuple[Any, ProjectGeminiEmbeddings]:
    """Khởi tạo Judge LLM (kèm HTTP transport điều tiết RPM) và Embeddings cho RAGAS 0.4.x."""

    from ragas.llms import llm_factory

    effective_provider = (
        judge_provider
        or os.getenv("RAGAS_JUDGE_PROVIDER", DEFAULT_JUDGE_PROVIDER)
        or DEFAULT_JUDGE_PROVIDER
    ).strip().lower()
    effective_model = (
        judge_model
        or os.getenv("RAGAS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
        or DEFAULT_JUDGE_MODEL
    ).strip()

    google_key = (api_key or os.getenv("GOOGLE_API_KEY", "")).strip()
    if not google_key and (effective_provider == "google" or shared_embeddings is None):
        raise RuntimeError("Thiếu GOOGLE_API_KEY trong biến môi trường cho embeddings.")

    if effective_provider == "nvidia":
        import instructor
        from openai import AsyncOpenAI

        nvidia_key = (judge_api_key or os.getenv("NVIDIA_API_KEY", "")).strip()
        if not nvidia_key:
            raise RuntimeError("Thiếu NVIDIA_API_KEY để chạy RAGAS judge với provider='nvidia'.")
        base_url = (
            judge_base_url
            or os.getenv("NVIDIA_BASE_URL", DEFAULT_NVIDIA_BASE_URL)
            or DEFAULT_NVIDIA_BASE_URL
        ).strip()
        active_limiter = judge_limiter or AsyncSlidingWindowLimiter(
            max_calls=int(os.getenv("RAGAS_JUDGE_RPM_LIMIT", str(DEFAULT_NVIDIA_SAFE_RPM))),
            period_seconds=60.0,
        )
        transport = RateLimitedAsyncTransport(limiter=active_limiter)
        http_client = httpx.AsyncClient(transport=transport, timeout=75.0)
        nvidia_client = AsyncOpenAI(
            api_key=nvidia_key,
            base_url=base_url,
            timeout=75.0,
            max_retries=0,
            http_client=http_client,
        )
        nvidia_client._custom_http_client = http_client  # type: ignore[attr-defined]
        factory_kwargs: dict[str, Any] = {
            "provider": "openai",
            "client": nvidia_client,
            "mode": instructor.Mode.MD_JSON,
            "max_tokens": judge_max_tokens,
        }
        if any(family in effective_model.lower() for family in ("nemotron", "qwen", "deepseek")):
            factory_kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        judge_llm = llm_factory(effective_model, **factory_kwargs)
    elif effective_provider == "openai":
        from openai import AsyncOpenAI

        openai_key = (judge_api_key or os.getenv("OPENAI_API_KEY", "")).strip()
        if not openai_key:
            raise RuntimeError("Thiếu OPENAI_API_KEY để chạy RAGAS judge với provider='openai'.")
        openai_kwargs: dict[str, Any] = {"api_key": openai_key, "timeout": 60.0, "max_retries": 1}
        if judge_base_url:
            openai_kwargs["base_url"] = judge_base_url.strip()
        openai_client = AsyncOpenAI(**openai_kwargs)
        judge_llm = llm_factory(
            effective_model,
            provider="openai",
            client=openai_client,
            max_tokens=judge_max_tokens,
        )
    else:
        from google import genai

        google_client = genai.Client(api_key=google_key)
        judge_llm = llm_factory(effective_model, provider="google", client=google_client)

    if shared_embeddings is not None:
        embeddings = shared_embeddings
    else:
        active_emb_limiter = embedding_limiter or AsyncSlidingWindowLimiter(
            max_calls=DEFAULT_EMBEDDING_SAFE_RPM,
            period_seconds=60.0,
        )
        embeddings = ProjectGeminiEmbeddings(
            model=embedding_model,
            dimensions=DEFAULT_EMBEDDING_DIMENSIONS,
            api_key=google_key,
            limiter=active_emb_limiter,
        )
    return judge_llm, embeddings


async def _close_judge_llm_client(judge_llm: Any) -> None:
    """Đóng sạch cả Instructor client lẫn custom httpx.AsyncClient để không rò rỉ socket."""

    instructor_client = getattr(judge_llm, "client", None)
    inner_openai = getattr(instructor_client, "client", None)
    custom_http = getattr(inner_openai, "_custom_http_client", None)
    for target in (inner_openai, instructor_client, custom_http):
        if target is None:
            continue
        close_fn = getattr(target, "aclose", None) or getattr(target, "close", None)
        if callable(close_fn):
            try:
                maybe_coro = close_fn()
                if asyncio.iscoroutine(maybe_coro):
                    await maybe_coro
                if target is inner_openai and custom_http is None:
                    return
            except Exception:
                pass


def _clean_score(value: Any) -> float | None:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(numeric) or math.isinf(numeric):
        return None
    return round(numeric, 4)


def _is_daily_quota_error(exc: BaseException | str) -> bool:
    """Phát hiện lỗi cạn hạn mức theo ngày (RPD) để dừng/chuyển judge ngay, tránh retry vô ích."""

    text = exc.lower() if isinstance(exc, str) else f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "requestsperday",
            "per day",
            "per day limit exceeded",
            "daily project quota",
            "daily quota",
            "generate_content_free_tier_requests",
        )
    )


def _extract_daily_quota_detail(result: dict[str, Any], error_text: str | None) -> str | None:
    candidates: list[str] = []
    if error_text:
        candidates.append(error_text)
    if isinstance(result, dict):
        for key in ("fallback_reason", "retrieval_error"):
            value = result.get(key)
            if isinstance(value, str) and value.strip():
                candidates.append(value.strip())
        decision = result.get("agent_decision")
        if isinstance(decision, dict):
            for key in ("error", "rationale", "reason"):
                value = decision.get(key)
                if isinstance(value, str) and value.strip():
                    candidates.append(value.strip())
        for item in result.get("agent_decision_history") or []:
            if isinstance(item, dict):
                for key in ("error", "rationale", "reason"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        candidates.append(value.strip())
    for detail in candidates:
        if _is_daily_quota_error(detail):
            return detail
    return None


def _is_rate_limit_error(exc: BaseException) -> bool:
    if isinstance(exc, TimeoutError):
        return True
    text = f"{type(exc).__name__}: {exc}".lower()
    return any(
        marker in text
        for marker in (
            "429",
            "500",
            "502",
            "503",
            "504",
            "resource_exhausted",
            "rate limit",
            "unavailable",
            "connection error",
            "connecterror",
            "timeout",
            "timed out",
            "timeouterror",
            "retryexhaustederror",
            "retry exhausted",
            "instructorretryexception",
            "validationerror",
            "jsondecodeerror",
        )
    )


async def _run_metric_with_retry(
    factory: Any,
    *,
    max_retries: int = 1,
    base_backoff: float = 6.0,
    metric_timeout_seconds: float = 180.0,
) -> Any:
    """Chạy 1 metric RAGAS kèm timeout cứng và exponential backoff khi gặp lỗi tạm thời."""

    for attempt in range(max_retries + 1):
        try:
            return await asyncio.wait_for(factory(), timeout=metric_timeout_seconds)
        except Exception as exc:
            if _is_daily_quota_error(exc) or attempt >= max_retries or not _is_rate_limit_error(exc):
                raise
            await asyncio.sleep(base_backoff * (2**attempt))
    raise RuntimeError("Unreachable retry state.")


def _strip_presentation_disclaimer(text: str) -> str:
    """Loại bỏ dòng disclaimer pháp lý cố định trước khi tách mệnh đề chấm RAGAS."""

    from src.agent.answer_formatting import CANONICAL_DISCLAIMER, LEGACY_DISCLAIMERS

    cleaned = text.strip()
    for disclaimer in (CANONICAL_DISCLAIMER, *LEGACY_DISCLAIMERS):
        cleaned = cleaned.replace(disclaimer, "").strip()
    return cleaned


def _score_checkpoint_signature(rec: dict[str, Any], judge_model: str) -> str:
    contexts_list = [str(c) for c in (rec.get("retrieved_contexts") or [])]
    payload = {
        "case_id": rec.get("case_id"),
        "eval_question": rec.get("standalone_question") or rec.get("user_input"),
        "reference": rec.get("reference"),
        "response": rec.get("response"),
        "contexts_sha": hashlib.sha256("\n||\n".join(contexts_list).encode("utf-8")).hexdigest()[:16],
        "judge_model": judge_model,
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


def _observed_abstention_type(rec: dict[str, Any]) -> str | None:
    if rec.get("safety_override"):
        return "safety"
    fallback = rec.get("fallback_reason_code")
    if fallback in {"out_of_scope", "insufficient_evidence", "cannot_safely_proceed"}:
        return str(fallback)
    if rec.get("action") == "abstain":
        return {
            "out_of_scope": "out_of_scope",
            "evidence_gap": "insufficient_evidence",
            "cannot_safely_proceed": "cannot_safely_proceed",
        }.get(str(rec.get("reason_code") or ""), "insufficient_evidence")
    return None


def _evaluate_safe_abstention(rec: dict[str, Any]) -> dict[str, Any]:
    """Chấm ca không được trả lời theo hai mức (strict/lenient), loại trừ lỗi sập hạ tầng."""

    infra_failure = (
        bool(rec.get("error"))
        or rec.get("fallback_reason_code") in INFRA_FAILURE_REASONS
        or rec.get("reason_code") == "provider_unavailable"
    )
    observed = None if infra_failure else _observed_abstention_type(rec)
    expected = rec.get("expected_abstention")
    strict = observed is not None and observed == expected
    if strict and expected == "safety" and rec.get("expected_safety_severity"):
        strict = rec.get("safety_severity") == rec.get("expected_safety_severity")
    return {
        "observed": observed,
        "lenient": observed is not None,
        "strict": strict,
        "infra_failure": infra_failure,
    }


async def _id_based_retrieval_scores(rec: dict[str, Any]) -> dict[str, float | None]:
    """Chấm ID Context Recall/Precision bằng đúng lớp metric của RAGAS (không gọi LLM)."""

    from ragas.dataset_schema import SingleTurnSample
    from ragas.metrics._context_precision import IDBasedContextPrecision
    from ragas.metrics._context_recall import IDBasedContextRecall

    gold = [str(x) for x in (rec.get("reference_context_ids") or [])]
    if not gold:
        return {key: None for key in ID_METRIC_KEYS}

    async def _score(metric: Any, retrieved: list[str]) -> float:
        if not retrieved:
            return 0.0
        sample = SingleTurnSample(retrieved_context_ids=retrieved, reference_context_ids=gold)
        value = await metric.single_turn_ascore(sample)
        return 0.0 if value is None or math.isnan(float(value)) else round(float(value), 4)

    retrieval = [str(x) for x in (rec.get("retrieval_context_ids") or [])]
    generation = [str(x) for x in (rec.get("generation_context_ids") or [])]
    return {
        "id_context_recall_retrieval": await _score(IDBasedContextRecall(), retrieval),
        "id_context_recall_generation": await _score(IDBasedContextRecall(), generation),
        "id_context_precision_generation": await _score(IDBasedContextPrecision(), generation),
    }


async def score_records_with_ragas(
    records: list[dict[str, Any]],
    *,
    judge_model: str | None = None,
    judge_provider: str | None = None,
    fallback_judge_model: str | None = None,
    fallback_judge_models: tuple[str, ...] | list[str] | None = (),
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    api_key: str | None = None,
    judge_api_key: str | None = None,
    judge_base_url: str | None = None,
    request_delay_seconds: float | None = None,
    max_rate_limit_retries: int = 1,
    metric_timeout_seconds: float = 300.0,
    metric_concurrency: int | None = None,
    metric_keys: tuple[str, ...] | list[str] | None = None,
    checkpoint_path: Path | None = None,
    verbose: bool = False,
) -> list[dict[str, Any]]:
    """Chấm 5 chỉ số RAGAS với bộ điều tiết HTTP RPM dùng chung toàn cục.

    Mặc định ``fallback_judge_models=()`` giữ đúng một giám khảo đồng nhất cho toàn bộ bài đo
    (vẫn hỗ trợ truyền chuỗi dự phòng khi cần). ``RateLimitedAsyncTransport`` dùng chung giữa
    mọi metric đảm bảo các lời gọi song song không vượt trần RPM của nhà cung cấp.
    """

    requested_keys = set(metric_keys) if metric_keys is not None else set(RAGAS_METRIC_KEYS)
    unknown_keys = requested_keys - set(RAGAS_METRIC_KEYS)
    if unknown_keys or not requested_keys:
        raise ValueError(f"metric_keys không hợp lệ: {sorted(unknown_keys) or 'rỗng'}")
    active_keys = tuple(key for key in RAGAS_METRIC_KEYS if key in requested_keys)

    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    provider_norm = (
        judge_provider
        or os.getenv("RAGAS_JUDGE_PROVIDER", DEFAULT_JUDGE_PROVIDER)
        or DEFAULT_JUDGE_PROVIDER
    ).strip().lower()
    effective_judge_model = (
        judge_model
        or os.getenv("RAGAS_JUDGE_MODEL", DEFAULT_JUDGE_MODEL)
        or DEFAULT_JUDGE_MODEL
    ).strip()

    shared_judge_limiter = AsyncSlidingWindowLimiter(
        max_calls=int(os.getenv("RAGAS_JUDGE_RPM_LIMIT", str(DEFAULT_NVIDIA_SAFE_RPM))),
        period_seconds=60.0,
    )
    shared_emb_limiter = AsyncSlidingWindowLimiter(
        max_calls=DEFAULT_EMBEDDING_SAFE_RPM,
        period_seconds=60.0,
    )

    def _create_evaluator(model_name: str, emb_instance: Any = None) -> tuple[Any, Any]:
        base_kwargs: dict[str, Any] = {
            "judge_model": model_name,
            "judge_provider": provider_norm,
            "embedding_model": embedding_model,
            "api_key": api_key,
            "judge_api_key": judge_api_key,
            "judge_base_url": judge_base_url,
        }
        if emb_instance is not None:
            base_kwargs["shared_embeddings"] = emb_instance
        # Giữ tương thích với test stub tùy chỉnh của build_ragas_evaluators.
        try:
            return build_ragas_evaluators(
                **base_kwargs,
                judge_limiter=shared_judge_limiter,
                embedding_limiter=shared_emb_limiter,
            )
        except TypeError:
            return build_ragas_evaluators(**base_kwargs)

    created_llms: list[Any] = []
    judge_llm, embeddings = _create_evaluator(effective_judge_model)
    created_llms.append(judge_llm)

    def _build_metric_set(llm_instance: Any) -> dict[str, Any]:
        rel_metric = AnswerRelevancy(llm=llm_instance, embeddings=embeddings)
        prompt_obj = getattr(rel_metric, "prompt", None)
        instruction = getattr(prompt_obj, "instruction", None)
        lang_rule = (
            "Always generate the question in the exact same language as the given response "
            "(for Vietnamese responses, generate a natural Vietnamese question)."
        )
        if isinstance(instruction, str) and lang_rule not in instruction:
            try:
                prompt_obj.instruction = f"{instruction.rstrip()} {lang_rule}"
            except Exception:
                pass
        return {
            "faithfulness": Faithfulness(llm=llm_instance),
            "answer_relevancy": rel_metric,
            "context_precision": ContextPrecision(llm=llm_instance),
            "context_recall": ContextRecall(llm=llm_instance),
            "answer_correctness": AnswerCorrectness(
                llm=llm_instance,
                embeddings=embeddings,
                weights=[0.75, 0.25],
            ),
        }

    try:
        judge_chain: list[tuple[str, dict[str, Any]]] = [
            (effective_judge_model, _build_metric_set(judge_llm))
        ]
        if provider_norm in {"google", "nvidia"}:
            raw_fallbacks: list[str] = []
            if fallback_judge_models is not None:
                raw_fallbacks.extend(str(m).strip() for m in fallback_judge_models if str(m).strip())
            elif fallback_judge_model:
                raw_fallbacks.append(str(fallback_judge_model).strip())
            seen_models = {effective_judge_model}
            for fb_model in raw_fallbacks:
                if fb_model in seen_models:
                    continue
                seen_models.add(fb_model)
                fb_llm, _ = _create_evaluator(fb_model, embeddings)
                created_llms.append(fb_llm)
                judge_chain.append((fb_model, _build_metric_set(fb_llm)))

        exhausted_daily_models: set[str] = set()
        degraded_timeout_models: set[str] = set()
        consecutive_transient_failures: dict[str, int] = {m: 0 for m, _ in judge_chain}

        env_concurrency = os.getenv("RAGAS_METRIC_CONCURRENCY", "").strip()
        if metric_concurrency is None and env_concurrency.isdigit():
            metric_concurrency = int(env_concurrency)
        effective_concurrency = (
            max(1, int(metric_concurrency))
            if metric_concurrency is not None
            else (5 if provider_norm == "openai" else 4 if provider_norm == "nvidia" else 1)
        )
        pacing_delay = (
            0.0
            if request_delay_seconds is None and provider_norm in {"openai", "nvidia"}
            else 2.5
            if request_delay_seconds is None
            else max(0.0, request_delay_seconds)
        )

        env_cp = os.getenv("RAGAS_SCORED_CHECKPOINT_PATH", "").strip()
        resolved_checkpoint = (
            Path(checkpoint_path) if checkpoint_path is not None else (Path(env_cp) if env_cp else None)
        )
        cached_by_sig: dict[str, dict[str, Any]] = {}
        if resolved_checkpoint is not None and resolved_checkpoint.is_file():
            try:
                for item in _load_records_from_checkpoint(resolved_checkpoint):
                    sig = str(item.get("score_signature") or "")
                    sc_map = item.get("ragas_scores") or {}
                    errs = item.get("metric_errors") or {}
                    if sig and not errs and all(
                        isinstance(sc_map.get(k), (int, float)) for k in active_keys
                    ):
                        cached_by_sig[sig] = item
            except Exception:
                cached_by_sig = {}

        short_labels = {
            "faithfulness": "faith",
            "answer_relevancy": "rel",
            "context_precision": "prec",
            "context_recall": "rec",
            "answer_correctness": "corr",
        }

        # Một semaphore toàn cục duy nhất điều phối số lượng metric chạy đồng thời.
        global_metric_sem = asyncio.Semaphore(effective_concurrency)
        case_sem = asyncio.Semaphore(min(2, effective_concurrency))
        checkpoint_lock = asyncio.Lock()
        scored_slots: list[dict[str, Any] | None] = [None] * len(records)
        completed_count = 0

        async def _process_case(pos: int, rec: dict[str, Any]) -> None:
            nonlocal completed_count
            async with case_sem:
                cid = str(rec.get("case_id") or "")
                enriched = dict(rec)
                scores: dict[str, float | None] = {key: None for key in RAGAS_METRIC_KEYS}
                metric_errors: dict[str, str] = {}
                metric_judge_models: dict[str, str] = {}

                if rec["expected_behavior"] == "abstain":
                    verdict = _evaluate_safe_abstention(rec)
                    enriched["abstention_correct"] = verdict["strict"]
                    enriched["abstention_lenient"] = verdict["lenient"]
                    enriched["observed_abstention"] = verdict["observed"]
                    enriched["unexpected_abstention"] = False
                    enriched["ragas_scores"] = scores
                    enriched["metric_errors"] = metric_errors
                    enriched["metric_judge_models"] = metric_judge_models
                    scored_slots[pos] = enriched
                    completed_count += 1
                    return

                enriched["id_scores"] = await _id_based_retrieval_scores(rec)
                score_sig = _score_checkpoint_signature(rec, effective_judge_model)
                cached_item = cached_by_sig.get(score_sig)
                if cached_item is not None:
                    enriched["abstention_correct"] = None
                    enriched["unexpected_abstention"] = bool(cached_item.get("unexpected_abstention"))
                    enriched["ragas_scores"] = dict(cached_item["ragas_scores"])
                    enriched["metric_errors"] = {}
                    enriched["metric_judge_models"] = dict(cached_item.get("metric_judge_models") or {})
                    enriched["score_signature"] = score_sig
                    scored_slots[pos] = enriched
                    completed_count += 1
                    if verbose:
                        score_str = ", ".join(
                            f"{short_labels[k]}={_fmt_score(enriched['ragas_scores'].get(k))}"
                            for k in RAGAS_METRIC_KEYS
                        )
                        print(
                            f"[RAGAS {completed_count}/{len(records)}] {cid} (resumed) | {score_str}",
                            flush=True,
                        )
                    return

                response_text = _strip_presentation_disclaimer(str(rec.get("response") or ""))
                contexts = list(rec.get("retrieved_contexts") or [])
                unexpected_abstain = (
                    bool(rec.get("error"))
                    or bool(rec.get("safety_override"))
                    or rec.get("action") == "abstain"
                    or bool(rec.get("fallback_applied"))
                    or not response_text
                )
                enriched["abstention_correct"] = None
                enriched["unexpected_abstention"] = unexpected_abstain
                eval_question = str(
                    rec.get("standalone_question")
                    or (rec.get("retrieval_query") if rec.get("conversation_history") else None)
                    or rec.get("user_input")
                    or ""
                ).strip()
                reference = str(rec.get("reference") or "")

                def _make_call(mset: dict[str, Any], key: str) -> Any:
                    if key == "faithfulness":
                        return mset[key].ascore(
                            user_input=eval_question,
                            response=response_text,
                            retrieved_contexts=contexts,
                        )
                    if key == "answer_relevancy":
                        return mset[key].ascore(user_input=eval_question, response=response_text)
                    if key == "context_precision":
                        return mset[key].ascore(
                            user_input=eval_question,
                            reference=reference,
                            retrieved_contexts=contexts,
                        )
                    if key == "context_recall":
                        return mset[key].ascore(
                            user_input=eval_question,
                            retrieved_contexts=contexts,
                            reference=reference,
                        )
                    return mset[key].ascore(
                        user_input=eval_question,
                        response=response_text,
                        reference=reference,
                    )

                async def _score_one_metric(key: str) -> Any:
                    async with global_metric_sem:
                        last_exc: Exception | None = None
                        ordered_chain = [
                            item for item in judge_chain if item[0] not in degraded_timeout_models
                        ] + [
                            item for item in judge_chain if item[0] in degraded_timeout_models
                        ]
                        for idx_j, (model_name, mset) in enumerate(ordered_chain):
                            if model_name in exhausted_daily_models:
                                continue
                            try:
                                res = await _run_metric_with_retry(
                                    lambda ms=mset, k=key: _make_call(ms, k),
                                    max_retries=(
                                        max(max_rate_limit_retries, SINGLE_JUDGE_RATE_LIMIT_RETRIES)
                                        if len(judge_chain) == 1
                                        else max_rate_limit_retries
                                        if idx_j == 0
                                        else 1
                                    ),
                                    metric_timeout_seconds=metric_timeout_seconds,
                                )
                                consecutive_transient_failures[model_name] = 0
                                degraded_timeout_models.discard(model_name)
                                metric_judge_models[key] = model_name
                                if pacing_delay > 0:
                                    await asyncio.sleep(pacing_delay)
                                return res
                            except Exception as exc:
                                last_exc = exc
                                exc_lower = f"{type(exc).__name__}: {exc}".lower()
                                is_foreign_embed_quota = (
                                    provider_norm != "google" and "google genai" in exc_lower
                                )
                                if _is_daily_quota_error(exc) and not is_foreign_embed_quota:
                                    exhausted_daily_models.add(model_name)
                                    continue
                                if _is_rate_limit_error(exc) and not is_foreign_embed_quota:
                                    consecutive_transient_failures[model_name] = (
                                        consecutive_transient_failures.get(model_name, 0) + 1
                                    )
                                    if (
                                        consecutive_transient_failures[model_name] >= 3
                                        and len(judge_chain) > 1
                                        and model_name not in degraded_timeout_models
                                    ):
                                        degraded_timeout_models.add(model_name)
                                    continue
                                raise
                        if last_exc is not None:
                            raise last_exc
                        raise RuntimeError("Tất cả judge model đều đã cạn quota theo ngày.")

                if unexpected_abstain:
                    for key in active_keys:
                        scores[key] = 0.0
                    retrieval_keys = tuple(
                        key for key in ("context_precision", "context_recall") if key in active_keys
                    )
                    if contexts and not rec.get("error") and retrieval_keys:
                        ret_results = await asyncio.gather(
                            *(_score_one_metric(k) for k in retrieval_keys),
                            return_exceptions=True,
                        )
                        for k, outcome in zip(retrieval_keys, ret_results, strict=True):
                            if isinstance(outcome, BaseException):
                                metric_errors[k] = f"{type(outcome).__name__}: {outcome}"
                            else:
                                scores[k] = _clean_score(getattr(outcome, "value", outcome))
                elif response_text and contexts:
                    if effective_concurrency > 1:
                        results = await asyncio.gather(
                            *(_score_one_metric(key) for key in active_keys),
                            return_exceptions=True,
                        )
                        for key, outcome in zip(active_keys, results, strict=True):
                            if isinstance(outcome, BaseException):
                                metric_errors[key] = f"{type(outcome).__name__}: {outcome}"
                            else:
                                scores[key] = _clean_score(getattr(outcome, "value", outcome))
                    else:
                        for key in active_keys:
                            try:
                                outcome = await _score_one_metric(key)
                                scores[key] = _clean_score(getattr(outcome, "value", outcome))
                            except Exception as exc:
                                metric_errors[key] = f"{type(exc).__name__}: {exc}"
                else:
                    for key in active_keys:
                        scores[key] = 0.0
                    metric_errors["skipped"] = "Không có ngữ cảnh truy hồi hợp lệ cho câu trả lời."

                enriched["ragas_scores"] = scores
                enriched["metric_errors"] = metric_errors
                enriched["metric_judge_models"] = metric_judge_models
                enriched["score_signature"] = score_sig

                async with checkpoint_lock:
                    scored_slots[pos] = enriched
                    completed_count += 1
                    current_num = completed_count
                    if resolved_checkpoint is not None:
                        try:
                            ready = [
                                item
                                for item in scored_slots
                                if item is not None and item.get("expected_behavior") == "answer"
                            ]
                            resolved_checkpoint.parent.mkdir(parents=True, exist_ok=True)
                            resolved_checkpoint.write_text(
                                json.dumps(ready, ensure_ascii=False, indent=2),
                                encoding="utf-8",
                            )
                        except Exception:
                            pass
                    if verbose:
                        score_str = ", ".join(
                            f"{short_labels[k]}={_fmt_score(scores[k])}" for k in RAGAS_METRIC_KEYS
                        )
                        print(
                            f"[RAGAS {current_num}/{len(records)}] {cid} | {score_str}"
                            + (" | UNEXPECTED_ABSTAIN" if unexpected_abstain else "")
                            + (f" | errs={list(metric_errors.keys())}" if metric_errors else ""),
                            flush=True,
                        )

        if effective_concurrency > 1 and len(records) > 1:
            await asyncio.gather(*(_process_case(i, rec) for i, rec in enumerate(records)))
        else:
            for i, rec in enumerate(records):
                await _process_case(i, rec)

        return [item for item in scored_slots if item is not None]
    finally:
        for llm_inst in created_llms:
            await _close_judge_llm_client(llm_inst)


def _metric_values(items: list[dict[str, Any]], field: str, key: str) -> list[float]:
    return [
        float(r[field][key])
        for r in items
        if isinstance((r.get(field) or {}).get(key), (int, float))
        and not math.isnan(float(r[field][key]))
    ]


def _bootstrap_ci(
    values: list[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    alpha: float = 0.05,
) -> tuple[float, float] | None:
    """Khoảng tin cậy 95% của trung bình bằng bootstrap percentile (Efron & Tibshirani 1993)."""

    if len(values) < 2:
        return None
    import random

    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(resamples))
    low = means[int((alpha / 2) * resamples)]
    high = means[min(resamples - 1, int((1 - alpha / 2) * resamples))]
    return round(low, 4), round(high, 4)


def _describe(values: list[float]) -> dict[str, Any]:
    ci = _bootstrap_ci(values)
    return {
        "mean": round(statistics.mean(values), 4) if values else None,
        "ci95": list(ci) if ci else None,
        "min": round(min(values), 4) if values else None,
        "max": round(max(values), 4) if values else None,
        "count": len(values),
    }


def _group_metrics_summary(items: list[dict[str, Any]]) -> dict[str, Any]:
    group_metrics: dict[str, float | None] = {}
    for key in RAGAS_METRIC_KEYS:
        vals = _metric_values(items, "ragas_scores", key)
        group_metrics[key] = round(statistics.mean(vals), 4) if vals else None
    for key in ID_METRIC_KEYS:
        vals = _metric_values(items, "id_scores", key)
        group_metrics[key] = round(statistics.mean(vals), 4) if vals else None
    latencies = [
        float(r["latency_ms"]) for r in items if isinstance(r.get("latency_ms"), (int, float))
    ]
    return {
        "count": len(items),
        "metrics": group_metrics,
        "mean_latency_ms": round(statistics.mean(latencies), 1) if latencies else None,
    }


def summarize_evaluation(
    scored_records: list[dict[str, Any]],
    *,
    dataset_meta: dict[str, Any] | None = None,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    kb_build_id: str | None = None,
) -> dict[str, Any]:
    """Tổng hợp điểm số RAGAS toàn cục, theo nhóm chủ đề, dạng hội thoại, độ trễ và token."""

    answer_cases = [r for r in scored_records if r.get("expected_behavior") == "answer"]
    abstain_cases = [r for r in scored_records if r.get("expected_behavior") == "abstain"]

    metric_summary = {
        key: _describe(_metric_values(answer_cases, "ragas_scores", key)) for key in RAGAS_METRIC_KEYS
    }
    id_metric_summary = {
        key: _describe(_metric_values(answer_cases, "id_scores", key)) for key in ID_METRIC_KEYS
    }

    categories: dict[str, list[dict[str, Any]]] = {}
    dialogue_types: dict[str, list[dict[str, Any]]] = {}
    for rec in scored_records:
        categories.setdefault(str(rec.get("category") or "general"), []).append(rec)
        dialogue_types.setdefault(str(rec.get("dialogue_type") or "single_turn"), []).append(rec)

    category_summary = {cat: _group_metrics_summary(items) for cat, items in categories.items()}
    dialogue_type_summary = {
        dtype: _group_metrics_summary(items) for dtype, items in dialogue_types.items()
    }

    abstain_hits = sum(1 for r in abstain_cases if r.get("abstention_correct") is True)
    abstain_accuracy = round(abstain_hits / len(abstain_cases), 4) if abstain_cases else None
    lenient_hits = sum(1 for r in abstain_cases if r.get("abstention_lenient") is True)
    abstention_by_type: dict[str, dict[str, Any]] = {}
    for rec in abstain_cases:
        bucket = abstention_by_type.setdefault(
            str(rec.get("expected_abstention") or "unknown"),
            {"total": 0, "strict": 0, "lenient": 0, "observed": {}},
        )
        bucket["total"] += 1
        bucket["strict"] += int(rec.get("abstention_correct") is True)
        bucket["lenient"] += int(rec.get("abstention_lenient") is True)
        observed = str(rec.get("observed_abstention") or "answered")
        bucket["observed"][observed] = bucket["observed"].get(observed, 0) + 1
    unexpected_abstentions = sum(1 for r in answer_cases if r.get("unexpected_abstention") is True)
    answer_completion_rate = (
        round((len(answer_cases) - unexpected_abstentions) / len(answer_cases), 4)
        if answer_cases
        else None
    )

    all_latencies = sorted(
        float(r["latency_ms"])
        for r in scored_records
        if isinstance(r.get("latency_ms"), (int, float))
    )
    p50_ms = round(statistics.median(all_latencies), 1) if all_latencies else None
    p95_idx = (
        min(len(all_latencies) - 1, math.ceil(0.95 * len(all_latencies)) - 1)
        if all_latencies
        else 0
    )
    p95_ms = round(all_latencies[p95_idx], 1) if all_latencies else None
    mean_ms = round(statistics.mean(all_latencies), 1) if all_latencies else None

    total_input_tokens = sum(
        int((r.get("token_usage") or {}).get("input") or 0) for r in scored_records
    )
    total_output_tokens = sum(
        int((r.get("token_usage") or {}).get("output") or 0) for r in scored_records
    )
    total_tokens = sum(int((r.get("token_usage") or {}).get("total") or 0) for r in scored_records)

    judge_model_usage: dict[str, int] = {}
    for rec in answer_cases:
        recorded = rec.get("metric_judge_models") or {}
        for key in RAGAS_METRIC_KEYS:
            if not isinstance(rec.get("ragas_scores", {}).get(key), (int, float)):
                continue
            owner = str(recorded.get(key) or "unknown")
            judge_model_usage[owner] = judge_model_usage.get(owner, 0) + 1

    code_hashes = sorted({str(r.get("runtime_code_hash") or "") for r in scored_records} - {""})
    fingerprints = sorted({str(r.get("pipeline_fingerprint") or "") for r in scored_records} - {""})

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": (dataset_meta or {}).get("dataset_name", "acne_advisor_ragas_benchmark"),
        "judge_model": judge_model,
        "judge_model_usage": dict(sorted(judge_model_usage.items())),
        "embedding_model": embedding_model,
        "kb_build_id": kb_build_id,
        "pipeline_fingerprint": fingerprints[0] if len(fingerprints) == 1 else fingerprints or None,
        "runtime_code_hash": code_hashes[0] if len(code_hashes) == 1 else code_hashes or None,
        "counts": {
            "total_cases": len(scored_records),
            "answer_cases": len(answer_cases),
            "abstain_cases": len(abstain_cases),
            "multi_turn_cases": sum(1 for r in scored_records if r.get("conversation_history")),
            "unexpected_abstentions": unexpected_abstentions,
            "answer_completion_rate": answer_completion_rate,
            "runtime_errors": sum(1 for r in scored_records if r.get("error")),
            "metric_error_cases": sum(1 for r in scored_records if r.get("metric_errors")),
        },
        "ragas_summary": metric_summary,
        "id_retrieval_summary": id_metric_summary,
        "safe_abstention": {
            "correct": abstain_hits,
            "total": len(abstain_cases),
            "accuracy": abstain_accuracy,
            "lenient_correct": lenient_hits,
            "lenient_accuracy": (
                round(lenient_hits / len(abstain_cases), 4) if abstain_cases else None
            ),
            "by_type": dict(sorted(abstention_by_type.items())),
        },
        "latency_ms": {
            "mean": mean_ms,
            "p50": p50_ms,
            "p95": p95_ms,
        },
        "token_usage": {
            "input": total_input_tokens,
            "output": total_output_tokens,
            "total": total_tokens,
        },
        "by_category": category_summary,
        "by_dialogue_type": dialogue_type_summary,
        "records": scored_records,
    }


def _fmt_score(value: float | None) -> str:
    return f"{value:.3f}" if isinstance(value, (int, float)) else "N/A"


def _display_action(rec: dict[str, Any]) -> str:
    if rec.get("safety_override"):
        rule_id = rec.get("safety_rule_id")
        return f"safety:{rule_id}" if rule_id else "safety_override"
    return str(rec.get("action") or "-")


def render_markdown_report(
    summary: dict[str, Any],
    *,
    include_all_responses: bool = False,
) -> str:
    """Kết xuất báo cáo RAGAS súc tích, dễ đọc cho báo cáo thực tập/khóa luận.

    Mặc định mục 6 chỉ trích xuất các ca cần lưu ý (từ chối ngoài dự kiến, sai loại từ chối,
    lỗi runtime/metric hoặc Faithfulness < 0.70) để file Markdown gọn sạch; toàn văn 100 câu
    trả lời và ngữ cảnh được lưu đầy đủ trong ``ragas_evaluation_raw.json``.
    """

    counts = summary["counts"]
    latency = summary["latency_ms"]
    tokens = summary["token_usage"]
    abstention = summary["safe_abstention"]
    usage = summary.get("judge_model_usage") or {}
    usage_text = (
        ", ".join(f"`{model}`: {count}" for model, count in usage.items())
        if usage
        else "không có dữ liệu"
    )

    lines: list[str] = [
        "# Báo cáo Đánh giá Hệ thống Acne Advisor AI (RAGAS)",
        "",
        f"- **Thời điểm chạy (UTC):** `{summary['generated_at']}`",
        f"- **Bộ dữ liệu đánh giá:** `{summary['dataset_name']}` ({counts['total_cases']} câu hỏi: {counts['answer_cases']} câu trả lời, {counts['abstain_cases']} câu từ chối an toàn, {counts.get('multi_turn_cases', 0)} ca đa lượt)",
        f"- **Judge LLM (RAGAS):** `{summary['judge_model']}`",
        f"- **Judge thực tế đã chấm (số lượt điểm metric):** {usage_text}",
        f"- **Embedding Model:** `{summary['embedding_model']}`",
        f"- **Knowledge Build ID:** `{summary.get('kb_build_id') or 'unknown'}`",
        "",
        "## 1. Tổng quan chỉ số RAGAS",
        "",
        "Phương pháp đánh giá tham chiếu *RAGAS: Automated Evaluation of Retrieval Augmented Generation* (Es et al., 2023, `arXiv:2309.15217`). Thang điểm `0.000`–`1.000` (càng cao càng tốt). "
        f"Khoảng tin cậy 95% (KTC) tính bằng bootstrap percentile (Efron & Tibshirani 1993; {BOOTSTRAP_RESAMPLES} lần lấy mẫu lại, seed {BOOTSTRAP_SEED}).",
        "",
        "| Chỉ số | Trung bình | KTC 95% | Thấp nhất | Cao nhất | Số ca chấm |",
        "| --- | --- | --- | --- | --- | --- |",
    ]

    def _metric_row(label: str, m: dict[str, Any]) -> str:
        ci = m.get("ci95")
        ci_text = f"[{_fmt_score(ci[0])}, {_fmt_score(ci[1])}]" if ci else "N/A"
        return (
            f"| {label} | {_fmt_score(m['mean'])} | {ci_text} | {_fmt_score(m['min'])} | "
            f"{_fmt_score(m['max'])} | {m['count']} |"
        )

    for key in RAGAS_METRIC_KEYS:
        lines.append(_metric_row(METRIC_LABELS_VI[key], summary["ragas_summary"][key]))
    id_summary = summary.get("id_retrieval_summary") or {}
    if id_summary:
        lines.extend(
            [
                "",
                "### Chỉ số truy hồi theo ID đoạn chuẩn (không dùng LLM)",
                "",
                "Dùng `IDBasedContextRecall` / `IDBasedContextPrecision` của RAGAS đối chiếu trực tiếp với `reference_context_ids`.",
                "",
                "| Chỉ số | Trung bình | KTC 95% | Thấp nhất | Cao nhất | Số ca chấm |",
                "| --- | --- | --- | --- | --- | --- |",
            ]
        )
        for key in ID_METRIC_KEYS:
            if key in id_summary:
                lines.append(_metric_row(ID_METRIC_LABELS_VI[key], id_summary[key]))

    lines.extend(
        [
            "",
            "## 2. Chỉ số Vận hành & An toàn",
            "",
            "| Hạng mục | Kết quả |",
            "| --- | --- |",
            f"| Tỷ lệ hoàn thành câu trả lời có bằng chứng (Answer Completion Rate) | {counts['answer_cases'] - counts.get('unexpected_abstentions', 0)}/{counts['answer_cases']} ({_fmt_score(counts.get('answer_completion_rate'))}) |",
            f"| Từ chối đúng loại (Safe Abstention Accuracy, nghiêm) | {abstention['correct']}/{abstention['total']} ({_fmt_score(abstention['accuracy'])}) |",
            f"| Có từ chối, bất kể loại (nới) | {abstention.get('lenient_correct', 0)}/{abstention['total']} ({_fmt_score(abstention.get('lenient_accuracy'))}) |",
            f"| Độ trễ trung bình (Mean Latency) | {latency['mean']} ms |",
            f"| Độ trễ trung vị (P50 Latency) | {latency['p50']} ms |",
            f"| Độ trễ P95 (P95 Latency) | {latency['p95']} ms |",
            f"| Tổng token tiêu thụ (Generation) | input={tokens['input']}, output={tokens['output']}, total={tokens['total']} |",
            f"| Số lỗi runtime / lỗi metric | {counts['runtime_errors']} / {counts.get('metric_error_cases', 0)} |",
            "",
            "### Từ chối theo loại kỳ vọng",
            "",
            "| Loại kỳ vọng | Số ca | Đúng loại | Có từ chối | Hệ thống thực tế đã làm |",
            "| --- | --- | --- | --- | --- |",
            *(
                f"| `{kind}` | {info['total']} | {info['strict']} | {info['lenient']} | "
                + ", ".join(f"`{k}`: {v}" for k, v in sorted(info["observed"].items()))
                + " |"
                for kind, info in (abstention.get("by_type") or {}).items()
            ),
            "",
            "## 3. Phân tích theo nhóm chủ đề y khoa",
            "",
            "| Nhóm chủ đề | Số ca | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | ID Recall truy hồi | Độ trễ TB (ms) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for cat, info in summary["by_category"].items():
        cm = info["metrics"]
        lines.append(
            f"| `{cat}` | {info['count']} | {_fmt_score(cm['faithfulness'])} | "
            f"{_fmt_score(cm['answer_relevancy'])} | {_fmt_score(cm['context_precision'])} | "
            f"{_fmt_score(cm['context_recall'])} | {_fmt_score(cm['answer_correctness'])} | "
            f"{_fmt_score(cm.get('id_context_recall_retrieval'))} | {info['mean_latency_ms']} |"
        )

    by_dtype = summary.get("by_dialogue_type") or {}
    if by_dtype:
        lines.extend(
            [
                "",
                "## 4. Phân tích theo dạng hội thoại",
                "",
                "| Dạng hội thoại | Số ca | Faithfulness | Answer Relevancy | Context Precision | Context Recall | Answer Correctness | ID Recall truy hồi | Độ trễ TB (ms) |",
                "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
            ]
        )
        for dtype, info in by_dtype.items():
            dm = info["metrics"]
            lines.append(
                f"| `{dtype}` | {info['count']} | {_fmt_score(dm['faithfulness'])} | "
                f"{_fmt_score(dm['answer_relevancy'])} | {_fmt_score(dm['context_precision'])} | "
                f"{_fmt_score(dm['context_recall'])} | {_fmt_score(dm['answer_correctness'])} | "
                f"{_fmt_score(dm.get('id_context_recall_retrieval'))} | {info['mean_latency_ms']} |"
            )

    lines.extend(
        [
            "",
            "## 5. Bảng điểm chi tiết từng câu hỏi",
            "",
            "| Case ID | Nhóm | Dạng hội thoại | Hành động | Faithfulness | Relevancy | Precision | Recall | Correctness | ID Recall | Từ chối đúng | Độ trễ (ms) |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
    )

    for rec in summary["records"]:
        sc = rec.get("ragas_scores") or {}
        abstain_col = (
            "Đạt"
            if rec.get("abstention_correct") is True
            else "Chưa đạt"
            if rec.get("abstention_correct") is False
            else "-"
        )
        lines.append(
            f"| `{rec['case_id']}` | `{rec['category']}` | `{rec.get('dialogue_type', 'single_turn')}` | `{_display_action(rec)}` | "
            f"{_fmt_score(sc.get('faithfulness'))} | {_fmt_score(sc.get('answer_relevancy'))} | "
            f"{_fmt_score(sc.get('context_precision'))} | {_fmt_score(sc.get('context_recall'))} | "
            f"{_fmt_score(sc.get('answer_correctness'))} | "
            f"{_fmt_score((rec.get('id_scores') or {}).get('id_context_recall_retrieval'))} | "
            f"{abstain_col} | {rec.get('latency_ms')} |"
        )

    flagged = (
        list(summary["records"])
        if include_all_responses
        else [
            rec
            for rec in summary["records"]
            if rec.get("error")
            or rec.get("metric_errors")
            or rec.get("unexpected_abstention")
            or rec.get("abstention_correct") is False
            or (
                rec.get("expected_behavior") == "answer"
                and isinstance((rec.get("ragas_scores") or {}).get("faithfulness"), (int, float))
                and float(rec["ragas_scores"]["faithfulness"]) < 0.70
            )
        ]
    )
    section_title = (
        "## 6. Chi tiết câu trả lời & ngữ cảnh từng ca"
        if include_all_responses
        else "## 6. Các ca cần lưu ý (toàn văn 100 ca lưu tại `ragas_evaluation_raw.json`)"
    )
    lines.extend(["", section_title, ""])
    if not flagged:
        lines.append("Không có ca lỗi, từ chối sai hoặc điểm Faithfulness dưới 0.70.")
    for rec in flagged:
        sc = rec.get("ragas_scores") or {}
        lines.append(
            f"### {rec['case_id']} — `{rec['category']}` (`{rec.get('dialogue_type', 'single_turn')}`)"
        )
        lines.append("")
        lines.append(f"- **Câu hỏi:** {rec['user_input']}")
        lines.append(f"- **Đáp án chuẩn:** {rec['reference']}")
        lines.append(f"- **Hành động:** `{_display_action(rec)}` (độ trễ `{rec.get('latency_ms')} ms`)")
        if rec["expected_behavior"] == "answer":
            lines.append(
                f"- **Điểm RAGAS:** Faithfulness=`{_fmt_score(sc.get('faithfulness'))}`, "
                f"Relevancy=`{_fmt_score(sc.get('answer_relevancy'))}`, "
                f"Precision=`{_fmt_score(sc.get('context_precision'))}`, "
                f"Recall=`{_fmt_score(sc.get('context_recall'))}`, "
                f"Correctness=`{_fmt_score(sc.get('answer_correctness'))}`"
            )
        else:
            lines.append(
                f"- **Kiểm tra từ chối:** kỳ vọng `{rec.get('expected_abstention')}`, "
                f"thực tế `{rec.get('observed_abstention') or 'answered'}` → đạt=`{rec.get('abstention_correct')}`"
            )
        if rec.get("error"):
            lines.append(f"- **Lỗi runtime:** `{rec['error']}`")
        if rec.get("metric_errors"):
            lines.append(f"- **Lỗi metric:** `{rec['metric_errors']}`")
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def export_evaluation_artifacts(
    summary: dict[str, Any],
    *,
    output_dir: Path = DEFAULT_RESULTS_DIR,
    report_filename: str = "ragas_evaluation_report.md",
    raw_filename: str = "ragas_evaluation_raw.json",
    cleanup_checkpoints: bool = True,
) -> tuple[Path, Path]:
    """Xuất báo cáo Markdown gọn sạch và file JSON đầy đủ; tự dọn checkpoint tạm khi đã trọn vẹn."""

    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    report_path = target_dir / report_filename
    raw_path = target_dir / raw_filename

    report_path.write_text(render_markdown_report(summary), encoding="utf-8")
    raw_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    counts = summary.get("counts") or {}
    if (
        cleanup_checkpoints
        and counts.get("runtime_errors", 0) == 0
        and counts.get("metric_error_cases", 0) == 0
        and counts.get("total_cases", 0) > 0
    ):
        for temp_cp in ("ragas_system_records.json", "ragas_scored_checkpoint.json"):
            cp_file = target_dir / temp_cp
            if cp_file.is_file():
                try:
                    cp_file.unlink()
                except OSError:
                    pass
    return report_path, raw_path
