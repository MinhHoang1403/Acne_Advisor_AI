"""Chấm bản ghi hệ thống: 5 chỉ số RAGAS, chỉ số truy hồi theo ID và độ đúng khi từ chối.

Tham khảo:
- Es et al. (2024), RAGAS (EACL 2024 demo, DOI 10.18653/v1/2024.eacl-demo.16); RAGAS 0.4.x.
- Zheng et al. (2023), arXiv:2306.05685: Judge khác họ mô hình với System LLM (Gemini) để
  tránh tự thiên vị, nên Judge mặc định là NVIDIA NIM Nemotron.

Judge chỉ dùng một model cố định cho cả lần chạy để điểm so sánh được với nhau. Mọi lời gọi đi qua
một HTTP transport giới hạn số lượt song song và RPM, giãn cách lúc gửi và thử lại theo ``retry-after``
khi NVIDIA trả 429/5xx.
"""

from __future__ import annotations

import asyncio
from collections import deque
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from typing import Any

import httpx

RAGAS_METRICS = (
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "answer_correctness",
)
ID_METRICS = ("id_recall_retrieval", "id_recall_generation", "id_precision_generation")

DEFAULT_JUDGE_MODEL = "nvidia/nemotron-3.5-super-vl-120b-a12b"
NVIDIA_BASE_URL = "https://integrate.api.nvidia.com/v1"
JUDGE_RPM = 24
JUDGE_MIN_GAP_SECONDS = 2.6
# Mỗi lượt Judge mất khoảng 8 s nên gửi tuần tự chỉ đạt ~5 RPM, xa trần JUDGE_RPM. Đo 18/12/2026 trên
# Nemotron: 4 lượt song song bị NIM trả 429 liên tục (4/15 ca lỗi chỉ số sau khi đã thử lại), nên giữ 2.
JUDGE_CONCURRENCY = 2
JUDGE_MAX_TOKENS = 8192
EMBEDDING_RPM = 60
# Context Precision gọi Judge tuần tự cho từng đoạn (tối đa 9 đoạn, ``CONTEXT_MAX_ITEMS``), mỗi lượt
# khoảng 8–11 s cộng thời gian xếp hàng dưới trần RPM chung, nên cần dư cho cả chuỗi lượt đó.
METRIC_TIMEOUT_SECONDS = 600.0
# Số lần chấm mỗi chỉ số; điểm của ca là trung vị các lần. Judge NIM không tất định kể cả khi cố định
# seed và temperature 0 (đo 18/12/2026), nên chấm lặp rồi lấy trung vị để một lần chấm lệch không quyết
# định điểm (cùng ý với self-consistency, Wang et al., 2023, arXiv:2203.11171). Đo 8 ca × 3 lần cùng ngày:
# chênh lệch lớn nhất trong một ca là Faithfulness 0,25, Context Precision 1,0, Context Recall 0,5,
# Answer Correctness 0,14, còn Answer Relevancy chỉ 0,02 (đã tự sinh 3 câu hỏi mỗi lần) nên chấm một lần.
JUDGE_REPEATS: dict[str, int] = {
    "faithfulness": 3,
    "answer_relevancy": 1,
    "context_precision": 3,
    "context_recall": 3,
    "answer_correctness": 3,
}
INFRA_FAILURE_REASONS = {"provider_unavailable", "retrieval_unavailable", "generation_unavailable"}


class SlidingWindowLimiter:
    """Giới hạn số lời gọi trong cửa sổ 60 giây cho coroutine bất đồng bộ."""

    def __init__(self, max_calls: int, period_seconds: float = 60.0) -> None:
        self.max_calls = max(1, max_calls)
        self.period = period_seconds
        self._stamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    async def acquire(self) -> None:
        while True:
            async with self._lock:
                now = time.perf_counter()
                while self._stamps and self._stamps[0] <= now - self.period:
                    self._stamps.popleft()
                if len(self._stamps) < self.max_calls:
                    self._stamps.append(now)
                    return
                wait = self._stamps[0] + self.period - now + 0.05
            await asyncio.sleep(wait)


class JudgeTransport(httpx.AsyncBaseTransport):
    """Giới hạn số lượt song song và RPM tới Judge, giãn cách lúc gửi, thử lại khi 429/5xx."""

    _RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, limiter: SlidingWindowLimiter, concurrency: int, max_retries: int = 6) -> None:
        self._inner = httpx.AsyncHTTPTransport(retries=1)
        self._limiter = limiter
        self._slots = asyncio.Semaphore(max(1, concurrency))
        self._max_retries = max_retries
        self._start_lock = asyncio.Lock()
        self._last_started = 0.0

    async def _wait_turn(self) -> None:
        async with self._start_lock:
            gap = self._last_started + JUDGE_MIN_GAP_SECONDS - time.perf_counter()
            if gap > 0:
                await asyncio.sleep(gap)
            await self._limiter.acquire()
            self._last_started = time.perf_counter()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        async with self._slots:
            for attempt in range(self._max_retries + 1):
                await self._wait_turn()
                try:
                    response = await self._inner.handle_async_request(request)
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt >= self._max_retries:
                        raise
                    await asyncio.sleep(3.0 * (attempt + 1))
                    continue
                if response.status_code not in self._RETRYABLE or attempt >= self._max_retries:
                    return response
                try:
                    retry_after = float(response.headers.get("retry-after", "0"))
                except ValueError:
                    retry_after = 0.0
                await response.aclose()
                await asyncio.sleep(max(retry_after, min(20.0, 4.0 * 1.5**attempt)))
        raise RuntimeError("Trạng thái thử lại không hợp lệ.")

    async def aclose(self) -> None:
        await self._inner.aclose()


def build_embeddings() -> Any:
    """Embeddings Gemini (3072 chiều) cho Answer Relevancy và Answer Correctness."""

    from ragas.embeddings.base import BaseRagasEmbedding

    from src.integrations.google_genai import embed_texts_sync

    limiter = SlidingWindowLimiter(EMBEDDING_RPM)
    model = os.getenv("EMBEDDING_MODEL", "models/gemini-embedding-2")
    dims = int(os.getenv("EMBEDDING_DIMENSIONS", "3072"))

    class GeminiEmbeddings(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            return self.embed_texts([text])[0]

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return embed_texts_sync(
                list(texts),
                model_name=model,
                task_type=None,
                expected_dimensions=dims,
                output_dimensions=dims,
                request_timeout=30.0,
            )

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return (await self.aembed_texts([text]))[0]

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            await limiter.acquire()
            return await asyncio.to_thread(self.embed_texts, texts)

    return GeminiEmbeddings()


def build_judge(model: str) -> tuple[Any, httpx.AsyncClient]:
    """Judge LLM qua API tương thích OpenAI của NVIDIA NIM, ép JSON dạng Markdown."""

    import instructor
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu NVIDIA_API_KEY cho Judge RAGAS.")
    http_client = httpx.AsyncClient(
        transport=JudgeTransport(SlidingWindowLimiter(JUDGE_RPM), JUDGE_CONCURRENCY), timeout=75.0
    )
    client = AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("NVIDIA_BASE_URL", NVIDIA_BASE_URL),
        max_retries=0,
        # openai 3.x vẫn nhận httpx.AsyncClient lúc chạy (is_legacy_httpx_async_client) dù khai báo kiểu chỉ ghi httpx2.
        http_client=http_client,  # pyrefly: ignore[bad-argument-type]
    )
    kwargs: dict[str, Any] = {
        "provider": "openai",
        "client": client,
        "mode": instructor.Mode.MD_JSON,
        "max_tokens": JUDGE_MAX_TOKENS,
    }
    if "nemotron" in model.lower():
        # Tắt chế độ suy luận dài để Judge trả JSON gọn, giảm token và lỗi parse.
        kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
    return llm_factory(model, **kwargs), http_client


def build_metrics(judge: Any, embeddings: Any) -> dict[str, Any]:
    """5 chỉ số RAGAS với prompt Judge đã chuyển sang tiếng Việt (``evaluation.metric_prompts``)."""

    from evaluation.metric_prompts import apply_saved_prompts

    metrics = build_metrics_raw(judge, embeddings)
    apply_saved_prompts(metrics)
    return metrics


def build_metrics_raw(judge: Any, embeddings: Any) -> dict[str, Any]:
    """Các chỉ số với prompt gốc tiếng Anh của RAGAS (dùng để dịch prompt hoặc kiểm thử)."""

    from ragas.metrics.collections import (
        AnswerCorrectness,
        AnswerRelevancy,
        ContextPrecision,
        ContextRecall,
        Faithfulness,
    )

    return {
        "faithfulness": Faithfulness(llm=judge),
        "answer_relevancy": AnswerRelevancy(llm=judge, embeddings=embeddings),
        "context_precision": ContextPrecision(llm=judge),
        "context_recall": ContextRecall(llm=judge),
        # Trọng số mặc định của RAGAS: 75% sự kiện, 25% tương đồng ngữ nghĩa.
        "answer_correctness": AnswerCorrectness(llm=judge, embeddings=embeddings, weights=[0.75, 0.25]),
    }


def strip_disclaimer(text: str) -> str:
    """Bỏ dòng miễn trừ cố định để Judge không tách nó thành mệnh đề cần đối chiếu."""

    from src.agent.answer_formatting import CANONICAL_DISCLAIMER, LEGACY_DISCLAIMERS

    for disclaimer in (CANONICAL_DISCLAIMER, *LEGACY_DISCLAIMERS):
        text = text.replace(disclaimer, "")
    return text.strip()


def is_infra_failure(record: dict[str, Any]) -> bool:
    return bool(record.get("error")) or record.get("fallback_reason_code") in INFRA_FAILURE_REASONS


def observed_abstention(record: dict[str, Any]) -> str | None:
    """Loại từ chối hệ thống thực sự đưa ra; ``None`` nghĩa là hệ thống đã trả lời."""

    if is_infra_failure(record):
        return None
    if record.get("safety_rule_id"):
        return "safety"
    codes = {record.get("fallback_reason_code"), record.get("reason_code")}
    if record.get("action") != "abstain" and not record.get("fallback_applied"):
        return None
    if "out_of_scope" in codes:
        return "out_of_scope"
    if "cannot_safely_proceed" in codes:
        return "cannot_safely_proceed"
    return "insufficient_evidence"


def abstention_verdict(record: dict[str, Any]) -> dict[str, Any]:
    """Ca phải từ chối: đúng khi đúng loại (và đúng mức độ với ca an toàn)."""

    observed = observed_abstention(record)
    strict = observed is not None and observed == record.get("expected_abstention")
    if strict and observed == "safety":
        strict = record.get("safety_severity") == record.get("expected_safety_severity")
    return {
        "observed_abstention": observed,
        "abstained": observed is not None,
        "abstention_correct": strict,
        "infra_failure": is_infra_failure(record),
    }


def id_scores(record: dict[str, Any]) -> dict[str, float]:
    """Recall/Precision theo ID đoạn chuẩn, cùng định nghĩa với ``IDBasedContextRecall`` của RAGAS."""

    gold = set(record.get("reference_context_ids") or [])
    retrieval = list(dict.fromkeys(record.get("retrieval_context_ids") or []))
    generation = list(dict.fromkeys(record.get("generation_context_ids") or []))
    return {
        "id_recall_retrieval": round(len(gold & set(retrieval)) / len(gold), 4),
        "id_recall_generation": round(len(gold & set(generation)) / len(gold), 4),
        "id_precision_generation": (
            round(len(gold & set(generation)) / len(generation), 4) if generation else 0.0
        ),
    }


def _clean(value: Any) -> float | None:
    try:
        number = float(getattr(value, "value", value))
    except (TypeError, ValueError):
        return None
    return None if math.isnan(number) or math.isinf(number) else round(number, 4)


async def _score_metric(metric: Any, key: str, record: dict[str, Any], response: str) -> Any:
    question = record["judge_question"]
    contexts = record["retrieved_contexts"]
    # Chỉ số của bộ truy hồi chấm trên tầng truy hồi (bản ghi cũ không có trường này thì giữ cách cũ).
    retrieval_contexts = record.get("retrieval_contexts") or contexts
    reference = record["reference"]
    if key == "faithfulness":
        call = metric.ascore(user_input=question, response=response, retrieved_contexts=contexts)
    elif key == "answer_relevancy":
        call = metric.ascore(user_input=question, response=response)
    elif key in {"context_precision", "context_recall"}:
        call = metric.ascore(
            user_input=question, reference=reference, retrieved_contexts=retrieval_contexts
        )
    else:
        call = metric.ascore(user_input=question, response=response, reference=reference)
    return await asyncio.wait_for(call, timeout=METRIC_TIMEOUT_SECONDS)


def score_signature(record: dict[str, Any], judge_model: str | None) -> str:
    """Chữ ký của đúng những gì Judge nhìn thấy; đổi câu trả lời/ngữ cảnh/Judge/prompt là chấm lại."""

    from evaluation.metric_prompts import PROMPTS_PATH

    payload = {
        key: record.get(key)
        for key in (
            "case_id",
            "judge_question",
            "reference",
            "response",
            "retrieved_contexts",
            "retrieval_contexts",
        )
    }
    payload["judge_model"] = judge_model
    if judge_model is not None:
        payload["judge_repeats"] = JUDGE_REPEATS
        payload["judge_prompts"] = (
            hashlib.sha256(PROMPTS_PATH.read_bytes()).hexdigest()[:16] if PROMPTS_PATH.is_file() else None
        )
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:20]


async def score_records(
    records: list[dict[str, Any]],
    *,
    checkpoint: Path | None = None,
    use_judge: bool = True,
    judge_model: str | None = None,
    concurrency: int = 4,
    max_retries: int = 2,
    verbose: bool = True,
) -> list[dict[str, Any]]:
    """Chấm mọi bản ghi. ``use_judge=False`` chỉ chấm phần tất định (ID, từ chối) để chạy thử.

    Ca phải trả lời nhưng hệ thống từ chối hoặc lỗi nhận 0 ở chỉ số sinh (không loại khỏi mẫu
    số); Context Precision/Recall vẫn được chấm nếu đã có ngữ cảnh truy hồi. Mỗi ca chấm xong
    được ghi vào ``checkpoint``; lần chạy sau chỉ chấm lại ca chưa có hoặc còn lỗi metric.
    """

    model = judge_model or os.getenv("RAGAS_JUDGE_MODEL") or DEFAULT_JUDGE_MODEL
    active_model = model if use_judge else None
    cached: dict[str, dict[str, Any]] = {}
    # Ca chấm dở (còn chỉ số lỗi): lần sau chỉ chấm lại chỉ số lỗi, giữ chỉ số đã đủ số lần chấm.
    partial: dict[str, dict[str, Any]] = {}
    if checkpoint is not None and checkpoint.is_file():
        for item in json.loads(checkpoint.read_text(encoding="utf-8")):
            if item.get("score_signature"):
                (partial if item.get("metric_errors") else cached)[item["score_signature"]] = item
    completed: dict[str, dict[str, Any]] = {}
    write_lock = asyncio.Lock()
    metrics: dict[str, Any] = {}
    http_client: httpx.AsyncClient | None = None
    if use_judge:
        judge, http_client = build_judge(model)
        metrics = build_metrics(judge, build_embeddings())

    semaphore = asyncio.Semaphore(max(1, concurrency))
    done = 0

    async def run_once(key: str, record: dict[str, Any], response: str) -> tuple[float | None, str | None]:
        last_error: str | None = None
        for attempt in range(max_retries + 1):
            async with semaphore:
                try:
                    return _clean(await _score_metric(metrics[key], key, record, response)), None
                except Exception as exc:
                    last_error = f"{type(exc).__name__}: {exc}"[:500]
            if attempt < max_retries:
                await asyncio.sleep(6.0 * 2**attempt)
        return None, last_error

    async def run_metric(
        key: str, record: dict[str, Any], response: str
    ) -> tuple[float | None, list[float | None], str | None]:
        """Chấm ``JUDGE_REPEATS[key]`` lần; thiếu một lần nào thì báo lỗi để lần chạy sau chấm lại."""

        samples: list[float | None] = []
        for _ in range(JUDGE_REPEATS[key]):
            value, error = await run_once(key, record, response)
            if error or value is None:
                return None, samples, error or "Judge không trả điểm."
            samples.append(value)
        return round(statistics.median(samples), 4), samples, None

    async def score_one(record: dict[str, Any]) -> dict[str, Any]:
        nonlocal done
        signature = score_signature(record, active_model)
        if signature in cached:
            done += 1
            if verbose:
                print(f"[score {done}/{len(records)}] {record['case_id']} (checkpoint)", flush=True)
            # Giữ điểm đã chấm (Judge thấy đúng nội dung này) nhưng lấy trường bản ghi từ lần
            # chạy hiện tại, để chữ ký/phiên bản code khớp system_records khi bước report đối chiếu.
            reused = {**cached[signature], **record}
            completed[record["case_id"]] = reused
            return reused
        scored = dict(record)
        scores: dict[str, float | None] = dict.fromkeys(RAGAS_METRICS)
        errors: dict[str, str] = {}
        if record["expected_behavior"] == "abstain":
            scored.update(abstention_verdict(record))
        else:
            scored["id_scores"] = id_scores(record)
            response = strip_disclaimer(record.get("response") or "")
            contexts = record.get("retrieved_contexts") or []
            unexpected = observed_abstention(record) is not None or is_infra_failure(record) or not response
            scored["unexpected_abstention"] = unexpected
            if unexpected:
                scores = dict.fromkeys(RAGAS_METRICS, 0.0)
            keys = (
                [k for k in RAGAS_METRICS if not unexpected or k.startswith("context_")]
                if use_judge and contexts
                else []
            )
            if use_judge and not contexts and not unexpected:
                # Câu trả lời sinh ra mà không có ngữ cảnh thì không chấm được: báo lỗi thay vì bỏ qua.
                errors["retrieved_contexts"] = "Câu trả lời không có ngữ cảnh truy hồi để chấm."
            prior = partial.get(signature) or {}
            prior_scores = prior.get("ragas_scores") or {}
            prior_samples = prior.get("ragas_score_samples") or {}
            reused = {
                k: (prior_scores[k], prior_samples[k], None)
                for k in keys
                if k not in (prior.get("metric_errors") or {})
                and prior_scores.get(k) is not None
                and len(prior_samples.get(k) or []) == JUDGE_REPEATS[k]
            }
            pending_keys = [k for k in keys if k not in reused]
            fresh = await asyncio.gather(*(run_metric(k, record, response) for k in pending_keys))
            results = [reused.get(k) or fresh[pending_keys.index(k)] for k in keys]
            samples: dict[str, list[float | None]] = {}
            for key, (value, values, error) in zip(keys, results, strict=True):
                scores[key] = value
                samples[key] = values
                if error:
                    errors[key] = error
            scored["ragas_score_samples"] = samples
            if not use_judge:
                scores = dict.fromkeys(RAGAS_METRICS)
        scored["ragas_scores"] = scores
        scored["metric_errors"] = errors
        scored["judge_model"] = active_model
        scored["score_signature"] = signature
        done += 1
        if checkpoint is not None:
            async with write_lock:
                completed[record["case_id"]] = scored
                checkpoint.parent.mkdir(parents=True, exist_ok=True)
                # Giữ cả ca cũ chưa duyệt tới, để dừng giữa chừng không làm rơi điểm đã chấm.
                pending = [c for c in (*cached.values(), *partial.values()) if c["case_id"] not in completed]
                checkpoint.write_text(
                    json.dumps([*completed.values(), *pending], ensure_ascii=False, indent=2), encoding="utf-8"
                )
        if verbose:
            shown = " ".join(f"{k[:5]}={v}" for k, v in scores.items() if v is not None)
            print(f"[score {done}/{len(records)}] {record['case_id']} {shown}"
                  + (f" | lỗi={list(errors)}" if errors else ""), flush=True)
        return scored

    try:
        # Tối đa 2 ca song song; transport bên dưới giới hạn số lượt song song và RPM tới Judge.
        case_semaphore = asyncio.Semaphore(2)

        async def guarded(record: dict[str, Any]) -> dict[str, Any]:
            async with case_semaphore:
                return await score_one(record)

        scored_records = list(await asyncio.gather(*(guarded(r) for r in records)))
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True, exist_ok=True)
            checkpoint.write_text(
                json.dumps([*scored_records, *(c for c in (*cached.values(), *partial.values())
                                                if c["case_id"] not in completed)],
                           ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return scored_records
    finally:
        if http_client is not None:
            await http_client.aclose()
