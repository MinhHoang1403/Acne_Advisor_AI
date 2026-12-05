"""Điều phối Dense/BM25/Neo4j Graph, RRF, local reranking và whole-chunk packing.

Data flow của một lần retrieval:
``query -> Dense, BM25 và Graph song song -> RRF -> reranker -> packer -> evidence``.
Project gửi query tới Gemini để nhận Dense vector; Qdrant thực thi cosine search
và BM25 search; Neo4j trả các ``KnowledgeChunk`` khớp điểm neo của câu hỏi; Python
hợp nhất rank và áp resource budget cho context.

Mỗi channel có timeout độc lập. Lỗi của một channel không làm mất evidence đã
nhận từ các channel còn lại; kênh Graph là fail-open. Mọi candidate từ Neo4j đều
ánh xạ 1-1 tới chunk Qdrant đã kích hoạt (EntityCards không vào prompt). Service
không generate answer và không xác minh clinical truth.

Các hệ số của bước sau rerank chưa có nguồn kiểm chứng; chúng được phân loại là
engineering policy và đo bằng ablation trong bộ đánh giá ``evaluation/``
(xem ``docs/METHODS_AND_FORMULAS.md``).

Điểm thường cần chỉnh sửa:
- RRF defaults: các hằng số ``RRF_*`` trong module này.
- Candidate/context/timeout budgets: các biến môi trường đọc trong ``retrieve``.
- Whole-chunk packing: ``src/retrieval/context_packer.py``.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.tools import tool
from pydantic import BaseModel, Field

from src.database.vector_store import QdrantVectorStore, embed_query
from src.quality.safe_fallback import sanitize_fallback_reason
from src.retrieval.context_packer import pack_context, packed_context_to_response_contexts
from src.retrieval.contracts import (
    RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT,
    NormalizedQuery,
    RetrievedCandidate,
    retrieval_architecture_name,
)
from src.retrieval.graph_retriever import (
    GRAPH_RAG_ENABLED_DEFAULT,
    GraphSearchResult,
    Neo4jGraphStore,
)
from src.retrieval.reranker import (
    CandidateReranker,
    CandidateScorer,
    RerankerSettings,
    rerank_candidates,
)
from src.retrieval.rrf import fuse_rerank_with_retrieval_rank, reciprocal_rank_fusion

logger = logging.getLogger(__name__)

RRF_K = 60
RRF_DENSE_WEIGHT = 1.0
RRF_BM25_WEIGHT = 1.0
RRF_GRAPH_WEIGHT = 1.0
# RRF gốc (Cormack et al., SIGIR 2009) cộng 1/(k + rank) với k = 60 và mọi kênh ngang nhau;
# ablation 80 ca cho thấy trọng số graph 0.85 không đổi Recall@Pack nên dùng 1:1:1.

_process_reranker: CandidateScorer | None = None
_process_reranker_settings: RerankerSettings | None = None
_process_reranker_lock = threading.Lock()


@dataclass
class RetrievalResult:
    """Retrieval output có source identity cho Agent và endpoint ``/retrieve``."""

    vector_contexts: list[dict[str, Any]]
    sources: list[str]
    query: str
    metadata: dict[str, Any] = field(default_factory=dict)


class RetrieveEvidenceInput(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=8, ge=1, le=20)
    retained_retrieval_candidates: list[dict[str, Any]] = Field(default_factory=list)
    rerank_query: str | None = Field(default=None, max_length=4000)
    retrieval_attempt: int = Field(default=1, ge=1, le=2)
    question_query: str | None = Field(default=None, max_length=4000)


class EvidenceRetriever:
    """Owner của request-time hybrid retrieval và bounded context packing.

    Instance dùng adapter Qdrant để chạy hai search channel, sau đó trả
    ``RetrievalResult`` có packed evidence và trace. Class không generate answer
    hoặc đánh giá medical truth.
    """

    def __init__(
        self,
        vector_store: QdrantVectorStore | None = None,
        *,
        graph_store: Neo4jGraphStore | None = None,
        graph_enabled: bool | None = None,
        reranker: CandidateScorer | None = None,
        reranker_enabled: bool | None = None,
    ) -> None:
        self._vector_store = vector_store or QdrantVectorStore()
        if graph_enabled is not None:
            resolved_graph_enabled = bool(graph_enabled)
        elif graph_store is not None:
            resolved_graph_enabled = True
        elif vector_store is not None and not isinstance(vector_store, QdrantVectorStore):
            # Giữ unit test offline truyền fake vector_store không bị gọi ra Neo4j thật.
            resolved_graph_enabled = False
        else:
            resolved_graph_enabled = _bool_env("GRAPH_RAG_ENABLED", GRAPH_RAG_ENABLED_DEFAULT)
        self._graph_enabled = resolved_graph_enabled
        self._graph_store = graph_store or (Neo4jGraphStore() if self._graph_enabled else None)

        settings = RerankerSettings.from_env()
        enabled = settings.enabled if reranker_enabled is None else reranker_enabled
        if reranker is not None and reranker_enabled is None:
            enabled = True
        self._reranker_settings = RerankerSettings(
            enabled=enabled,
            model_name=settings.model_name,
            device=settings.device,
            precision=settings.precision,
            batch_size=settings.batch_size,
            timeout_seconds=settings.timeout_seconds,
        )
        self._reranker = reranker

    async def retrieve(
        self,
        query: str,
        top_k: int = 8,
        dense_weight: float = RRF_DENSE_WEIGHT,
        sparse_weight: float = RRF_BM25_WEIGHT,
        graph_weight: float | None = None,
        rrf_k: int = RRF_K,
        retained_retrieval_candidates: Sequence[RetrievedCandidate | dict[str, Any]] | None = None,
        rerank_query: str | None = None,
        retrieval_attempt: int = 1,
        question_query: str | None = None,
        **_: Any,
    ) -> RetrievalResult:
        """Chạy ba kênh độc lập (Dense, BM25, Neo4j Graph), hợp nhất RRF và đóng gói chứng cứ.

        ``top_k`` giới hạn số item context cuối cùng; nó không phải relevance
        threshold. Empty list là kết quả channel hợp lệ, còn exception/timeout
        được ghi nhận là channel failure để có thể trả degraded evidence (fail-open).
        """

        started = time.perf_counter()
        clean_query = " ".join(query.split())
        if not clean_query:
            return RetrievalResult([], [], query, {"status": "empty_query"})

        candidate_limit = _bounded_env("RETRIEVAL_CANDIDATE_LIMIT", 16, 1, 50)
        context_items = min(top_k, _bounded_env("RETRIEVAL_CONTEXT_MAX_ITEMS", 9, 1, 20))
        context_chars = _bounded_env(
            "RETRIEVAL_CONTEXT_MAX_CHARS", RETRIEVAL_CONTEXT_MAX_CHARS_DEFAULT, 512, 20000
        )
        effective_graph_weight = (
            float(graph_weight) if graph_weight is not None else RRF_GRAPH_WEIGHT
        )
        retained_candidates = _load_retained_candidates(
            retained_retrieval_candidates,
            limit=candidate_limit * 2,
        )

        timeout_seconds = _bounded_float_env("RETRIEVAL_TIMEOUT_SECONDS", 20.0, 0.1, 120.0)
        graph_timeout_seconds = _bounded_float_env("GRAPH_RAG_TIMEOUT_SECONDS", 8.0, 0.2, 30.0)
        # Dense, BM25 và Neo4j Graph hoàn toàn độc lập nên chạy đồng thời. Mỗi coroutine
        # được bọc bằng timeout riêng; ``return_exceptions=True`` đảm bảo lỗi một kênh
        # không hủy bỏ chứng cứ hợp lệ từ các kênh còn lại.
        channel_timings: dict[str, float] = {}
        question_warnings: list[str] = []
        question_task = asyncio.create_task(
            self._question_channels(
                question_query,
                clean_query,
                candidate_limit,
                timeout_seconds,
                channel_timings,
                question_warnings,
            )
        )
        dense_task = asyncio.create_task(
            _run_channel_with_timeout(
                self._dense_search(clean_query, candidate_limit),
                timeout_seconds,
                timings=channel_timings,
                name="dense",
            )
        )
        bm25_task = asyncio.create_task(
            _run_channel_with_timeout(
                self._vector_store.search_sparse(clean_query, top_k=candidate_limit),
                timeout_seconds,
                timings=channel_timings,
                name="bm25",
            )
        )
        if self._graph_enabled and self._graph_store is not None:
            from src.knowledge.versioning import resolve_active_knowledge_build_id

            active_kb_id = resolve_active_knowledge_build_id()
            graph_task = asyncio.create_task(
                _run_channel_with_timeout(
                    self._graph_store.search_graph(
                        clean_query,
                        top_k=candidate_limit,
                        kb_version=active_kb_id,
                    ),
                    graph_timeout_seconds,
                    timings=channel_timings,
                    name="graph",
                )
            )
            dense_result, bm25_result, graph_raw_result = await asyncio.gather(
                dense_task,
                bm25_task,
                graph_task,
                return_exceptions=True,
            )
        else:
            dense_result, bm25_result = await asyncio.gather(
                dense_task,
                bm25_task,
                return_exceptions=True,
            )
            graph_raw_result = GraphSearchResult(status="disabled")

        warnings: list[str] = []
        dense_results = _channel_or_warning("dense", dense_result, warnings)
        bm25_results = _channel_or_warning("bm25", bm25_result, warnings)
        question_results = await question_task
        warnings.extend(question_warnings)

        graph_results: list[dict[str, Any]] = []
        graph_status = "disabled"
        graph_elapsed_ms: float | None = None
        graph_anchors: dict[str, Any] = {}
        graph_paths: list[str] = []
        if isinstance(graph_raw_result, BaseException):
            warnings.append(f"graph channel unavailable: {sanitize_fallback_reason(graph_raw_result)}")
            logger.warning(
                "graph retrieval channel unavailable: %s: %s",
                type(graph_raw_result).__name__,
                sanitize_fallback_reason(graph_raw_result),
            )
            graph_status = "degraded"
        elif isinstance(graph_raw_result, GraphSearchResult):
            graph_results = list(graph_raw_result.candidates)
            graph_status = graph_raw_result.status
            graph_elapsed_ms = graph_raw_result.elapsed_ms
            graph_anchors = dict(graph_raw_result.anchors)
            graph_paths = list(graph_raw_result.paths)

        acquisition_failed = (
            not dense_results
            and not bm25_results
            and not graph_results
            and (isinstance(dense_result, BaseException) or isinstance(bm25_result, BaseException))
        )
        retained_recovery = acquisition_failed and bool(retained_candidates)
        if acquisition_failed and not retained_candidates:
            errors = "; ".join(warnings) or "No retrieval channel returned evidence."
            raise RuntimeError(errors)
        if retained_recovery:
            warnings.append(
                "New acquisition was unavailable; retained candidates were reranked and repacked."
            )

        fused = reciprocal_rank_fusion(
            dense_results,
            bm25_results,
            graph_results=graph_results if self._graph_enabled else None,
            dense_weight=dense_weight,
            sparse_weight=sparse_weight,
            graph_weight=effective_graph_weight,
            k=rrf_k,
            extra_results=question_results,
        )
        acquired_candidates = [_to_candidate(item, rank) for rank, item in enumerate(fused, 1)]
        candidates, duplicate_ids = merge_retrieval_candidates(
            retained_candidates,
            acquired_candidates,
            retrieval_attempt=retrieval_attempt,
        )
        base_rerank_query = " ".join((rerank_query or clean_query).split()) or clean_query
        effective_rerank_query = _augment_rerank_query_with_brand_ingredients(
            base_rerank_query,
            graph_paths=graph_paths,
        )
        scorer = self._reranker
        if self._reranker_settings.enabled and scorer is None:
            scorer = _get_process_reranker(self._reranker_settings)
            self._reranker = scorer
        rerank_outcome = await rerank_candidates(
            effective_rerank_query,
            candidates,
            scorer=scorer,
            enabled=self._reranker_settings.enabled,
            configured_model=self._reranker_settings.model_name,
        )
        if rerank_outcome.fallback_used:
            preserved_order = (
                "exact RRF order"
                if not retained_candidates
                else "deterministic within-attempt rank order"
            )
            warnings.append(
                f"Local reranker unavailable; {preserved_order} was preserved "
                f"({rerank_outcome.fallback_reason})."
            )
            logger.warning(
                "Local reranker fallback preserved deterministic candidate order: %s",
                rerank_outcome.fallback_reason,
            )

        # Đóng gói theo RRF của thứ hạng Cross-Encoder và thứ hạng truy hồi (xem
        # ``fuse_rerank_with_retrieval_rank``); không lọc đuôi theo điểm rerank.
        reranked_candidates = fuse_rerank_with_retrieval_rank(list(rerank_outcome.candidates))
        normalized = NormalizedQuery(
            original_query=rerank_query or query,
            normalized_text=effective_rerank_query,
        )
        packed = pack_context(
            normalized,
            reranked_candidates,
            max_items=context_items,
            max_chars=context_chars,
        )
        contexts = packed_context_to_response_contexts(packed)
        sources = list(
            dict.fromkeys(_source_id(context) for context in contexts if _source_id(context))
        )
        elapsed_ms = round((time.perf_counter() - started) * 1000, 3)
        dense_failed = isinstance(dense_result, BaseException)
        bm25_failed = isinstance(bm25_result, BaseException)
        # Status phân biệt evidence đầy đủ, degraded theo channel chính, không có
        # candidate hợp lệ, và lỗi có thể retry khi không channel nào sống sót.
        if contexts and retained_recovery:
            retrieval_status = "degraded_retained"
        elif contexts and dense_failed and bm25_failed:
            retrieval_status = "degraded_qdrant"
        elif contexts and dense_failed:
            retrieval_status = "degraded_dense"
        elif contexts and bm25_failed:
            retrieval_status = "degraded_bm25"
        elif contexts:
            retrieval_status = "ok"
        elif dense_failed or bm25_failed:
            retrieval_status = "recoverable_error"
        else:
            retrieval_status = "no_evidence"

        channels_trace: dict[str, Any] = {
            "dense": {
                "count": len(dense_results),
                "error": _error_name(dense_result),
                "elapsed_ms": channel_timings.get("dense_ms"),
            },
            "bm25": {
                "count": len(bm25_results),
                "error": _error_name(bm25_result),
                "elapsed_ms": channel_timings.get("bm25_ms"),
            },
        }
        candidate_trace: dict[str, Any] = {
            "dense": _channel_candidate_trace(dense_results),
            "bm25": _channel_candidate_trace(bm25_results),
        }
        rrf_trace: dict[str, Any] = {
            "k": rrf_k,
            "dense_weight": dense_weight,
            "bm25_weight": sparse_weight,
            "formula": "sum(weight / (k + one_indexed_rank))",
        }
        if self._graph_enabled:
            channels_trace["graph"] = {
                "count": len(graph_results),
                "status": graph_status,
                "elapsed_ms": graph_elapsed_ms,
                "error": _error_name(graph_raw_result),
                "anchors": graph_anchors,
                "paths": graph_paths,
            }
            candidate_trace["graph"] = _channel_candidate_trace(graph_results)
            rrf_trace["graph_weight"] = effective_graph_weight

        candidate_trace["fused"] = _fused_candidate_trace(reranked_candidates, packed)

        architecture_name = retrieval_architecture_name(
            graph_enabled=self._graph_enabled,
            reranker_enabled=self._reranker_settings.enabled,
        )

        trace = {
            "architecture": architecture_name,
            "status": retrieval_status,
            "query": clean_query,
            "rerank_query": effective_rerank_query,
            "query_identity": {
                "acquisition_query": clean_query,
                "overall_rerank_query": effective_rerank_query,
            },
            "channels": channels_trace,
            "rrf": rrf_trace,
            "fused_candidate_count": len(fused),
            "eligible_candidate_count": len(candidates),
            "reranker": {
                "enabled": rerank_outcome.enabled,
                "status": rerank_outcome.status,
                "model": rerank_outcome.model_name,
                "requested_device": self._reranker_settings.device,
                "device": getattr(scorer, "device", None),
                "device_fallback_reason": getattr(scorer, "device_fallback_reason", None),
                "requested_precision": getattr(
                    scorer,
                    "requested_precision",
                    self._reranker_settings.precision,
                ),
                "precision": getattr(scorer, "precision", None),
                "precision_fallback_reason": getattr(
                    scorer,
                    "precision_fallback_reason",
                    None,
                ),
                "model_load_count": getattr(scorer, "model_load_count", None),
                "fallback_used": rerank_outcome.fallback_used,
                "fallback_reason": rerank_outcome.fallback_reason,
                "elapsed_ms": rerank_outcome.elapsed_ms,
                "batch_size": self._reranker_settings.batch_size,
                "timeout_seconds": self._reranker_settings.timeout_seconds,
            },
            "selected_ids": [item.item_id for item in packed.items],
            "candidate_trace": candidate_trace,
            "retry_evidence": {
                "retrieval_attempt": retrieval_attempt,
                "retained_candidate_ids": [
                    candidate.candidate_id for candidate in retained_candidates
                ],
                "acquired_candidate_ids": [
                    candidate.candidate_id for candidate in acquired_candidates
                ],
                "duplicate_candidate_ids": duplicate_ids,
                "eligible_candidate_ids": [candidate.candidate_id for candidate in candidates],
                "reranked_candidate_ids": [
                    candidate.candidate_id for candidate in reranked_candidates
                ],
                "packed_candidate_ids": [item.item_id for item in packed.items],
                "fallback_ordering": (
                    "within_attempt_rank_then_first_seen_attempt_then_candidate_id"
                ),
            },
            "packer": {
                "limits": dict(packed.debug.get("limits") or {}),
                "context_chars": len(packed.context_text),
                "selected_ids": list(packed.debug.get("selected_ids") or []),
                "dropped": list(packed.debug.get("dropped") or []),
                "not_examined": list(packed.debug.get("not_examined") or []),
            },
            "warnings": [*warnings, *packed.warnings],
            "elapsed_ms": elapsed_ms,
        }
        return RetrievalResult(
            vector_contexts=contexts,
            sources=sources,
            query=query,
            metadata={
                "retrieval_trace": trace,
                "packed_context": packed.model_dump(mode="json"),
                "retrieval_status": retrieval_status,
                "retained_retrieval_candidates": [
                    candidate.model_dump(mode="json") for candidate in reranked_candidates
                ],
                "timings": {
                    "retrieval_total_ms": elapsed_ms,
                    "reranker_ms": rerank_outcome.elapsed_ms,
                    **channel_timings,
                },
            },
        )

    async def _question_channels(
        self,
        question_query: str | None,
        acquisition_query: str,
        limit: int,
        timeout_seconds: float,
        timings: dict[str, float],
        warnings: list[str],
    ) -> list[tuple[str, list[dict[str, Any]], float]]:
        """Dense + BM25 theo câu hỏi gốc của người dùng (multi-query, RAG-Fusion).

        Câu truy vấn song ngữ do LLM viết thay đổi giữa các lần chạy và đôi khi bỏ mất
        từ khóa tiếng Việt; tìm thêm bằng chính câu hỏi gốc giúp kết quả không phụ thuộc
        vào một cách diễn đạt duy nhất. Tắt bằng ``RETRIEVAL_QUESTION_CHANNEL=false``.
        """

        question = " ".join(str(question_query or "").split())
        if (
            not question
            or not _bool_env("RETRIEVAL_QUESTION_CHANNEL", True)
            or question.casefold() == acquisition_query.casefold()
        ):
            return []
        dense, sparse = await asyncio.gather(
            _run_channel_with_timeout(
                self._dense_search(question, limit),
                timeout_seconds,
                timings=timings,
                name="question_dense",
            ),
            _run_channel_with_timeout(
                self._vector_store.search_sparse(question, top_k=limit),
                timeout_seconds,
                timings=timings,
                name="question_bm25",
            ),
            return_exceptions=True,
        )
        return [
            ("question_dense", _channel_or_warning("question_dense", dense, warnings), 1.0),
            ("question_bm25", _channel_or_warning("question_bm25", sparse, warnings), 1.0),
        ]

    async def _dense_search(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Nhận vector từ Gemini rồi yêu cầu Qdrant thực thi cosine search."""

        vector = await embed_query(query)
        return await self._vector_store.search(vector, top_k=limit)

    async def close(self) -> None:
        try:
            await self._vector_store.close()
        except Exception as exc:
            logger.warning(
                "Failed to close retrieval vector store: %s", sanitize_fallback_reason(exc)
            )
        graph_store = getattr(self, "_graph_store", None)
        if graph_store is not None:
            try:
                await graph_store.close()
            except Exception as exc:
                logger.warning(
                    "Failed to close retrieval graph store: %s", sanitize_fallback_reason(exc)
                )


# Đây là evidence tool duy nhất mà Agent gọi. LangChain dùng docstring bên dưới
# làm tool description, vì vậy nội dung tiếng Anh của docstring được giữ nguyên.
@tool(args_schema=RetrieveEvidenceInput)
async def retrieve_evidence(
    query: str,
    top_k: int = 8,
    retained_retrieval_candidates: list[dict[str, Any]] | None = None,
    rerank_query: str | None = None,
    retrieval_attempt: int = 1,
    question_query: str | None = None,
) -> dict[str, Any]:
    """Retrieve bounded medical source evidence with Dense + BM25 + Graph, RRF and reranking."""

    retriever = EvidenceRetriever()
    try:
        result = await retriever.retrieve(
            query,
            top_k=top_k,
            retained_retrieval_candidates=retained_retrieval_candidates,
            rerank_query=rerank_query,
            retrieval_attempt=retrieval_attempt,
            question_query=question_query,
        )
        return {
            "vector_contexts": result.vector_contexts,
            "sources": result.sources,
            "metadata": result.metadata,
        }
    finally:
        await retriever.close()


def _get_process_reranker(settings: RerankerSettings) -> CandidateScorer:
    """Return one lazy local reranker for the active process configuration."""

    global _process_reranker, _process_reranker_settings
    with _process_reranker_lock:
        if _process_reranker is None or _process_reranker_settings != settings:
            _process_reranker = CandidateReranker(settings)
            _process_reranker_settings = settings
        return _process_reranker


async def warm_process_reranker() -> None:
    """Preload the enabled process reranker so model loading is not request latency."""

    settings = RerankerSettings.from_env()
    if not settings.enabled:
        return
    try:
        scorer = _get_process_reranker(settings)
        prepare = getattr(scorer, "prepare", None)
        if prepare is None:
            return
        await prepare()
    except (ImportError, ModuleNotFoundError, OSError, RuntimeError, ValueError) as exc:
        logger.warning(
            "Local reranker startup preload failed; request-time fallback remains active: %s",
            exc.__class__.__name__,
        )


# Câu hỏi cố định có điểm neo thật để Neo4j biên dịch sẵn truy vấn UNION và nạp page cache.
_GRAPH_WARMUP_QUERY = "isotretinoin adapalene benzoyl peroxide"


async def warm_graph_channel() -> None:
    """Chạy một truy vấn Graph lúc khởi động để request đầu không trả chi phí khởi tạo.

    Lần chạy đầu sau khởi động phải mở kết nối driver, biên dịch truy vấn và nạp dữ liệu
    vào page cache; đo được tới vài giây, vượt timeout kênh Graph và làm mất bằng chứng
    Graph của request đầu tiên. Lỗi chỉ được log, kênh vẫn fail-open khi chạy thật.
    """

    if not _bool_env("GRAPH_RAG_ENABLED", GRAPH_RAG_ENABLED_DEFAULT):
        return
    started = time.perf_counter()
    try:
        await Neo4jGraphStore().search_graph(_GRAPH_WARMUP_QUERY, top_k=1)
    except Exception as exc:  # warm-up không được làm hỏng startup
        logger.warning("Graph channel warm-up failed: %s", type(exc).__name__)
        return
    logger.info("Graph channel warmed in %.0f ms", (time.perf_counter() - started) * 1000)


def _to_candidate(item: dict[str, Any], rank: int) -> RetrievedCandidate:
    candidate_id = str(item.get("id") or item.get("chunk_id") or f"rrf-{rank}")
    text = str(item.get("text") or item.get("content") or item.get("page_content") or "")
    payload = {key: value for key, value in item.items() if key not in {"score", "rrf_score"}}
    return RetrievedCandidate(
        candidate_id=candidate_id,
        collection=os.getenv("QDRANT_COLLECTION_NAME", "acne_knowledge"),
        text=text,
        score=float(item.get("rrf_score") or item.get("score") or 0.0),
        fused_score=float(item.get("rrf_score") or item.get("score") or 0.0),
        payload=payload,
        rank=rank,
        debug={
            "dense_rank": item.get("dense_rank"),
            "bm25_rank": item.get("sparse_rank"),
            "graph_rank": item.get("graph_rank"),
            "dense_score": item.get("dense_score"),
            "bm25_score": item.get("sparse_score"),
            "graph_score": item.get("graph_score"),
        },
    )


def merge_retrieval_candidates(
    retained_candidates: Sequence[RetrievedCandidate],
    acquired_candidates: Sequence[RetrievedCandidate],
    *,
    retrieval_attempt: int,
) -> tuple[list[RetrievedCandidate], list[str]]:
    """Deduplicate candidates by stable ID and preserve bounded attempt metadata.

    RRF ranks from different queries are not treated as calibrated scores. The
    pre-reranker order uses only each candidate's within-attempt rank, first-seen
    attempt, and stable ID so reranker fallback remains deterministic.
    """

    previous_attempt = max(1, retrieval_attempt - 1)
    prepared_retained = [
        _candidate_with_attempt_metadata(candidate, previous_attempt)
        for candidate in retained_candidates
    ]
    prepared_acquired = [
        _candidate_with_attempt_metadata(candidate, retrieval_attempt)
        for candidate in acquired_candidates
    ]
    merged_by_id: dict[str, RetrievedCandidate] = {}
    duplicate_ids: list[str] = []
    for candidate in [*prepared_retained, *prepared_acquired]:
        existing = merged_by_id.get(candidate.candidate_id)
        if existing is None:
            merged_by_id[candidate.candidate_id] = candidate
            continue
        merged_by_id[candidate.candidate_id] = existing.model_copy(
            update={
                "payload": _merge_candidate_payload(existing.payload, candidate.payload),
                "debug": _merge_candidate_debug(existing.debug, candidate.debug),
            }
        )
        if candidate.candidate_id not in duplicate_ids:
            duplicate_ids.append(candidate.candidate_id)

    merged = sorted(merged_by_id.values(), key=_cross_attempt_fallback_key)
    return merged, duplicate_ids


def _load_retained_candidates(
    values: Sequence[RetrievedCandidate | dict[str, Any]] | None,
    *,
    limit: int,
) -> list[RetrievedCandidate]:
    return [
        value if isinstance(value, RetrievedCandidate) else RetrievedCandidate.model_validate(value)
        for value in list(values or [])[:limit]
    ]


def _candidate_with_attempt_metadata(
    candidate: RetrievedCandidate,
    retrieval_attempt: int,
) -> RetrievedCandidate:
    debug = dict(candidate.debug)
    seen = {int(value) for value in debug.get("seen_in_attempts", []) if str(value).isdigit()}
    seen.add(retrieval_attempt)
    ranks = {
        str(key): int(value)
        for key, value in dict(debug.get("rank_by_attempt") or {}).items()
        if str(value).isdigit()
    }
    if candidate.rank is not None:
        ranks.setdefault(str(retrieval_attempt), candidate.rank)
    debug.update(
        {
            "seen_in_attempts": sorted(seen),
            "rank_by_attempt": ranks,
            "first_seen_attempt": min(seen),
        }
    )
    return candidate.model_copy(update={"debug": debug, "rerank_score": None, "rerank_rank": None})


def _merge_candidate_payload(first: dict[str, Any], duplicate: dict[str, Any]) -> dict[str, Any]:
    """Hợp nhất bằng chứng đồ thị Neo4j giữa các lượt retry mà không ghi đè nội dung gốc."""

    merged = dict(first)
    ev1 = first.get("graph_evidence")
    ev2 = duplicate.get("graph_evidence")
    if isinstance(ev1, dict) and isinstance(ev2, dict):
        merged["graph_evidence"] = {
            key: list(dict.fromkeys([*(ev1.get(key) or ()), *(ev2.get(key) or ())]))
            for key in ("matched_entities", "matched_facets", "expanded_paths")
        }
    elif isinstance(ev2, dict) and not isinstance(ev1, dict):
        merged["graph_evidence"] = dict(ev2)
    return merged


def _merge_candidate_debug(first: dict[str, Any], duplicate: dict[str, Any]) -> dict[str, Any]:
    debug = dict(first)
    for key in ("dense_rank", "bm25_rank", "graph_rank", "dense_score", "bm25_score"):
        if debug.get(key) is None and duplicate.get(key) is not None:
            debug[key] = duplicate[key]
    if duplicate.get("graph_score") is not None:
        debug["graph_score"] = max(
            float(debug.get("graph_score") or 0.0),
            float(duplicate.get("graph_score") or 0.0),
        )
    seen = {
        int(value)
        for value in [
            *first.get("seen_in_attempts", []),
            *duplicate.get("seen_in_attempts", []),
        ]
        if str(value).isdigit()
    }
    ranks = {
        **dict(first.get("rank_by_attempt") or {}),
        **dict(duplicate.get("rank_by_attempt") or {}),
    }
    debug.update(
        {
            "seen_in_attempts": sorted(seen),
            "rank_by_attempt": ranks,
            "first_seen_attempt": min(seen),
        }
    )
    return debug


def _cross_attempt_fallback_key(candidate: RetrievedCandidate) -> tuple[int, int, str]:
    ranks = [
        int(value)
        for value in dict(candidate.debug.get("rank_by_attempt") or {}).values()
        if str(value).isdigit()
    ]
    seen = [
        int(value) for value in candidate.debug.get("seen_in_attempts", []) if str(value).isdigit()
    ]
    return (
        min(ranks, default=candidate.rank or 1_000_000),
        min(seen, default=1_000_000),
        candidate.candidate_id,
    )


def _channel_candidate_trace(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Expose bounded channel rank metadata without duplicating source text."""

    return [
        {
            "candidate_id": str(item.get("id") or item.get("chunk_id") or f"candidate-{rank}"),
            "rank": rank,
            "native_score": item.get("score"),
        }
        for rank, item in enumerate(items, 1)
    ]


def _fused_candidate_trace(
    candidates: list[RetrievedCandidate],
    packed: Any,
) -> list[dict[str, Any]]:
    """Expose RRF and packer outcomes for diagnostics without changing selection."""

    selected_ids = set(packed.debug.get("selected_ids") or [])
    dropped_by_id = {
        str(entry.get("candidate_id") or ""): str(entry.get("reason") or "")
        for entry in packed.debug.get("dropped") or []
        if isinstance(entry, dict)
    }
    not_examined_by_id = {
        str(entry.get("candidate_id") or ""): str(entry.get("reason") or "")
        for entry in packed.debug.get("not_examined") or []
        if isinstance(entry, dict)
    }
    trace: list[dict[str, Any]] = []
    for candidate in candidates:
        payload = candidate.payload
        section_path = payload.get("section_path")
        section = payload.get("header") or (
            section_path[-1] if isinstance(section_path, list) and section_path else None
        )
        is_selected = candidate.candidate_id in selected_ids
        drop_reason = dropped_by_id.get(candidate.candidate_id)
        not_examined_reason = not_examined_by_id.get(candidate.candidate_id)
        trace.append(
            {
                "candidate_id": candidate.candidate_id,
                "rank": candidate.rank,
                "rrf_rank": candidate.rank,
                "fused_score": candidate.fused_score,
                "rerank_rank": candidate.rerank_rank,
                "rerank_score": candidate.rerank_score,
                "dense_rank": candidate.debug.get("dense_rank"),
                "bm25_rank": candidate.debug.get("bm25_rank"),
                "graph_rank": candidate.debug.get("graph_rank"),
                "seen_in_attempts": list(candidate.debug.get("seen_in_attempts") or []),
                "rank_by_attempt": dict(candidate.debug.get("rank_by_attempt") or {}),
                "source_id": _source_id(payload),
                "section": section,
                "packed": is_selected,
                "packing_status": (
                    "selected"
                    if is_selected
                    else "dropped"
                    if drop_reason is not None
                    else "not_examined"
                    if not_examined_reason is not None
                    else "unknown"
                ),
                "drop_reason": drop_reason,
                "not_examined_reason": not_examined_reason,
            }
        )
    return trace


def _channel_or_warning(name: str, value: Any, warnings: list[str]) -> list[dict[str, Any]]:
    if isinstance(value, BaseException):
        warnings.append(f"{name} channel unavailable: {sanitize_fallback_reason(value)}")
        logger.warning(
            "%s retrieval channel unavailable: %s", name, sanitize_fallback_reason(value)
        )
        return []
    return list(value or [])


async def _run_channel_with_timeout(
    channel: Any,
    timeout_seconds: float,
    *,
    timings: dict[str, float] | None = None,
    name: str = "",
) -> Any:
    """Chạy một kênh với timeout riêng và ghi thời gian thực của kênh đó (kể cả khi lỗi)."""

    started = time.perf_counter()
    try:
        return await asyncio.wait_for(channel, timeout=timeout_seconds)
    finally:
        if timings is not None and name:
            timings[f"{name}_ms"] = round((time.perf_counter() - started) * 1000, 3)


def _error_name(value: Any) -> str | None:
    return value.__class__.__name__ if isinstance(value, BaseException) else None


def _source_id(payload: dict[str, Any]) -> str:
    return str(
        payload.get("source_id")
        or payload.get("source_path")
        or payload.get("source_file")
        or payload.get("document_id")
        or ""
    ).strip()


def _augment_rerank_query_with_brand_ingredients(
    query: str,
    *,
    graph_paths: Sequence[str],
) -> str:
    """Bổ sung hoạt chất/nhóm thuốc chuẩn cho biệt dược khi chấm Cross-Encoder.

    Vd: Epiduo -> adapalene, benzoyl peroxide; Diane-35 -> combined oral contraceptive.
    Nguồn y khoa thường gọi theo hoạt chất hoặc nhóm thuốc, không gọi tên biệt dược, nên
    thiếu tên nhóm thì Cross-Encoder không nối được câu hỏi với đoạn nói về nhóm thuốc đó.
    """

    if not graph_paths:
        return query
    brand_ingredients: list[str] = []
    query_lower = query.lower()
    for path in graph_paths:
        relation = next(
            (rel for rel in ("-[HAS_ACTIVE_INGREDIENT]->", "-[BELONGS_TO_CLASS]->") if rel in path),
            None,
        )
        if relation is None:
            continue
        _, target = path.split(relation, 1)
        clean_ing = target.replace("_", " ").strip()
        if clean_ing and clean_ing.lower() not in query_lower and clean_ing not in brand_ingredients:
            brand_ingredients.append(clean_ing)
    if not brand_ingredients:
        return query
    return f"{query} ({', '.join(brand_ingredients)})"


def _bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _bounded_env(name: str, default: int, minimum: int, maximum: int) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


def _bounded_float_env(name: str, default: float, minimum: float, maximum: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except ValueError:
        value = default
    return min(maximum, max(minimum, value))


__all__ = [
    "EvidenceRetriever",
    "RetrievalResult",
    "merge_retrieval_candidates",
    "retrieve_evidence",
    "warm_process_reranker",
]
