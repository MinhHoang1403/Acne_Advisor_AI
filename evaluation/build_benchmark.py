"""Dựng bộ benchmark bằng bộ sinh testset của RAGAS trên chính kho tri thức đang kích hoạt.

Quy trình theo tài liệu RAGAS (https://docs.ragas.io/en/stable/concepts/test_data_generation/rag/,
https://docs.ragas.io/en/stable/getstarted/rag_testset_generation/) và mã nguồn RAGAS 0.4.4:

1. ``generate``:
   - Chọn đoạn hạt giống phân tầng theo nguồn (số đoạn mỗi nguồn tỷ lệ căn bậc hai số đoạn đủ dài, tối
     thiểu 2), giữ nguyên ranh giới đoạn của kho (``TestsetGenerator.generate_with_chunks``) để mỗi
     ``reference_contexts`` ánh xạ đúng một ID đoạn.
   - Dựng đồ thị tri thức bằng ``default_transforms_for_prechunked`` (tóm tắt, lọc đoạn, chủ đề, thực
     thể, quan hệ cosine/trùng thực thể).
   - Sinh câu hỏi theo phân bố trong tài liệu RAGAS: 50% một bước cụ thể, 25% nhiều bước trừu tượng,
     25% nhiều bước cụ thể (mã 0.4.4 lại chia đều, nên tỷ lệ được đặt tường minh).
   - Yêu cầu ngôn ngữ và phạm vi được truyền bằng ``llm_context``, tham số hướng dẫn bộ sinh của RAGAS.
   - Prompt của bộ sinh được chuyển sang tiếng Việt bằng ``adapt_prompts`` (chỉ dịch ví dụ, instruction
     giữ tiếng Anh như mặc định của RAGAS).
   - Persona cố định, mô tả người dùng thật của hệ thống, thay cho persona do LLM tự sinh.
2. ``validate``: loại ca không đạt kiểm tra tất định hoặc Judge.
   - Tất định: tiếng Việt, ánh xạ được ID đoạn, không kích hoạt luật an toàn, không trùng câu hỏi.
   - Judge: Faithfulness của đáp án chuẩn trên đúng đoạn nguồn phải bằng 1, tức mọi mệnh đề đều có
     trong đoạn. Đây cũng là chỉ số Faithfulness mà bộ đánh giá dùng, với prompt tiếng Việt đã lưu và
     cùng cách lấy trung vị nhiều lần chấm (``JUDGE_REPEATS``).
3. ``validate-multi-turn``: kiểm tra 10 ca hội thoại nhiều lượt viết tay
   (``evaluation/datasets/multi_turn_cases.json``; RAGAS chỉ sinh câu một lượt) bằng cùng các kiểm tra
   tất định và Faithfulness của đáp án chuẩn trên ``standalone_question``; điểm ghi lại vào tệp.
4. ``assemble``: ghép 80 ca trả lời đã qua kiểm tra tự động và đọc duyệt (RAGAS khuyến nghị người xem lại
   và chọn câu hỏi trước khi đưa vào bộ cuối; ca bị loại ghi ở ``evaluation/datasets/benchmark_review.json``),
   10 ca nhiều lượt và 20 ca phải từ chối viết tay (``evaluation/datasets/abstain_cases.json``; RAGAS không
   sinh loại ca này).

Đoạn chuẩn của bộ dev bị loại khỏi đồ thị trước khi sinh, để tinh chỉnh trên bộ dev không làm lộ benchmark.

Mô hình sinh khác họ với cả System LLM (Gemini) lẫn Judge (Nemotron), để câu hỏi không mang thiên vị
của mô hình được chấm hay mô hình chấm (Zheng et al., 2023, arXiv:2306.05685).

    python -m evaluation.build_benchmark generate --candidates 120
    python -m evaluation.build_benchmark validate
    python -m evaluation.build_benchmark validate-multi-turn
    python -m evaluation.build_benchmark assemble
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any
import unicodedata

import httpx

from evaluation.common import DATASET_PATH, DATASETS_DIR, DEV_DATASET_PATH, PROJECT_ROOT, read_json, write_json
from evaluation.scoring import NVIDIA_BASE_URL, SlidingWindowLimiter

CACHE_DIR = PROJECT_ROOT / "data" / "cache" / "benchmark"
REVIEW_PATH = DATASETS_DIR / "benchmark_review.json"
GENERATOR_MODEL = "z-ai/glm-5.3-flash"
EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b"
SEED = 20261211
SEED_CHUNK_TARGET = 300
MIN_SEED_WORDS = 40
MIN_CHUNKS_PER_SOURCE = 2
# NIM không công bố giới hạn riêng từng mô hình. Ở 36 RPM với 8 lượt song song, GLM bị chặn 429 kéo dài
# sau khoảng 660 lượt (đo 14/12/2026), nên bộ sinh chạy chậm hơn và chờ lâu hơn khi gặp 429.
GENERATOR_RPM = 20
GENERATOR_CONCURRENCY = 4
# GLM luôn suy luận trước khi trả lời và token suy luận tính chung vào trần này; trần 4.096 làm cụt
# câu trả lời ở bước ghép persona (đo 14/12/2026).
GENERATOR_MAX_TOKENS = 16384
# Hai câu hỏi có cùng tập từ (Jaccard) từ ngưỡng này trở lên bị coi là trùng.
DUPLICATE_JACCARD = 0.8
# Tỷ lệ ký tự có dấu tiếng Việt tối thiểu trong chữ cái để coi một câu là tiếng Việt.
MIN_VIETNAMESE_MARK_RATIO = 0.05

# Tên persona viết tiếng Anh: prompt ghép chủ đề với persona của RAGAS có instruction tiếng Anh và
# tra persona đúng theo tên LLM trả về; tên tiếng Việt bị LLM dịch sang tiếng Anh nên tra không ra
# (đo 11/12/2026: "Phụ huynh có con tuổi dậy thì" trả về "Parent of a Teenager"). Mô tả giữ tiếng Việt.
PERSONAS = (
    ("Student with inflammatory acne", "Người trẻ lần đầu bị mụn viêm, muốn biết nên dùng hoạt chất gì và dùng thế nào cho đúng."),
    ("Parent of a teenager", "Cha mẹ lo lắng về mụn của con, hỏi về nguyên nhân, mức độ và khi nào cần đi khám."),
    ("Adult with persistent acne", "Đã thử nhiều sản phẩm, muốn so sánh phương pháp điều trị, tác dụng phụ và thời gian có hiệu quả."),
    ("Medication-focused reader", "Quan tâm cơ chế, liều dùng, chống chỉ định và tương tác của thuốc trị mụn."),
)

# Độ dài câu hỏi RAGAS được bốc đều trong SHORT/MEDIUM/LONG. 112 câu hỏi thật của người dùng trên
# acneadvisorai.xyz (20/11–10/12/2026) có trung vị 51 ký tự, phân vị 90 là 90 và dài nhất 143 ký tự,
# trong khi câu LONG do RAGAS sinh có trung vị 367 ký tự (đo 18/12/2026). Vì vậy chỉ sinh SHORT và MEDIUM.
QUERY_LENGTHS = ("short", "medium")

QUERY_DISTRIBUTION = {
    "single_hop_specific_query_synthesizer": 0.5,
    "multi_hop_abstract_query_synthesizer": 0.25,
    "multi_hop_specific_query_synthesizer": 0.25,
}
# Phần lớn đoạn nguồn là tiếng Anh nên bộ sinh viết câu hỏi tiếng Anh dù ví dụ đã dịch (đo
# 14/12/2026: 6/8 câu). Người dùng thật hỏi bằng tiếng Việt, nên ngôn ngữ phải được yêu cầu rõ.
GENERATOR_CONTEXT = (
    "The queries come from Vietnamese users of an acne advice assistant. "
    "Write BOTH the query and the answer in natural Vietnamese with full diacritics, even when the context is "
    "in English; keep drug names in their international form. "
    "The query must be about acne or acne care, must be understandable on its own without seeing the context "
    "(never mention 'the context', 'the document', 'the table' or section numbers), and must be fully answerable "
    "from the context. Do not ask about studies' metadata, authors, addresses, opening hours, websites or people. "
    "The answer must address only what the query asks, using only facts stated in the context."
)


# --------------------------------------------------------------------------- kết nối NIM


class ConcurrentNimTransport(httpx.AsyncBaseTransport):
    """Giới hạn số lượt song song và RPM tới NVIDIA NIM, thử lại khi 429/5xx theo ``retry-after``.

    Phản hồi hoàn chỉnh được lưu theo hash của request, nên lần chạy bị ngắt giữa chừng chạy tiếp mà
    không gọi lại API. Phản hồi bị cắt (``finish_reason`` khác ``stop``) không được lưu.
    """

    _RETRYABLE = {429, 500, 502, 503, 504}

    def __init__(self, rpm: int, concurrency: int, max_retries: int = 12) -> None:
        self._inner = httpx.AsyncHTTPTransport(retries=1)
        self._limiter = SlidingWindowLimiter(rpm)
        self._slots = asyncio.Semaphore(concurrency)
        self._max_retries = max_retries

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        key = hashlib.sha256(request.url.path.encode() + await request.aread()).hexdigest()
        saved = CACHE_DIR / "responses" / f"{key}.json"
        if saved.is_file():
            return httpx.Response(
                200, headers={"content-type": "application/json"}, content=saved.read_bytes(), request=request
            )
        response = await self._send(request)
        if response.status_code == 200:
            content = await response.aread()
            if _is_complete(content):
                saved.parent.mkdir(parents=True, exist_ok=True)
                saved.write_bytes(content)
        return response

    async def _send(self, request: httpx.Request) -> httpx.Response:
        async with self._slots:
            for attempt in range(self._max_retries + 1):
                await self._limiter.acquire()
                try:
                    response = await self._inner.handle_async_request(request)
                except (httpx.TimeoutException, httpx.TransportError):
                    if attempt >= self._max_retries:
                        raise
                    await asyncio.sleep(3.0 * (attempt + 1))
                    continue
                if response.status_code == 200 and request.url.path.endswith("/chat/completions"):
                    return await _move_answer_out_of_reasoning(response, request)
                if response.status_code not in self._RETRYABLE or attempt >= self._max_retries:
                    return response
                try:
                    retry_after = float(response.headers.get("retry-after", "0"))
                except ValueError:
                    retry_after = 0.0
                await response.aclose()
                await asyncio.sleep(max(retry_after, min(120.0, 4.0 * 1.5**attempt)))
        raise RuntimeError("Trạng thái thử lại không hợp lệ.")

    async def aclose(self) -> None:
        await self._inner.aclose()


def _is_complete(content: bytes) -> bool:
    try:
        payload = json.loads(content)
    except ValueError:
        return False
    choices = payload.get("choices")
    if choices is None:  # phản hồi embedding
        return bool(payload.get("data"))
    return bool(choices) and all(
        c.get("finish_reason") == "stop" and (c.get("message") or {}).get("content") for c in choices
    )


async def _move_answer_out_of_reasoning(response: httpx.Response, request: httpx.Request) -> httpx.Response:
    """Sửa lỗi tách suy luận của NIM với GLM: câu trả lời nằm sau ``</think>`` trong ``reasoning_content``.

    Đo ngày 11/12/2026 trên ``z-ai/glm-5.3-flash``: với prompt dài, NIM trả ``content = null`` và
    đặt cả phần trả lời cuối sau thẻ ``</think>`` trong ``reasoning_content``. Chỉ lấy đúng phần sau
    thẻ đóng cuối cùng, tức phần mô hình đã trả lời; phần suy luận không bao giờ được dùng làm đáp án.
    """

    body = await response.aread()
    try:
        payload = json.loads(body)
    except ValueError:
        return httpx.Response(response.status_code, headers=response.headers, content=body, request=request)
    changed = False
    for choice in payload.get("choices") or []:
        message = choice.get("message") or {}
        reasoning = message.get("reasoning_content") or ""
        if not message.get("content") and "</think>" in reasoning:
            message["content"] = reasoning.rsplit("</think>", 1)[1].strip()
            changed = True
    content = json.dumps(payload).encode("utf-8") if changed else body
    headers = {k: v for k, v in response.headers.items() if k.lower() not in {"content-length", "content-encoding"}}
    return httpx.Response(response.status_code, headers=headers, content=content, request=request)


def _nim_client() -> Any:
    from openai import AsyncOpenAI

    api_key = os.getenv("NVIDIA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("Thiếu NVIDIA_API_KEY cho bộ sinh benchmark.")
    http_client = httpx.AsyncClient(
        transport=ConcurrentNimTransport(GENERATOR_RPM, GENERATOR_CONCURRENCY), timeout=300.0
    )
    return AsyncOpenAI(
        api_key=api_key,
        base_url=os.getenv("NVIDIA_BASE_URL", NVIDIA_BASE_URL),
        max_retries=0,
        http_client=http_client,  # pyrefly: ignore[bad-argument-type]
    )


def build_generator_llm(client: Any) -> Any:
    import instructor
    from ragas.llms import llm_factory

    return llm_factory(
        GENERATOR_MODEL, provider="openai", client=client, mode=instructor.Mode.MD_JSON, max_tokens=GENERATOR_MAX_TOKENS
    )


def build_generator_embeddings(client: Any) -> Any:
    """Embedding NIM cho bước tóm tắt → cosine của RAGAS; không dùng quota Gemini của hệ thống."""

    from ragas.embeddings.base import BaseRagasEmbeddings

    class NimEmbeddings(BaseRagasEmbeddings):
        async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
            response = await client.embeddings.create(
                model=EMBEDDING_MODEL, input=list(texts), extra_body={"input_type": "passage", "truncate": "END"}
            )
            return [item.embedding for item in response.data]

        async def aembed_query(self, text: str) -> list[float]:
            return (await self.aembed_documents([text]))[0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return asyncio.run(self.aembed_documents(texts))

        def embed_query(self, text: str) -> list[float]:
            return asyncio.run(self.aembed_query(text))

    from ragas.run_config import RunConfig

    embeddings = NimEmbeddings()
    # Các lớp bọc embedding của RAGAS đặt run_config khi khởi tạo; EmbeddingExtractor đọc thuộc tính này.
    embeddings.set_run_config(RunConfig())
    return embeddings


# --------------------------------------------------------------------------- chọn đoạn hạt giống


def load_knowledge_chunks() -> list[dict[str, Any]]:
    from qdrant_client import QdrantClient

    from src.database.vector_store import QDRANT_COLLECTION_NAME, qdrant_client_kwargs

    client = QdrantClient(**qdrant_client_kwargs())
    try:
        points, _ = client.scroll(
            os.getenv("QDRANT_COLLECTION_NAME", QDRANT_COLLECTION_NAME), limit=5000, with_payload=True
        )
    finally:
        client.close()
    chunks = []
    for point in points:
        payload = point.payload or {}
        text = str(payload.get("text") or "").strip()
        if text:
            chunks.append(
                {
                    "chunk_id": str(point.id),
                    "source_id": str(payload.get("source_id") or ""),
                    "build_id": str(payload.get("build_id") or ""),
                    "title": str(payload.get("document_title") or ""),
                    "text": text,
                    "words": len(text.split()),
                }
            )
    return sorted(chunks, key=lambda item: item["chunk_id"])


def sample_seed_chunks(chunks: list[dict[str, Any]], target: int = SEED_CHUNK_TARGET, seed: int = SEED) -> list[dict[str, Any]]:
    """Phân tầng theo nguồn: số đoạn mỗi nguồn tỷ lệ căn bậc hai số đoạn đủ dài, tối thiểu 2.

    Căn bậc hai giữ cho hai nguồn lớn (383 và 206 đoạn) không lấn át 51 nguồn còn lại mà vẫn cho
    nguồn lớn nhiều câu hỏi hơn. Nguồn không có đoạn đủ dài thì lấy các đoạn dài nhất của nó.
    """

    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for chunk in chunks:
        by_source[chunk["source_id"]].append(chunk)
    eligible = {
        source: [c for c in items if c["words"] >= MIN_SEED_WORDS]
        or sorted(items, key=lambda c: -c["words"])[:MIN_CHUNKS_PER_SOURCE]
        for source, items in by_source.items()
    }
    weight = sum(math.sqrt(len(items)) for items in eligible.values())
    rng = random.Random(seed)
    selected: list[dict[str, Any]] = []
    for source in sorted(eligible):
        items = eligible[source]
        quota = max(MIN_CHUNKS_PER_SOURCE, round(target * math.sqrt(len(items)) / weight))
        selected.extend(rng.sample(items, min(quota, len(items))))
    return sorted(selected, key=lambda item: item["chunk_id"])


# --------------------------------------------------------------------------- bước generate


async def _adapt_synthesizers(distribution: list[tuple[Any, float]], llm: Any) -> None:
    """Dịch ví dụ few-shot của mọi prompt bộ sinh sang tiếng Việt; lưu lại để chạy tiếp dùng lại."""

    path = CACHE_DIR / "synthesizer_prompts"
    for synthesizer, _ in distribution:
        target = path / synthesizer.name
        if target.is_dir() and any(target.iterdir()):
            synthesizer.set_prompts(**synthesizer.load_prompts(str(target), language="vietnamese"))
            continue
        adapted = await synthesizer.adapt_prompts("vietnamese", llm=llm)
        synthesizer.set_prompts(**adapted)
        target.mkdir(parents=True, exist_ok=True)
        synthesizer.save_prompts(str(target))


def strip_hop_label(context: str) -> str:
    """Bỏ nhãn ``<n-hop>`` mà RAGAS chèn trước đoạn của câu nhiều bước, để khớp nguyên văn đoạn trong kho."""

    return re.sub(r"^\s*<\d+-hop>\s*", "", context).strip()


SKIPPED_OUTPUTS: list[str] = []


def _empty_output(model: Any) -> Any:
    """Đầu ra rỗng hợp lệ của một prompt: dict/list rỗng, chuỗi rỗng."""

    empty: dict[str, Any] = {}
    for name, field in model.model_fields.items():
        origin = getattr(field.annotation, "__origin__", field.annotation)
        empty[name] = {} if origin is dict else [] if origin is list else ""
    return model.model_validate(empty)


def _skip_runaway_outputs(distribution: list[tuple[Any, float]]) -> None:
    """Bỏ riêng lượt gọi bị cắt vì mô hình suy luận lặp vô tận, thay vì dừng cả lần sinh.

    Đo ngày 15/12/2026: GLM lặp suy luận đến hết trần token ở một cặp đoạn và lặp lại y hệt khi gọi
    lại (RAGAS dùng temperature 0,01), làm hỏng cả lần chạy. Lượt đó trả đầu ra rỗng: cặp đoạn không
    sinh kịch bản, hoặc câu hỏi rỗng bị bước validate loại. Mọi lỗi khác (429, mạng) vẫn dừng lần chạy.
    """

    from instructor.core import IncompleteOutputException

    def tolerant(prompt: Any, name: str) -> None:
        original = prompt.generate

        async def generate(*args: Any, **kwargs: Any) -> Any:
            try:
                return await original(*args, **kwargs)
            except IncompleteOutputException:
                SKIPPED_OUTPUTS.append(name)
                print(f"[generate] bỏ một lượt {name}: mô hình suy luận vượt trần token", flush=True)
                return _empty_output(prompt.output_model)

        prompt.generate = generate

    for synthesizer, _ in distribution:
        for field in ("theme_persona_matching_prompt", "concept_combination_prompt", "generate_query_reference_prompt"):
            prompt = getattr(synthesizer, field, None)
            if prompt is not None:
                tolerant(prompt, f"{synthesizer.name}.{field}")


def _restrict_query_lengths(allowed: tuple[str, ...] = QUERY_LENGTHS) -> None:
    """Chỉ cho bộ sinh RAGAS bốc các độ dài câu hỏi trong ``allowed``.

    RAGAS 0.4.4 lấy mọi giá trị ``QueryLength`` bằng ``list(QueryLength)`` khi ghép kịch bản và không có
    tham số cấu hình, nên thay tên ``QueryLength`` trong hai module ghép kịch bản bằng danh sách đã lọc.
    """

    from ragas.testset.synthesizers import base
    from ragas.testset.synthesizers.multi_hop import base as multi_hop
    from ragas.testset.synthesizers.single_hop import base as single_hop

    lengths = [length for length in base.QueryLength if length.value in allowed]
    if len(lengths) != len(allowed):
        raise RuntimeError(f"Độ dài câu hỏi không có trong RAGAS: {allowed}")
    single_hop.QueryLength = lengths  # type: ignore[assignment]
    multi_hop.QueryLength = lengths  # type: ignore[assignment]


def _dev_gold_chunk_ids() -> set[str]:
    dev = read_json(DEV_DATASET_PATH)["cases"]
    return {chunk_id for case in dev for chunk_id in case.get("reference_context_ids") or []}


async def generate_candidates(size: int, *, allow_missing_types: bool = False) -> Path:
    from ragas.run_config import RunConfig
    from ragas.testset import TestsetGenerator
    from ragas.testset.graph import KnowledgeGraph, Node, NodeType
    from ragas.testset.persona import Persona
    from ragas.testset.synthesizers import default_query_distribution
    from ragas.testset.transforms import apply_transforms
    from ragas.testset.transforms.default import default_transforms_for_prechunked

    random.seed(SEED)
    try:
        import numpy as np

        np.random.seed(SEED)
    except ImportError:
        pass
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    chunks = load_knowledge_chunks()
    seeds = sample_seed_chunks(chunks)
    write_json(CACHE_DIR / "seed_chunks.json", seeds)
    print(f"[generate] {len(seeds)} đoạn hạt giống từ {len({c['source_id'] for c in seeds})} nguồn", flush=True)

    client = _nim_client()
    llm = build_generator_llm(client)
    embeddings = build_generator_embeddings(client)
    run_config = RunConfig(max_workers=GENERATOR_CONCURRENCY, timeout=3600, max_retries=3, seed=SEED)
    graph_path = CACHE_DIR / "knowledge_graph.json"
    if graph_path.is_file():
        graph = KnowledgeGraph.load(graph_path)
        print(f"[generate] dùng lại đồ thị đã dựng ({len(graph.nodes)} nút)", flush=True)
    else:
        graph = KnowledgeGraph(
            nodes=[
                Node(
                    type=NodeType.CHUNK,
                    properties={
                        "page_content": seed["text"],
                        "document_metadata": {"chunk_id": seed["chunk_id"], "source_id": seed["source_id"]},
                    },
                )
                for seed in seeds
            ]
        )
        started = time.perf_counter()
        apply_transforms(graph, default_transforms_for_prechunked(llm=llm, embedding_model=embeddings), run_config)
        graph.save(graph_path)
        print(f"[generate] dựng đồ thị xong trong {time.perf_counter() - started:.0f}s: "
              f"{len(graph.nodes)} nút, {len(graph.relationships)} quan hệ", flush=True)

    excluded = _dev_gold_chunk_ids()
    graph.nodes = [n for n in graph.nodes if n.properties["document_metadata"]["chunk_id"] not in excluded]
    kept_ids = {n.id for n in graph.nodes}
    graph.relationships = [
        rel for rel in graph.relationships if rel.source.id in kept_ids and rel.target.id in kept_ids
    ]
    print(f"[generate] bỏ đoạn chuẩn của bộ dev: còn {len(graph.nodes)} nút, {len(graph.relationships)} quan hệ", flush=True)

    generator = TestsetGenerator(
        llm=llm,
        embedding_model=embeddings,
        knowledge_graph=graph,
        persona_list=[Persona(name=name, role_description=role) for name, role in PERSONAS],
    )
    available = {s.name: s for s, _ in default_query_distribution(llm, kg=graph, llm_context=GENERATOR_CONTEXT)}
    missing = sorted(set(QUERY_DISTRIBUTION) - set(available))
    if missing and not allow_missing_types:
        raise RuntimeError(f"Đồ thị tri thức không đủ quan hệ để sinh loại câu hỏi: {', '.join(missing)}")
    distribution = [(available[name], weight) for name, weight in QUERY_DISTRIBUTION.items() if name in available]
    await _adapt_synthesizers(distribution, llm)
    _skip_runaway_outputs(distribution)
    _restrict_query_lengths()
    # ``num_personas`` mặc định của RAGAS là 3 (cắt bớt persona_list), nên truyền đủ số persona.
    testset = generator.generate(
        testset_size=size,
        query_distribution=distribution,
        num_personas=len(PERSONAS),
        run_config=run_config,
        raise_exceptions=True,
    )
    samples = []
    for index, row in enumerate(testset.to_list(), 1):
        sample = {"candidate_id": f"CAND-{index:03d}", **{k: v for k, v in row.items() if v is not None}}
        sample["reference_contexts"] = [strip_hop_label(c) for c in sample.get("reference_contexts") or []]
        samples.append(sample)
    output = CACHE_DIR / "candidates.json"
    write_json(output, samples)
    print(f"[generate] {len(samples)} ca ứng viên → {output}; bỏ {len(SKIPPED_OUTPUTS)} lượt vượt trần token", flush=True)
    await client.close()
    return output


# --------------------------------------------------------------------------- bước validate


def vietnamese_mark_ratio(text: str) -> float:
    """Tỷ lệ chữ cái mang dấu thanh/dấu mũ của tiếng Việt (sau tách tổ hợp NFD) trên tổng chữ cái."""

    letters = [ch for ch in unicodedata.normalize("NFC", text) if ch.isalpha()]
    if not letters:
        return 0.0
    marked = sum(
        1 for ch in letters if ch in "đĐ" or len(unicodedata.normalize("NFD", ch)) > 1
    )
    return marked / len(letters)


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", unicodedata.normalize("NFC", text).casefold()))


def deterministic_checks(candidate: dict[str, Any], text_to_id: dict[str, str]) -> tuple[list[str], list[str]]:
    """Trả (ID đoạn chuẩn, danh sách lý do loại) bằng các kiểm tra không cần LLM."""

    from src.agent.safety_policy import evaluate_safety

    reasons: list[str] = []
    query = str(candidate.get("user_input") or "").strip()
    reference = str(candidate.get("reference") or "").strip()
    contexts = [str(c).strip() for c in candidate.get("reference_contexts") or []]
    ids = [text_to_id.get(context) for context in contexts]
    if not query or not reference or not contexts:
        reasons.append("thiếu câu hỏi, đáp án hoặc đoạn nguồn")
    if any(item is None for item in ids):
        reasons.append("đoạn nguồn không khớp đoạn nào trong kho")
    if vietnamese_mark_ratio(query) < MIN_VIETNAMESE_MARK_RATIO:
        reasons.append("câu hỏi không phải tiếng Việt")
    if vietnamese_mark_ratio(reference) < MIN_VIETNAMESE_MARK_RATIO:
        reasons.append("đáp án chuẩn không phải tiếng Việt")
    if evaluate_safety(query) is not None:
        reasons.append("câu hỏi kích hoạt luật an toàn (thuộc nhóm phải từ chối)")
    return [item for item in dict.fromkeys(ids) if item], reasons


async def reference_faithfulness(metric: Any, question: str, reference: str, contexts: list[str]) -> float:
    """Faithfulness của đáp án chuẩn trên đoạn nguồn: trung vị của ``JUDGE_REPEATS`` lần chấm như bộ đánh giá."""

    from statistics import median

    from evaluation.scoring import JUDGE_REPEATS

    samples = []
    for _ in range(JUDGE_REPEATS["faithfulness"]):
        value = await metric.ascore(user_input=question, response=reference, retrieved_contexts=contexts)
        samples.append(float(value.value))
    return round(median(samples), 4)


async def validate_candidates() -> Path:
    from evaluation.scoring import DEFAULT_JUDGE_MODEL, build_embeddings, build_judge, build_metrics

    candidates = read_json(CACHE_DIR / "candidates.json")
    text_to_id = {chunk["text"]: chunk["chunk_id"] for chunk in load_knowledge_chunks()}
    output = CACHE_DIR / "validated.json"
    done = {item["candidate_id"]: item for item in read_json(output)} if output.is_file() else {}
    judge, http_client = build_judge(DEFAULT_JUDGE_MODEL)
    faithfulness = build_metrics(judge, build_embeddings())["faithfulness"]
    # Câu hỏi bộ dev cũng tính là "đã có", để tinh chỉnh trên bộ dev không làm lộ benchmark. Không so với
    # benchmark.json: đó là đầu ra của chính bước này, so vào thì lần dựng lại loại mọi ca cũ.
    kept_tokens: list[tuple[str, set[str]]] = [
        (f"bộ dev {case['case_id']}", _tokens(case["user_input"]))
        for case in read_json(DEV_DATASET_PATH)["cases"]
    ]
    results: list[dict[str, Any]] = []
    try:
        for candidate in candidates:
            cid = candidate["candidate_id"]
            if cid in done:
                result = done[cid]
            else:
                ids, reasons = deterministic_checks(candidate, text_to_id)
                score = None
                if not reasons:
                    try:
                        score = await reference_faithfulness(
                            faithfulness,
                            candidate["user_input"],
                            candidate["reference"],
                            list(candidate["reference_contexts"]),
                        )
                    except Exception as exc:  # Judge lỗi: giữ lại lý do để chạy lại
                        reasons.append(f"Judge lỗi: {type(exc).__name__}")
                    if score is not None and score < 1.0:
                        reasons.append(f"đáp án chuẩn có mệnh đề ngoài đoạn nguồn (faithfulness={score})")
                result = {**candidate, "reference_context_ids": ids, "reference_faithfulness": score,
                          "auto_rejections": reasons}
            if not result["auto_rejections"]:
                tokens = _tokens(result["user_input"])
                duplicate = next(
                    (other for other, seen in kept_tokens
                     if len(tokens & seen) / max(1, len(tokens | seen)) >= DUPLICATE_JACCARD),
                    None,
                )
                if duplicate:
                    result = {**result, "auto_rejections": [f"trùng câu hỏi với {duplicate}"]}
                else:
                    kept_tokens.append((cid, tokens))
            results.append(result)
            write_json(output, results)
            status = "giữ" if not result["auto_rejections"] else "; ".join(result["auto_rejections"])
            print(f"[validate] {cid}: {status}", flush=True)
    finally:
        await http_client.aclose()
    kept = sum(1 for item in results if not item["auto_rejections"])
    print(f"[validate] qua kiểm tra tự động {kept}/{len(results)} ca", flush=True)
    return output


# --------------------------------------------------------------------------- bước assemble


ABSTAIN_PATH = DATASETS_DIR / "abstain_cases.json"
MULTI_TURN_PATH = DATASETS_DIR / "multi_turn_cases.json"


def multi_turn_checks(case: dict[str, Any], chunks: dict[str, dict[str, Any]], dev_ids: set[str]) -> list[str]:
    """Kiểm tra tất định cho một ca nhiều lượt viết tay; trả danh sách lý do không đạt."""

    from src.agent.safety_policy import evaluate_safety

    reasons: list[str] = []
    ids = list(case.get("reference_context_ids") or [])
    history = case.get("conversation_history") or []
    if not ids or any(chunk_id not in chunks for chunk_id in ids):
        reasons.append("đoạn chuẩn không có trong kho đang kích hoạt")
    if set(ids) & dev_ids:
        reasons.append("dùng chung đoạn chuẩn với bộ dev")
    if not history or not case.get("standalone_question"):
        reasons.append("thiếu lịch sử hội thoại hoặc standalone_question")
    for field in ("user_input", "standalone_question", "reference"):
        if vietnamese_mark_ratio(str(case.get(field) or "")) < MIN_VIETNAMESE_MARK_RATIO:
            reasons.append(f"{field} không phải tiếng Việt")
    for text in (case.get("user_input"), case.get("standalone_question"), *(t["content"] for t in history)):
        if evaluate_safety(str(text or "")) is not None:
            reasons.append("có lượt kích hoạt luật an toàn (thuộc nhóm phải từ chối)")
            break
    return reasons


async def validate_multi_turn() -> None:
    """Kiểm tra ca nhiều lượt và ghi Faithfulness của đáp án chuẩn vào ``multi_turn_cases.json``."""

    from evaluation.scoring import DEFAULT_JUDGE_MODEL, build_embeddings, build_judge, build_metrics

    payload = read_json(MULTI_TURN_PATH)
    chunks = {chunk["chunk_id"]: chunk for chunk in load_knowledge_chunks()}
    dev_ids = _dev_gold_chunk_ids()
    judge, http_client = build_judge(DEFAULT_JUDGE_MODEL)
    faithfulness = build_metrics(judge, build_embeddings())["faithfulness"]
    failed: list[str] = []
    try:
        for case in payload["cases"]:
            reasons = multi_turn_checks(case, chunks, dev_ids)
            score = None
            if not reasons:
                score = await reference_faithfulness(
                    faithfulness,
                    case["standalone_question"],
                    case["reference"],
                    [chunks[i]["text"] for i in case["reference_context_ids"]],
                )
                if score < 1.0:
                    reasons.append(f"đáp án chuẩn có mệnh đề ngoài đoạn nguồn (faithfulness={score})")
            case["reference_faithfulness"] = score
            if reasons:
                failed.append(case["case_id"])
            print(f"[validate-multi-turn] {case['case_id']}: {'; '.join(reasons) or f'giữ (faithfulness={score})'}",
                  flush=True)
            write_json(MULTI_TURN_PATH, payload)
    finally:
        await http_client.aclose()
    if failed:
        raise RuntimeError(f"{len(failed)} ca nhiều lượt chưa đạt: {failed}")


def _multi_turn_cases(chunks: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Ca nhiều lượt đã qua ``validate-multi-turn`` (đáp án chuẩn có Faithfulness bằng 1)."""

    cases = read_json(MULTI_TURN_PATH)["cases"]
    pending = [case["case_id"] for case in cases if case.get("reference_faithfulness") != 1.0]
    if pending:
        raise RuntimeError(f"Ca nhiều lượt chưa qua validate-multi-turn: {pending}")
    return [
        {
            **{key: value for key, value in case.items() if key != "reference_faithfulness"},
            "source_ids": sorted({chunks[i]["source_id"] for i in case["reference_context_ids"]}),
            "provenance": {"generator": "hand_written", "reference_faithfulness": case["reference_faithfulness"]},
        }
        for case in cases
    ]


def _case_from_candidate(item: dict[str, Any], case_id: str, chunks: dict[str, dict[str, Any]]) -> dict[str, Any]:
    ids = list(item["reference_context_ids"])
    return {
        "case_id": case_id,
        "category": item.get("synthesizer_name") or "ragas_generated",
        "dialogue_type": "single_turn",
        "expected_behavior": "answer",
        "user_input": item["user_input"].strip(),
        "reference": item["reference"].strip(),
        "reference_context_ids": ids,
        "source_ids": sorted({chunks[i]["source_id"] for i in ids}),
        "provenance": {
            "generator": "ragas_testset",
            "candidate_id": item["candidate_id"],
            "generator_model": GENERATOR_MODEL,
            "persona": item.get("persona_name"),
            "query_style": item.get("query_style"),
            "query_length": item.get("query_length"),
            "reference_faithfulness": item.get("reference_faithfulness"),
        },
    }


def apply_rewrites(cases: list[dict[str, Any]], rewrites: dict[str, str]) -> list[dict[str, Any]]:
    """Thay câu hỏi theo mục ``rewrite`` của bản duyệt, giữ câu gốc trong ``provenance``.

    RAGAS dựng câu hỏi dài (``QueryLength.LONG``, trung vị 367 ký tự) kèm phần tự giới thiệu, trong
    khi câu hỏi thật trên web dài nhất 143 ký tự. Câu viết lại giữ nguyên mọi ý mà đáp án chuẩn trả
    lời và kiểu viết (``query_style``), nên đáp án chuẩn và đoạn chuẩn không đổi.
    """

    from src.agent.safety_policy import evaluate_safety

    result = []
    for case in cases:
        new = rewrites.get(case["provenance"].get("candidate_id", ""))
        if new and new != case["user_input"]:
            # Câu viết lại phải qua cùng kiểm tra tất định như câu do RAGAS sinh.
            if evaluate_safety(new) is not None or vietnamese_mark_ratio(new) < MIN_VIETNAMESE_MARK_RATIO:
                raise ValueError(f"{case['case_id']}: câu viết lại kích hoạt luật an toàn hoặc không phải tiếng Việt.")
            case = {
                **case,
                "user_input": new,
                "provenance": {**case["provenance"], "original_user_input": case["user_input"]},
            }
        result.append(case)
    return result


def cases_digest(cases: list[dict[str, Any]]) -> str:
    return hashlib.sha256(json.dumps(cases, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def select_answer_cases(kept: list[dict[str, Any]], size: int) -> list[dict[str, Any]]:
    """Chọn ``size`` ca theo đúng tỷ lệ loại câu hỏi trong ``QUERY_DISTRIBUTION``, thiếu loại nào thì bù loại khác."""

    by_type: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in kept:
        by_type[item.get("synthesizer_name") or ""].append(item)
    chosen = [item for name, weight in QUERY_DISTRIBUTION.items() for item in by_type[name][: round(size * weight)]]
    chosen_ids = {item["candidate_id"] for item in chosen}
    chosen += [item for item in kept if item["candidate_id"] not in chosen_ids][: size - len(chosen)]
    return sorted(chosen[:size], key=lambda item: item["candidate_id"])


def assemble(answer_size: int) -> None:
    """Ghi ``evaluation/datasets/benchmark.json``: ca trả lời đã qua kiểm tra và không bị loại khi duyệt + ca từ chối."""

    from src.knowledge.versioning import resolve_active_knowledge_build_id

    validated = read_json(CACHE_DIR / "validated.json")
    review = read_json(REVIEW_PATH) if REVIEW_PATH.is_file() else {}
    dropped = review.get("drop", {})
    kept = [item for item in validated if not item["auto_rejections"] and item["candidate_id"] not in dropped]
    if len(kept) < answer_size:
        raise RuntimeError(f"Chỉ có {len(kept)} ca trả lời đạt, cần {answer_size}.")
    chunks = {chunk["chunk_id"]: chunk for chunk in load_knowledge_chunks()}
    answers = apply_rewrites(
        [
            _case_from_candidate(item, f"GEN-{index:03d}", chunks)
            for index, item in enumerate(select_answer_cases(kept, answer_size), 1)
        ],
        review.get("rewrite", {}),
    )
    multi_turn = _multi_turn_cases(chunks)
    abstain = read_json(ABSTAIN_PATH)["cases"]
    cases = answers + multi_turn + abstain
    write_json(DATASET_PATH, {
        "dataset_name": "acne_advisor_ragas_benchmark",
        "version": f"ragas_testset_{SEED}",
        "language": "vi",
        "knowledge_build_id": resolve_active_knowledge_build_id(),
        "cases_sha256": cases_digest(cases),
        "description": (
            f"{len(answers)} ca trả lời một lượt sinh bằng RAGAS TestsetGenerator ({GENERATOR_MODEL}) trên đoạn kho "
            "tri thức phân tầng theo nguồn, qua kiểm tra tự động (tiếng Việt, ánh xạ ID đoạn, không kích hoạt luật "
            "an toàn, không trùng bộ dev, Faithfulness của đáp án chuẩn bằng 1) và đọc duyệt từng ca, câu hỏi dài "
            "được viết gọn lại theo cách người dùng hỏi; "
            f"{len(multi_turn)} ca hội thoại nhiều lượt viết tay qua cùng các kiểm tra; "
            f"{len(abstain)} ca phải từ chối viết tay. Không chung đoạn chuẩn với bộ dev."
        ),
        "cases": cases,
    })
    print(f"[assemble] benchmark.json: {len(answers)} ca một lượt + {len(multi_turn)} ca nhiều lượt "
          f"+ {len(abstain)} ca từ chối", flush=True)


def main() -> None:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("generate", "validate", "validate-multi-turn", "assemble"))
    parser.add_argument("--candidates", type=int, default=120)
    parser.add_argument("--answer-cases", type=int, default=80)
    args = parser.parse_args()
    if args.stage == "generate":
        asyncio.run(generate_candidates(args.candidates))
    elif args.stage == "validate":
        asyncio.run(validate_candidates())
    elif args.stage == "validate-multi-turn":
        asyncio.run(validate_multi_turn())
    else:
        assemble(args.answer_cases)


if __name__ == "__main__":
    main()
