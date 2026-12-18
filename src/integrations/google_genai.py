"""Adapter duy nhất giữa project và Google GenAI SDK.

Project chuẩn bị request, kiểm shape/dimension và chuẩn hóa exception tại đây;
Google provider mới thực thi model inference/embedding. Các module khác nên gọi
adapter thay vì cấu hình SDK global để timeout và error contract nhất quán.
"""

from __future__ import annotations

import asyncio
import math
import logging
import os
import threading
import weakref
from collections.abc import Mapping, Sequence
from typing import Any, cast

from google import genai
from google.genai import errors, types

from src.resilience.exceptions import (
    PermanentProviderError,
    ProviderQuotaError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)

GOOGLE_GENAI_SDK_VERSION = "google_genai_sdk_v1"
logger = logging.getLogger(__name__)


def _log_token_usage(response: Any, model_name: str) -> None:
    """Operational counters only; never record prompts, answers or credentials."""
    from src.observability.contracts import record_llm_token_usage

    usage = _get_field(response, "usage_metadata")
    prompt = _get_field(usage, "prompt_token_count")
    total = _get_field(usage, "total_token_count")
    if isinstance(prompt, int) and isinstance(total, int) and total >= prompt >= 0:
        output_tokens = total - prompt
        record_llm_token_usage(
            input_tokens=prompt,
            output_tokens=output_tokens,
            total_tokens=total,
        )
        thoughts = _get_field(usage, "thoughts_token_count")
        logger.info(
            "Google token usage: model=%s input_tokens=%d output_tokens_including_thinking=%d thinking_tokens=%s",
            model_name,
            prompt,
            output_tokens,
            thoughts if isinstance(thoughts, int) else 0,
        )


def get_google_api_key(api_key: str | None = None) -> str:
    key = (api_key if api_key is not None else os.getenv("GOOGLE_API_KEY", "")).strip()
    if not key:
        raise PermanentProviderError("GOOGLE_API_KEY is not configured.")
    return key


def build_google_genai_client(
    *,
    api_key: str | None = None,
    timeout_seconds: float | None = None,
) -> genai.Client:
    """Tạo client tường minh và để retry cho resilience layer của project."""

    retry_options = types.HttpRetryOptions(attempts=1)
    timeout_ms = None
    if timeout_seconds and timeout_seconds > 0:
        timeout_ms = max(1, int(timeout_seconds * 1000))
    http_options = types.HttpOptions(timeout=timeout_ms, retry_options=retry_options)
    return genai.Client(api_key=get_google_api_key(api_key), http_options=http_options)


# Client dùng chung trong process. Mỗi ``genai.Client`` giữ một connection pool httpx;
# tạo client mới cho từng lời gọi buộc mỗi request phải bắt tay TCP/TLS lại từ đầu.
# Đo thực tế trên máy dự án: embedding một câu hỏi mất ~2,1 s với client mới so với
# ~0,5 s khi dùng lại client; sinh văn bản ~1,8–2,7 s so với ~0,55 s. Tài liệu httpx
# khuyến nghị dùng lại Client để tận dụng connection pooling
# (https://www.python-httpx.org/advanced/clients/). Timeout vẫn áp riêng cho từng
# request qua ``http_options`` trong config, nên dùng chung client không làm mất
# deadline của từng lời gọi.
_SHARED_SYNC_CLIENTS: dict[str, genai.Client] = {}
# httpx.AsyncClient gắn với event loop tạo ra kết nối, nên client async được giữ
# riêng theo từng loop; loop bị thu gom thì client của nó cũng được giải phóng.
_SHARED_ASYNC_CLIENTS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[str, genai.Client]
] = weakref.WeakKeyDictionary()
_SHARED_CLIENTS_LOCK = threading.Lock()


def shared_google_genai_client(*, api_key: str | None = None) -> genai.Client:
    """Trả client đồng bộ dùng chung cho API key hiện hành (dùng cho embedding)."""

    key = get_google_api_key(api_key)
    with _SHARED_CLIENTS_LOCK:
        client = _SHARED_SYNC_CLIENTS.get(key)
        if client is None:
            client = build_google_genai_client(api_key=key)
            _SHARED_SYNC_CLIENTS[key] = client
        return client


def shared_async_google_genai_client(*, api_key: str | None = None) -> genai.Client:
    """Trả client dùng chung cho event loop đang chạy (dùng cho ``client.aio``)."""

    key = get_google_api_key(api_key)
    loop = asyncio.get_running_loop()
    with _SHARED_CLIENTS_LOCK:
        per_loop = _SHARED_ASYNC_CLIENTS.setdefault(loop, {})
        client = per_loop.get(key)
        if client is None:
            client = build_google_genai_client(api_key=key)
            per_loop[key] = client
        return client


async def close_shared_google_genai_clients() -> None:
    """Đóng các client dùng chung khi FastAPI tắt; lỗi đóng không chặn shutdown."""

    with _SHARED_CLIENTS_LOCK:
        sync_clients = list(_SHARED_SYNC_CLIENTS.values())
        _SHARED_SYNC_CLIENTS.clear()
        loop = asyncio.get_running_loop()
        async_clients = list((_SHARED_ASYNC_CLIENTS.pop(loop, None) or {}).values())
    for client in async_clients:
        try:
            await client.aio.aclose()
        except Exception as exc:
            logger.debug("Closing shared async Google GenAI client failed: %s", exc.__class__.__name__)
    for client in sync_clients:
        try:
            client.close()
        except Exception as exc:
            logger.debug("Closing shared Google GenAI client failed: %s", exc.__class__.__name__)


def _request_http_options(request_timeout: float | None) -> types.HttpOptions:
    """Timeout và retry riêng cho một request; retry thuộc resilience layer của dự án."""

    timeout_ms = None
    if request_timeout and request_timeout > 0:
        timeout_ms = max(1, int(request_timeout * 1000))
    return types.HttpOptions(timeout=timeout_ms, retry_options=types.HttpRetryOptions(attempts=1))


def _generation_config(
    *,
    model_name: str,
    temperature: float,
    system_prompt: str | None = None,
    response_schema: Any | None = None,
    request_timeout: float | None = None,
) -> types.GenerateContentConfig:
    kwargs: dict[str, Any] = {
        "http_options": _request_http_options(request_timeout),
    }
    # Họ Gemini 3 (model chính và các model dự phòng 3.x): Google khuyến nghị giữ temperature
    # mặc định 1.0; đặt thấp hơn có thể gây lặp hoặc giảm chất lượng suy luận (Gemini 3
    # developer guide, mục Temperature). Chỉ model đời cũ hơn mới nhận temperature của caller.
    if not model_name.startswith("gemini-3"):
        kwargs["temperature"] = temperature
    if system_prompt:
        kwargs["system_instruction"] = system_prompt
    if response_schema is not None:
        kwargs["response_mime_type"] = "application/json"
        kwargs["response_schema"] = response_schema
    # Bước chọn action (có schema JSON) và bước sinh câu trả lời đặt mức suy luận riêng. Phải đặt
    # tường minh: mặc định của 3.5 Flash-Lite là "minimal" cho mọi lời gọi (tài liệu Gemini
    # thinking), nên không đặt thì bước sinh câu trả lời cũng gần như không suy luận.
    if model_name.startswith("gemini-3"):
        level = gemini_thinking_level("decision" if response_schema is not None else "answer")
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=getattr(types.ThinkingLevel, level.upper())
        )
    elif model_name.startswith("gemini-2.5") and response_schema is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
    return types.GenerateContentConfig(**kwargs)


# Mức suy luận Gemini 3 hỗ trợ (https://ai.google.dev/gemini-api/docs/thinking). Token suy luận tính
# phí như token đầu ra và làm tăng độ trễ, nhưng không làm tăng số request.
GEMINI_THINKING_LEVELS = ("minimal", "low", "medium", "high")
# Đo 18/12/2026 trên 6 ca × 2 lần × 4 mức (3.5 Flash-Lite):
# - Bước sinh: minimal/low suy luận sai điều kiện tuổi ở MT-05 (thuốc chấp thuận từ 12 tuổi cho trẻ
#   11 tuổi), medium/high trả lời đúng. Medium thêm ~760 token suy luận và ~6 s/câu; high ~990 token,
#   chậm nhất 30 s, không tốt hơn medium trên mẫu này.
# - Bước quyết định: mức cao hơn không làm quyết định ổn định hơn (GEN-012 vẫn đổi giữa các lần) nên
#   giữ minimal để không tăng độ trễ.
GEMINI_THINKING_DEFAULTS = {"decision": "minimal", "answer": "medium"}


def gemini_thinking_level(step: str) -> str:
    """Mức suy luận của ``step`` ("decision" hoặc "answer") từ biến môi trường, sai giá trị thì dùng mặc định."""

    default = GEMINI_THINKING_DEFAULTS[step]
    name = f"GEMINI_{step.upper()}_THINKING_LEVEL"
    raw = os.getenv(name, default).strip().lower()
    if raw in GEMINI_THINKING_LEVELS:
        return raw
    logger.warning("%s=%r không hợp lệ, dùng %s", name, raw, default)
    return default


async def generate_text_async(
    *,
    prompt: str,
    system_prompt: str | None,
    model_name: str,
    temperature: float,
    request_timeout: float | None = None,
    response_schema: Any | None = None,
    client: Any | None = None,
) -> str | None:
    """Sinh text qua async Google GenAI client và chuẩn hóa lỗi provider.

    Khi request đang mở kênh SSE (``is_chat_stream_active()``) và đây là lời gọi
    sinh văn bản câu trả lời (``response_schema is None``), hàm tự động dùng
    ``generate_content_stream`` để đẩy từng cụm từ thời gian thực về trình duyệt,
    đồng thời vẫn ghép đầy đủ bản nháp trả về cho ``answer_verifier`` hậu kiểm.
    """
    from src.agent.stream_events import (
        emit_stream_delta,
        emit_stream_reset,
        is_chat_stream_active,
    )

    use_live_stream = (
        response_schema is None
        and client is None
        and is_chat_stream_active()
    )
    emitted_any_delta = False

    async def _call() -> Any:
        nonlocal emitted_any_delta
        if emitted_any_delta:
            emit_stream_reset()
            emitted_any_delta = False
        active_client = client or shared_async_google_genai_client()
        try:
            config = _generation_config(
                model_name=model_name,
                temperature=temperature,
                system_prompt=system_prompt,
                response_schema=response_schema,
                request_timeout=request_timeout,
            )
            if use_live_stream and hasattr(active_client.aio.models, "generate_content_stream"):
                stream = await active_client.aio.models.generate_content_stream(
                    model=model_name,
                    contents=prompt,
                    config=config,
                )
                pieces: list[str] = []
                last_chunk: Any = None
                async for chunk in stream:
                    last_chunk = chunk
                    piece = extract_response_text(chunk)
                    if piece:
                        pieces.append(piece)
                        emitted_any_delta = True
                        emit_stream_delta(piece)
                if last_chunk is not None:
                    _log_token_usage(last_chunk, model_name)
                return "".join(pieces) if pieces else None

            return await active_client.aio.models.generate_content(
                model=model_name,
                contents=prompt,
                config=config,
            )
        except BaseException:
            if emitted_any_delta:
                emit_stream_reset()
                emitted_any_delta = False
            raise

    try:
        if request_timeout and request_timeout > 0:
            async with asyncio.timeout(request_timeout):
                response = await _call()
        else:
            response = await _call()
        if isinstance(response, str) or response is None:
            return response
        _log_token_usage(response, model_name)
        return extract_response_text(response)
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        raise normalize_google_genai_exception(exc) from exc


def extract_response_text(response: Any) -> str | None:
    """Đọc text an toàn từ Google GenAI response hoặc test double tương đương."""

    try:
        text = getattr(response, "text")
    except Exception:
        return None
    if isinstance(text, str):
        return text
    return None


def embed_texts_sync(
    texts: list[str],
    *,
    model_name: str,
    task_type: str | None,
    expected_dimensions: int,
    output_dimensions: int | None = None,
    api_key: str | None = None,
    client: Any | None = None,
    request_timeout: float | None = None,
) -> list[list[float]]:
    """Yêu cầu provider embed một batch rồi kiểm count/dimension từng vector.

    Một ``Content`` được tạo cho mỗi text để giữ đúng batch contract của SDK;
    project không tự tính embedding vector trong hàm này.
    """

    if not texts:
        return []
    try:
        active_client = client or shared_google_genai_client(api_key=api_key)
        config_kwargs: dict[str, Any] = {"http_options": _request_http_options(request_timeout)}
        if output_dimensions is not None:
            config_kwargs["output_dimensionality"] = output_dimensions
        if task_type is not None and not model_name.endswith("gemini-embedding-2"):
            config_kwargs["task_type"] = task_type
        response = active_client.models.embed_content(
            model=model_name,
            # SDK gom list[str] thành một Content có nhiều Parts; batch embedding
            # cần một Content độc lập cho mỗi text để output count khớp input.
            contents=cast(
                types.ContentListUnion,
                [types.Content(parts=[types.Part(text=text)]) for text in texts],
            ),
            config=types.EmbedContentConfig(**config_kwargs),
        )
        vectors = extract_embedding_vectors(response, expected_count=len(texts))
        validate_embedding_vectors(vectors, expected_dimensions=expected_dimensions)
        return vectors
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        normalized = normalize_google_genai_exception(exc)
        if normalized is exc:
            raise
        raise normalized from exc


def extract_embedding_vectors(response: Any, *, expected_count: int) -> list[list[float]]:
    embeddings = _get_field(response, "embeddings")
    if embeddings is None:
        # Test double có thể dùng dict shape tương đương tại adapter boundary.
        legacy = _get_field(response, "embedding")
        if legacy is not None:
            embeddings = legacy
    if embeddings is None:
        raise ValueError("Google GenAI embedding response is missing embeddings.")
    if not isinstance(embeddings, Sequence) or isinstance(embeddings, (str, bytes)):
        raise ValueError("Google GenAI embedding response has invalid embeddings shape.")
    if not embeddings:
        raise ValueError("Google GenAI embedding response returned no embeddings.")

    if embeddings and _looks_like_number_sequence(embeddings):
        vectors = [_coerce_vector(embeddings, index=0)]
    else:
        vectors = []
        for index, embedding in enumerate(embeddings):
            if isinstance(embedding, Mapping) and "values" in embedding:
                values = embedding.get("values")
            elif hasattr(embedding, "values"):
                values = getattr(embedding, "values")
            else:
                values = embedding
            vectors.append(_coerce_vector(values, index=index))

    if len(vectors) != expected_count:
        raise ValueError(
            f"Google GenAI embedding count mismatch: got {len(vectors)}, expected {expected_count}."
        )
    return vectors


def validate_embedding_vectors(
    vectors: list[list[float]],
    *,
    expected_dimensions: int,
) -> None:
    for index, vector in enumerate(vectors):
        if len(vector) != expected_dimensions:
            raise ValueError(
                f"Google GenAI embedding dimension mismatch at index {index}: "
                f"got {len(vector)}, expected {expected_dimensions}."
            )


def normalize_google_genai_exception(exc: Exception) -> Exception:
    """Map Google GenAI SDK exception sang exception contract của resilience layer."""

    if isinstance(
        exc,
        (PermanentProviderError, ProviderQuotaError, ProviderTimeoutError, ProviderUnavailableError),
    ):
        return exc
    if isinstance(exc, (asyncio.TimeoutError, TimeoutError)):
        return ProviderTimeoutError("Google GenAI request timed out.")
    if isinstance(exc, errors.APIError):
        code = exc.code or 0
        if code in {408, 504}:
            return ProviderTimeoutError(f"Google GenAI request timed out with HTTP {code}.")
        if code == 429 and _has_non_retryable_quota(exc):
            return ProviderQuotaError(
                "Google GenAI daily project quota is exhausted (HTTP 429)."
            )
        if code == 429 or code >= 500:
            return ProviderUnavailableError(
                f"Google GenAI provider returned retryable HTTP {code}."
            )
        if code in {400, 401, 403, 404, 422}:
            return PermanentProviderError(
                f"Google GenAI provider returned non-retryable HTTP {code}."
            )
    return exc


def _has_non_retryable_quota(exc: errors.APIError) -> bool:
    """Nhận diện quota dài hạn từ metadata, không phụ thuộc raw error text."""

    quota_ids = _collect_values_for_key(getattr(exc, "details", None), "quotaId")
    return any(
        "perday" in quota_id.lower() or "daily" in quota_id.lower()
        for quota_id in quota_ids
    )


def _collect_values_for_key(value: Any, key: str) -> list[str]:
    """Thu thập field đã chọn trong metadata lồng nhau của SDK."""

    if isinstance(value, Mapping):
        collected = [str(value[key])] if key in value and value[key] is not None else []
        for child in value.values():
            collected.extend(_collect_values_for_key(child, key))
        return collected
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        collected: list[str] = []
        for child in value:
            collected.extend(_collect_values_for_key(child, key))
        return collected
    return []


def _get_field(value: Any, name: str) -> Any:
    if isinstance(value, Mapping):
        return value.get(name)
    return getattr(value, name, None)


def _looks_like_number_sequence(value: Any) -> bool:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        return False
    return bool(value) and all(_is_real_number(item) for item in value)


def _coerce_vector(values: Any, *, index: int) -> list[float]:
    if values is None:
        raise ValueError(f"Google GenAI embedding at index {index} is missing values.")
    if not isinstance(values, Sequence) or isinstance(values, (str, bytes)):
        raise ValueError(f"Google GenAI embedding at index {index} has invalid values.")
    if not values:
        raise ValueError(f"Google GenAI embedding at index {index} has empty values.")

    vector: list[float] = []
    for item in values:
        if not _is_real_number(item):
            raise ValueError(f"Google GenAI embedding at index {index} has non-finite values.")
        number = float(item)
        if not math.isfinite(number):
            raise ValueError(f"Google GenAI embedding at index {index} has non-finite values.")
        vector.append(number)
    return vector


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


__all__ = [
    "GOOGLE_GENAI_SDK_VERSION",
    "build_google_genai_client",
    "close_shared_google_genai_clients",
    "embed_texts_sync",
    "extract_embedding_vectors",
    "extract_response_text",
    "generate_text_async",
    "normalize_google_genai_exception",
    "shared_async_google_genai_client",
    "shared_google_genai_client",
    "validate_embedding_vectors",
]
