"""HTTP client cho Ollama local với payload và retry do truncation có giới hạn.

Ollama thực thi model inference. Module chỉ đóng gói messages/options, đặt timeout
và thử lại tối đa một lần khi provider báo output bị cắt. Truncation retry này
khác provider retry trong resilience layer: nó dùng instruction rút gọn để lấy
một câu hoàn chỉnh, không retry lỗi network/status.
"""

import json
import logging
import os
import re
import httpx
from typing import Any

from src.quality.safe_fallback import sanitize_fallback_reason

logger = logging.getLogger(__name__)

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")


def _ollama_base_url() -> str:
    return (os.getenv("OLLAMA_BASE_URL") or OLLAMA_BASE_URL or "http://localhost:11434").rstrip("/")
_COMPACT_RETRY_INSTRUCTION = (
    "Câu trả lời trước đã bị cắt vì quá dài. Hãy trả lời lại từ đầu, ngắn gọn và hoàn chỉnh "
    "bằng tiếng Việt trong tối đa 160 từ. Giữ nguyên mọi yêu cầu về an toàn, thực thể, "
    "định dạng và số lượng mục của câu hỏi gốc; không mô tả quá trình suy luận."
)


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name, "").strip()
    if not value:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _duration_ms(value: Any) -> float | None:
    """Đổi duration nano-giây của Ollama sang mili-giây để log dễ đọc."""

    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return None
    return round(float(value) / 1_000_000, 3)


def _ollama_json_format(response_schema: object | None) -> Any | None:
    """Chuyển Pydantic/JSON schema sang tham số ``format`` của Ollama /api/chat."""
    if response_schema is None:
        return None
    # Schema riêng cho model local (nếu có) được ưu tiên, Gemini vẫn dùng schema gốc.
    ollama_json_schema = getattr(response_schema, "ollama_json_schema", None)
    if callable(ollama_json_schema):
        return ollama_json_schema()
    model_json_schema = getattr(response_schema, "model_json_schema", None)
    if callable(model_json_schema):
        return model_json_schema()
    if isinstance(response_schema, dict):
        return response_schema
    return "json"


def build_ollama_chat_payload(
    *,
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.2,
    response_schema: object | None = None,
) -> dict[str, Any]:
    """Tạo payload Ollama hữu hạn mà không log nội dung prompt.

    ``num_ctx`` mặc định 8192: prompt sinh câu trả lời dài nhất đo được khoảng 4.400
    token (≤ 10.000 ký tự bằng chứng) cộng 640 token đầu ra vẫn còn dư. ``num_gpu``
    (số lớp đưa lên GPU, tùy chọn ``OLLAMA_NUM_GPU``) dùng khi bộ ước lượng của Ollama
    quá dè dặt: trên RTX 3050 6 GB nó chỉ đưa 63% qwen3:8b lên GPU (~7 token/s), còn
    ép toàn bộ lớp lên GPU đạt ~20 token/s. Tham số theo tài liệu Modelfile của Ollama:
    https://github.com/ollama/ollama/blob/main/docs/modelfile.md#valid-parameters-and-values
    """

    effective_temp = (
        0.0
        if response_schema is not None and temperature == 0.0
        else _env_float("OLLAMA_TEMPERATURE", temperature)
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": False,
        "think": _env_bool("OLLAMA_THINK", False),
        "keep_alive": os.getenv("OLLAMA_KEEP_ALIVE", "30m").strip() or "30m",
        "options": {
            "num_predict": _env_int("OLLAMA_NUM_PREDICT", 640),
            "num_ctx": _env_int("OLLAMA_NUM_CTX", 8192),
            "temperature": effective_temp,
            "top_k": _env_int("OLLAMA_TOP_K", 20),
            "top_p": _env_float("OLLAMA_TOP_P", 0.9),
        },
    }
    num_gpu = _env_int("OLLAMA_NUM_GPU", -1)
    if num_gpu >= 0:
        payload["options"]["num_gpu"] = num_gpu
    json_format = _ollama_json_format(response_schema)
    if json_format is not None:
        payload["format"] = json_format
    return payload

async def list_ollama_models(timeout_seconds: float | None = None) -> list[str]:
    """Lấy tên model local; lỗi kết nối trả list rỗng để fallback bỏ qua Ollama."""
    if timeout_seconds is not None and timeout_seconds <= 0:
        return []
    try:
        timeout = timeout_seconds if timeout_seconds and timeout_seconds > 0 else 5.0
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{_ollama_base_url()}/api/tags")
            response.raise_for_status()
            data = response.json()
            models = [model.get("name") for model in data.get("models", [])]
            return models
    except Exception as e:
        logger.warning("Could not connect to Ollama to list models: %s", sanitize_fallback_reason(e))
        return []

async def generate_ollama_response(
    model: str,
    system_prompt: str | None,
    prompt: str,
    temperature: float = 0.2,
    request_timeout: float | None = None,
    response_schema: object | None = None,
) -> str:
    """Yêu cầu Ollama sinh text và thử rút gọn một lần nếu output bị cắt."""
    from src.agent.stream_events import (
        emit_stream_delta,
        emit_stream_reset,
        is_chat_stream_active,
    )

    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    use_live_stream = response_schema is None and is_chat_stream_active()
    base_url = _ollama_base_url()
    cumulative_input_tokens = 0
    cumulative_output_tokens = 0

    try:
        timeout = request_timeout or float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "160"))
        # Chặn ở một compact retry để output dài không tạo vòng request vô hạn.
        retry_attempts = max(0, min(_env_int("OLLAMA_TRUNCATION_RETRY_ATTEMPTS", 1), 1))
        attempt_messages = messages
        async with httpx.AsyncClient(timeout=timeout) as client:
            for attempt in range(retry_attempts + 1):
                payload = build_ollama_chat_payload(
                    model=model,
                    messages=attempt_messages,
                    temperature=temperature,
                    response_schema=response_schema,
                )
                if use_live_stream:
                    payload["stream"] = True
                    pieces: list[str] = []
                    data: dict[str, Any] = {}
                    think_resolved = False
                    pending_prefix = ""
                    emitted_delta = False
                    try:
                        async with client.stream("POST", f"{base_url}/api/chat", json=payload) as response:
                            response.raise_for_status()
                            async for raw_line in response.aiter_lines():
                                if not raw_line.strip():
                                    continue
                                frame = json.loads(raw_line)
                                piece = str((frame.get("message") or {}).get("content") or "")
                                if piece:
                                    pieces.append(piece)
                                    if not think_resolved:
                                        pending_prefix += piece
                                        stripped_leading = pending_prefix.lstrip()
                                        if stripped_leading.startswith("<think>"):
                                            if "</think>" in stripped_leading:
                                                after_think = re.sub(
                                                    r"^\s*<think>.*?</think>\s*",
                                                    "",
                                                    pending_prefix,
                                                    flags=re.DOTALL,
                                                )
                                                think_resolved = True
                                                pending_prefix = ""
                                                if after_think:
                                                    emitted_delta = True
                                                    emit_stream_delta(after_think)
                                        elif len(stripped_leading) >= 7 or not "<think>".startswith(stripped_leading):
                                            think_resolved = True
                                            emitted_delta = True
                                            emit_stream_delta(pending_prefix)
                                            pending_prefix = ""
                                    else:
                                        emitted_delta = True
                                        emit_stream_delta(piece)
                                if frame.get("done"):
                                    data = frame
                    except BaseException:
                        if emitted_delta:
                            emit_stream_reset()
                        raise
                    data["message"] = {"content": "".join(pieces)}
                else:
                    response = await client.post(f"{base_url}/api/chat", json=payload)
                    response.raise_for_status()
                    data = response.json()

                done_reason = data.get("done_reason")
                prompt_eval_count = data.get("prompt_eval_count")
                eval_count = data.get("eval_count")
                if (
                    isinstance(prompt_eval_count, int)
                    and isinstance(eval_count, int)
                    and prompt_eval_count >= 0
                    and eval_count >= 0
                ):
                    from src.observability.contracts import record_llm_token_usage

                    cumulative_input_tokens += prompt_eval_count
                    cumulative_output_tokens += eval_count
                    record_llm_token_usage(
                        input_tokens=cumulative_input_tokens,
                        output_tokens=cumulative_output_tokens,
                        total_tokens=cumulative_input_tokens + cumulative_output_tokens,
                    )
                num_predict = payload.get("options", {}).get("num_predict")
                truncated = str(done_reason or "").lower() in {"length", "num_predict", "context_length"}
                logger.info(
                    "Ollama generation completed: model=%s attempt=%s done_reason=%s "
                    "prompt_eval_count=%s eval_count=%s num_predict=%s truncated=%s total_duration_ms=%s "
                    "load_duration_ms=%s prompt_eval_duration_ms=%s eval_duration_ms=%s",
                    model,
                    attempt + 1,
                    done_reason,
                    prompt_eval_count,
                    eval_count,
                    num_predict,
                    truncated,
                    _duration_ms(data.get("total_duration")),
                    _duration_ms(data.get("load_duration")),
                    _duration_ms(data.get("prompt_eval_duration")),
                    _duration_ms(data.get("eval_duration")),
                )
                content = data.get("message", {}).get("content", "")
                if isinstance(content, str):
                    # Loại bỏ thẻ <think>...</think> (kể cả khi bị cắt dở chưa kịp đóng thẻ) nếu model local vẫn sinh ra.
                    content = re.sub(r"^\s*<think>.*?</think>\s*", "", content, flags=re.DOTALL)
                    content = re.sub(r"^\s*<think>.*", "", content, flags=re.DOTALL)
                if not truncated:
                    return content
                if attempt < retry_attempts:
                    if use_live_stream:
                        emit_stream_reset()
                    logger.warning(
                        "Ollama generation reached output limit; retrying once with a compact-answer instruction: model=%s",
                        model,
                    )
                    attempt_messages = [*messages, {"role": "user", "content": _COMPACT_RETRY_INSTRUCTION}]
                    continue
                return f"{content}\n...[truncated_generation]"
            # Lần thử cuối luôn return ở trên; dòng này chỉ để mọi nhánh đều kết thúc tường minh.
            raise RuntimeError("Ollama retry loop ended without a result.")
    except httpx.ConnectError:
        raise ConnectionError("Model local hiện chưa khả dụng. Hãy mở Ollama rồi thử lại.")
    except httpx.HTTPStatusError as e:
        if e.response.status_code == 404:
            raise ValueError(
                f"Model Ollama '{model}' chưa có trong runtime local. "
                "Hãy provision model theo hướng dẫn cấu hình của dự án rồi thử lại."
            )
        raise
