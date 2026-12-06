import logging

import pytest

from src.agent.llm import ollama_client
from src.agent.llm.ollama_client import build_ollama_chat_payload, generate_ollama_response


def test_ollama_payload_uses_bounded_generation_options(monkeypatch):
    monkeypatch.setenv("OLLAMA_THINK", "false")
    monkeypatch.setenv("OLLAMA_KEEP_ALIVE", "30m")
    monkeypatch.setenv("OLLAMA_NUM_PREDICT", "192")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setenv("OLLAMA_TEMPERATURE", "0.2")
    monkeypatch.setenv("OLLAMA_TOP_K", "20")
    monkeypatch.setenv("OLLAMA_TOP_P", "0.9")
    monkeypatch.delenv("OLLAMA_NUM_GPU", raising=False)

    payload = build_ollama_chat_payload(
        model="qwen3:8b",
        messages=[{"role": "user", "content": "mụn là gì?"}],
        temperature=0.7,
    )

    assert payload["model"] == "qwen3:8b"
    assert payload["stream"] is False
    assert payload["think"] is False
    assert payload["keep_alive"] == "30m"
    assert payload["options"] == {
        "num_predict": 192,
        "num_ctx": 4096,
        "temperature": 0.2,
        "top_k": 20,
        "top_p": 0.9,
    }
    assert "num_predict" not in {key for key in payload if key != "options"}


def test_ollama_payload_forwards_gpu_layers_only_when_configured(monkeypatch):
    messages = [{"role": "user", "content": "mụn là gì?"}]
    monkeypatch.delenv("OLLAMA_NUM_GPU", raising=False)
    monkeypatch.delenv("OLLAMA_NUM_CTX", raising=False)
    default = build_ollama_chat_payload(model="qwen3:8b", messages=messages)
    assert "num_gpu" not in default["options"]
    assert default["options"]["num_ctx"] == 8192

    monkeypatch.setenv("OLLAMA_NUM_GPU", "99")
    assert build_ollama_chat_payload(model="qwen3:8b", messages=messages)["options"]["num_gpu"] == 99


def test_ollama_payload_default_reserves_room_for_complete_structured_answers(monkeypatch):
    monkeypatch.delenv("OLLAMA_NUM_PREDICT", raising=False)

    payload = build_ollama_chat_payload(
        model="qwen3:8b",
        messages=[{"role": "user", "content": "So sánh adapalene và benzoyl peroxide."}],
    )

    assert payload["options"]["num_predict"] == 640


class _FakeResponse:
    def __init__(self, payload):
        self._payload = payload

    def raise_for_status(self):
        return None

    def json(self):
        return self._payload


class _FakeAsyncClient:
    responses = []
    posted_payloads = []

    def __init__(self, *, timeout):
        self.timeout = timeout

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return False

    async def post(self, _url, *, json):
        self.posted_payloads.append(json)
        return _FakeResponse(self.responses.pop(0))


@pytest.mark.asyncio
async def test_ollama_retries_one_compact_generation_after_truncation(monkeypatch):
    _FakeAsyncClient.responses = [
        {"done_reason": "length", "eval_count": 640, "message": {"content": "Dở dang"}},
        {"done_reason": "stop", "eval_count": 98, "message": {"content": "Câu trả lời hoàn chỉnh."}},
    ]
    _FakeAsyncClient.posted_payloads = []
    monkeypatch.setenv("OLLAMA_TRUNCATION_RETRY_ATTEMPTS", "1")
    monkeypatch.setattr(ollama_client.httpx, "AsyncClient", _FakeAsyncClient)

    answer = await generate_ollama_response("qwen3:8b", "System", "Câu hỏi gốc")

    assert answer == "Câu trả lời hoàn chỉnh."
    assert len(_FakeAsyncClient.posted_payloads) == 2
    assert _FakeAsyncClient.posted_payloads[0]["messages"][0] == {
        "role": "system",
        "content": "System",
    }
    assert _FakeAsyncClient.posted_payloads[0]["messages"][1]["role"] == "user"
    assert _FakeAsyncClient.posted_payloads[1]["messages"][-1]["content"] == ollama_client._COMPACT_RETRY_INSTRUCTION


@pytest.mark.asyncio
async def test_ollama_marks_output_truncated_after_the_single_retry(monkeypatch):
    _FakeAsyncClient.responses = [
        {"done_reason": "length", "eval_count": 640, "message": {"content": "Lần một"}},
        {"done_reason": "num_predict", "eval_count": 640, "message": {"content": "Lần hai"}},
    ]
    _FakeAsyncClient.posted_payloads = []
    monkeypatch.setenv("OLLAMA_TRUNCATION_RETRY_ATTEMPTS", "1")
    monkeypatch.setattr(ollama_client.httpx, "AsyncClient", _FakeAsyncClient)

    answer = await generate_ollama_response("qwen3:8b", None, "Câu hỏi gốc")

    assert answer == "Lần hai\n...[truncated_generation]"
    assert len(_FakeAsyncClient.posted_payloads) == 2


@pytest.mark.asyncio
async def test_ollama_logs_native_provider_durations_in_milliseconds(monkeypatch, caplog):
    _FakeAsyncClient.responses = [
        {
            "done_reason": "stop",
            "eval_count": 2,
            "total_duration": 12_000_000,
            "load_duration": 3_000_000,
            "prompt_eval_duration": 4_000_000,
            "eval_duration": 5_000_000,
            "message": {"content": "OK"},
        }
    ]
    _FakeAsyncClient.posted_payloads = []
    monkeypatch.setenv("OLLAMA_TRUNCATION_RETRY_ATTEMPTS", "0")
    monkeypatch.setattr(ollama_client.httpx, "AsyncClient", _FakeAsyncClient)

    with caplog.at_level(logging.INFO):
        answer = await generate_ollama_response("qwen3:8b", None, "Return OK")

    assert answer == "OK"
    assert "total_duration_ms=12.0" in caplog.text
    assert "load_duration_ms=3.0" in caplog.text
    assert "prompt_eval_duration_ms=4.0" in caplog.text
    assert "eval_duration_ms=5.0" in caplog.text


def test_ollama_decision_schema_binds_each_action_to_its_legal_fields():
    from src.agent.action_decision import AgentDecision
    from src.agent.action_policy import LEGAL_REASONS_BY_ACTION

    schema = ollama_client._ollama_json_format(AgentDecision)
    assert isinstance(schema, dict)
    branches = {b["properties"]["action"]["const"]: b["properties"] for b in schema["anyOf"]}

    assert set(branches) == set(LEGAL_REASONS_BY_ACTION)
    # Retry bắt buộc có query và missing_evidence; generate bắt buộc trích ít nhất một evidence.
    assert branches["retry"]["retrieval_query"] == {"type": "string", "minLength": 3, "maxLength": 300}
    assert branches["retry"]["missing_evidence"]["type"] == "string"
    assert branches["generate"]["direct_supporting_evidence_ids"]["minItems"] == 1
    assert branches["abstain"]["retrieval_query"] == {"type": "null"}
    for action, props in branches.items():
        assert set(props["reason_code"]["enum"]) == LEGAL_REASONS_BY_ACTION[action]
    # Gemini vẫn nhận schema Pydantic gốc.
    assert "anyOf" not in AgentDecision.model_json_schema()


def test_ollama_decision_schema_only_allows_visible_evidence_ids():
    from src.agent.action_decision import AgentDecision, _OllamaDecisionFormat

    schema = _OllamaDecisionFormat(["e1", "e2", "e1", ""]).ollama_json_schema()
    generate = next(b for b in schema["anyOf"] if b["properties"]["action"]["const"] == "generate")
    assert generate["properties"]["direct_supporting_evidence_ids"]["items"] == {"enum": ["e1", "e2"]}
    # Chưa có bằng chứng thì model không thể chọn generate.
    actions = {b["properties"]["action"]["const"] for b in AgentDecision.ollama_json_schema([])["anyOf"]}
    assert actions == {"retrieve", "retry", "abstain"}

