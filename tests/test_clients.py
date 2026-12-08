import base64
import json

import pytest
from pydantic import BaseModel

from cellvoyager.llm import LLMRefusal, get_client, image_part, text_part
from tests.conftest import Recorder

PNG = base64.b64encode(b"\x89PNG fake image bytes").decode()


class Plan(BaseModel):
    hypothesis: str
    analysis_plan: list[str]
    summary: str = ""


PLAN_JSON = {"hypothesis": "h", "analysis_plan": ["a", "b"], "summary": "s"}


# ----- OpenAI ------------------------------------------------------------------------------


def _responses_body(text):
    return {
        "id": "resp_1", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-x",
        "output": [{
            "type": "message", "id": "msg_1", "status": "completed", "role": "assistant",
            "content": [{"type": "output_text", "text": text, "annotations": []}],
        }],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    }


def _chat_body(content, finish="stop"):
    return {
        "id": "c1", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": finish}],
    }


def _openai(spec, rec, monkeypatch):
    import openai

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = get_client(spec)
    client.client = openai.OpenAI(
        api_key="sk-test", base_url=client.client.base_url,
        http_client=openai.DefaultHttpxClient(transport=rec.transport()), max_retries=0,
    )
    return client


def test_openai_responses_text_and_images(monkeypatch):
    rec = Recorder((200, _responses_body("hello")))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    out = llm.complete([{"role": "user", "content": [text_part("look"), image_part(PNG)]}], system="sys")
    assert out == "hello"
    assert rec.requests[0].url.path == "/v1/responses"
    body = rec.body()
    assert body["instructions"] == "sys"
    assert body["store"] is False
    assert "temperature" not in body
    parts = body["input"][0]["content"]
    assert parts[0] == {"type": "input_text", "text": "look"}
    assert parts[1]["type"] == "input_image" and parts[1]["image_url"].startswith("data:image/png;base64,")


def test_openai_responses_structured(monkeypatch):
    rec = Recorder((200, _responses_body(json.dumps(PLAN_JSON))))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    plan = llm.complete_structured("make a plan", Plan, system="sys")
    assert plan == Plan(**PLAN_JSON)
    fmt = rec.body()["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True


def test_openai_refusal(monkeypatch):
    body = _responses_body("x")
    body["output"][0]["content"] = [{"type": "refusal", "refusal": "no"}]
    rec = Recorder((200, body))
    llm = _openai("openai/gpt-6.2-astra", rec, monkeypatch)
    with pytest.raises(LLMRefusal):
        llm.complete("hi")


def test_compatible_server_uses_chat_and_strips_think(monkeypatch):
    rec = Recorder((200, _chat_body("<think>hmm</think>answer")))
    llm = _openai("ollama/qwen3", rec, monkeypatch)
    assert llm.api == "chat"
    out = llm.complete([{"role": "user", "content": [text_part("q"), image_part(PNG)]}], system="sys")
    assert out == "answer"
    assert str(rec.requests[0].url) == "http://localhost:11434/v1/chat/completions"
    msgs = rec.body()["messages"]
    assert msgs[0] == {"role": "system", "content": "sys"}
    assert msgs[1]["content"][1]["type"] == "image_url"


def test_structured_falls_back_to_prompt_json_when_unsupported(monkeypatch):
    rec = Recorder(
        (400, {"error": {"message": "response_format json_schema not supported", "type": "invalid_request_error"}}),
        (200, _chat_body("not json at all")),
        (200, _chat_body("```json\n" + json.dumps(PLAN_JSON) + "\n```")),
        (200, _chat_body(json.dumps(PLAN_JSON))),
    )
    monkeypatch.setenv("OPENAI_COMPATIBLE_BASE_URL", "http://vllm:8000/v1")
    llm = _openai("openai-compatible/m", rec, monkeypatch)
    plan = llm.complete_structured("plan please", Plan)
    assert plan.analysis_plan == ["a", "b"]
    assert "response_format" in rec.body(0)
    # Fallback request carries the schema in the system prompt and retries with the error.
    assert "JSON Schema" in rec.body(1)["messages"][0]["content"]
    assert "not valid" in rec.body(2)["messages"][-1]["content"]
    # The endpoint is remembered as unsupported: next call goes straight to prompt mode.
    llm.complete_structured("again", Plan)
    assert "response_format" not in rec.body(3)


# ----- Anthropic -----------------------------------------------------------------------------


def _message(text, stop="end_turn", model="claude-sonnet-5-5"):
    return {
        "id": "msg_1", "type": "message", "role": "assistant", "model": model,
        "content": [{"type": "text", "text": text}], "stop_reason": stop, "stop_sequence": None,
        "usage": {"input_tokens": 1, "output_tokens": 1},
    }


def _anthropic(spec, rec, monkeypatch, base_url=None):
    import anthropic

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")
    client = get_client(spec, base_url=base_url)
    client.client = anthropic.Anthropic(
        api_key="sk-ant-test", base_url=str(client.client.base_url),
        http_client=anthropic.DefaultHttpxClient(transport=rec.transport()), max_retries=0,
    )
    return client


def test_anthropic_text_with_fallbacks_and_images(monkeypatch):
    rec = Recorder((200, _message("hi there")))
    llm = _anthropic("anthropic/claude-sonnet-5-5", rec, monkeypatch)
    out = llm.complete([{"role": "user", "content": [text_part("look"), image_part(PNG)]}], system="sys")
    assert out == "hi there"
    req = rec.requests[0]
    assert req.url.path == "/v1/messages"
    assert "server-side-fallback-2026-07-01" in req.headers.get("anthropic-beta", "")
    body = rec.body()
    assert body["fallbacks"] == "default"
    assert body["max_tokens"] == 16000
    assert body["system"] == "sys"
    assert [p["type"] for p in body["messages"][0]["content"]] == ["image", "text"]
    assert "temperature" not in body


def test_anthropic_structured_output_config(monkeypatch):
    rec = Recorder((200, _message(json.dumps(PLAN_JSON), model="claude-sonnet-4-6")))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    plan = llm.complete_structured("plan", Plan)
    assert plan.hypothesis == "h"
    body = rec.body()
    assert body["output_config"]["format"]["type"] == "json_schema"
    assert "fallbacks" not in body  # not a fallback-capable model


def test_anthropic_refusal(monkeypatch):
    msg = _message("")
    msg["stop_reason"] = "refusal"
    msg["stop_details"] = {"type": "refusal", "category": "bio", "explanation": "declined"}
    rec = Recorder((200, msg))
    llm = _anthropic("anthropic/claude-sonnet-4-6", rec, monkeypatch)
    with pytest.raises(LLMRefusal, match="bio"):
        llm.complete("x")


def test_anthropic_compatible_server_no_fallbacks_and_prompt_json(monkeypatch):
    rec = Recorder(
        (400, {"type": "error", "error": {"type": "invalid_request_error", "message": "output_config not supported"}}),
        (200, _message(json.dumps(PLAN_JSON), model="kimi")),
    )
    llm = _anthropic("anthropic/kimi-k3", rec, monkeypatch, base_url="http://localhost:11434")
    assert not llm.use_fallbacks
    plan = llm.complete_structured("plan", Plan)
    assert plan.summary == "s"
    assert "output_config" not in rec.body(1)
    assert str(rec.requests[0].url).startswith("http://localhost:11434/v1/messages")


def test_bedrock_mantle_client(monkeypatch):
    import anthropic

    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    rec = Recorder((200, _message("from mantle", model="anthropic.claude-sonnet-5-5")))
    llm = get_client("bedrock/anthropic.claude-sonnet-5-5")
    assert type(llm.client).__name__ == "AnthropicBedrockMantle"
    assert not llm.use_fallbacks
    llm.client = anthropic.AnthropicBedrockMantle(
        aws_region="us-west-2", aws_access_key="AKIDTEST", aws_secret_key="secret",
        http_client=anthropic.DefaultHttpxClient(transport=rec.transport()), max_retries=0,
    )
    assert llm.complete("hi") == "from mantle"
    req = rec.requests[0]
    assert req.url.host == "bedrock-mantle.us-west-2.api.aws"
    assert req.url.path == "/anthropic/v1/messages"
    assert rec.body()["model"] == "anthropic.claude-sonnet-5-5"


# ----- Bedrock Converse ---------------------------------------------------------------------


def _converse_client(monkeypatch, model="bedrock/us.anthropic.claude-sonnet-4-6"):
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTEST")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "secret")
    from botocore.stub import Stubber

    llm = get_client(model)
    return llm, Stubber(llm.client)


def _converse_resp(text, stop="end_turn"):
    return {
        "output": {"message": {"role": "assistant", "content": [{"text": text}]}},
        "stopReason": stop,
        "usage": {"inputTokens": 1, "outputTokens": 1, "totalTokens": 2},
        "metrics": {"latencyMs": 1},
    }


def test_converse_text_and_images(monkeypatch):
    from botocore.stub import ANY

    llm, stub = _converse_client(monkeypatch)
    expected = {
        "modelId": "us.anthropic.claude-sonnet-4-6",
        "messages": [{"role": "user", "content": [
            {"text": "look"},
            {"image": {"format": "png", "source": {"bytes": base64.b64decode(PNG)}}},
        ]}],
        "system": [{"text": "sys"}],
        "inferenceConfig": {"maxTokens": 16000},
    }
    stub.add_response("converse", _converse_resp("seen"), expected)
    with stub:
        out = llm.complete([{"role": "user", "content": [text_part("look"), image_part(PNG)]}], system="sys")
    assert out == "seen"


def test_converse_structured_and_fallback(monkeypatch):
    from botocore.stub import ANY

    llm, stub = _converse_client(monkeypatch, "bedrock/us.amazon.ergo-1.0")
    stub.add_response(
        "converse", _converse_resp(json.dumps(PLAN_JSON)),
        {"modelId": ANY, "messages": ANY, "inferenceConfig": {"maxTokens": 32000}, "outputConfig": ANY},
    )
    with stub:
        assert llm.complete_structured("plan", Plan).hypothesis == "h"

    # If a model rejects outputConfig, fall back to prompt JSON.
    llm2, stub2 = _converse_client(monkeypatch, "bedrock/global.amazon.ergo-1.0")
    stub2.add_client_error("converse", service_error_code="ValidationException", service_message="unsupported")
    stub2.add_response(
        "converse", _converse_resp(json.dumps(PLAN_JSON)),
        {"modelId": ANY, "messages": ANY, "system": ANY, "inferenceConfig": ANY},
    )
    with stub2:
        assert llm2.complete_structured("plan", Plan).analysis_plan == ["a", "b"]


def test_converse_structured_schema_shape(monkeypatch):
    llm, stub = _converse_client(monkeypatch)
    captured = {}

    def fake_converse(**kw):
        captured.update(kw)
        return _converse_resp(json.dumps(PLAN_JSON))

    monkeypatch.setattr(llm.client, "converse", fake_converse)
    llm.complete_structured("plan", Plan, system="sys")
    tf = captured["outputConfig"]["textFormat"]
    assert tf["type"] == "json_schema"
    schema = json.loads(tf["structure"]["jsonSchema"]["schema"])
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == {"hypothesis", "analysis_plan", "summary"}


def test_converse_guardrail_is_refusal(monkeypatch):
    from botocore.stub import ANY

    llm, stub = _converse_client(monkeypatch)
    stub.add_response("converse", _converse_resp("blocked", stop="guardrail_intervened"), {"modelId": ANY, "messages": ANY, "inferenceConfig": ANY})
    with stub, pytest.raises(LLMRefusal):
        llm.complete("x")


def test_converse_ergo_defaults_and_reasoning_blocks(monkeypatch):
    llm, _ = _converse_client(monkeypatch, "bedrock/us.amazon.ergo-1.0")
    captured = {}

    def fake_converse(**kw):
        captured.update(kw)
        resp = _converse_resp("final answer")
        # Ergo always reasons; Converse returns the reasoning as its own (redacted) block.
        resp["output"]["message"]["content"].insert(0, {"reasoningContent": {"redactedContent": b"..."}})
        return resp

    monkeypatch.setattr(llm.client, "converse", fake_converse)
    assert llm.complete("q") == "final answer"
    assert captured["modelId"] == "us.amazon.ergo-1.0"
    assert captured["inferenceConfig"] == {"maxTokens": 32000}
    assert "outputConfig" not in captured

    monkeypatch.setenv("CELLVOYAGER_REASONING_EFFORT", "low")
    from cellvoyager.llm import base

    base._CACHE.clear()
    llm2 = get_client("bedrock/us.amazon.ergo-1.0")
    monkeypatch.setattr(llm2.client, "converse", fake_converse)
    llm2.complete("q")
    assert captured["outputConfig"] == {"effort": "low"}
