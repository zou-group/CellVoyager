"""Call-site wiring: Claude Code env, research step, hypothesis generator, legacy executor."""
import base64
import json
from types import SimpleNamespace

import pytest

from cellvoyager.llm import LLMClient, LLMConfigError, parse_model_spec
from cellvoyager.llm.claude_code import claude_code_settings
from tests.conftest import Recorder


class FakeLLM(LLMClient):
    def __init__(self, replies):
        super().__init__(parse_model_spec("ollama/fake"))
        self.replies = list(replies)
        self.calls = []

    def _complete_text(self, system, messages, max_tokens):
        self.calls.append((system, messages))
        return self.replies.pop(0)

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        self.calls.append((system, messages))
        return schema.model_validate_json(self.replies.pop(0))


# ----- Claude Code env --------------------------------------------------------------------------


def test_claude_code_bedrock(monkeypatch):
    monkeypatch.setenv("AWS_REGION", "us-east-1")
    env, model = claude_code_settings(parse_model_spec("bedrock/anthropic.claude-sonnet-5-5"))
    assert model == "anthropic.claude-sonnet-5-5"
    assert env["CLAUDE_CODE_USE_BEDROCK"] == "1" and env["CLAUDE_CODE_USE_MANTLE"] == "1"
    assert env["AWS_REGION"] == "us-east-1"
    env, _ = claude_code_settings(parse_model_spec("bedrock/us.anthropic.claude-sonnet-4-6", "https://gw"))
    assert env["ANTHROPIC_BEDROCK_BASE_URL"] == "https://gw"


def test_claude_code_ollama():
    env, model = claude_code_settings(parse_model_spec("ollama/kimi-k3:cloud"))
    assert model == "kimi-k3:cloud"
    assert env["ANTHROPIC_BASE_URL"] == "http://localhost:11434"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "ollama" and env["ANTHROPIC_API_KEY"] == ""
    assert env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "kimi-k3:cloud"
    assert env["CLAUDE_CODE_USE_BEDROCK"] == ""


def test_claude_code_anthropic_gateway(monkeypatch):
    env, model = claude_code_settings(parse_model_spec("anthropic/claude-opus-5-5", "https://gw.example.com/v1"))
    assert env["ANTHROPIC_BASE_URL"] == "https://gw.example.com"
    assert env["ANTHROPIC_AUTH_TOKEN"] == "not-needed"
    assert "ANTHROPIC_DEFAULT_HAIKU_MODEL" not in env
    env, _ = claude_code_settings(parse_model_spec("claude-sonnet-5-5"), anthropic_api_key="sk-ant-x")
    assert env["ANTHROPIC_API_KEY"] == "sk-ant-x" and "ANTHROPIC_BASE_URL" not in env


def test_claude_code_rejects_openai_only():
    with pytest.raises(LLMConfigError, match="legacy"):
        claude_code_settings(parse_model_spec("openai/gpt-5"))


def test_runner_passes_env_and_model(tmp_path):
    from cellvoyager.execution.claude import CellVoyagerClaudeRunner

    runner = CellVoyagerClaudeRunner(
        output_dir=str(tmp_path), h5ad_path=str(tmp_path / "x.h5ad"), log_file=str(tmp_path / "log.txt"),
        execution_model="ollama/glm-5.3-flash:cloud", utility_model="ollama/deepseek-v4.1-flash:cloud",
    )
    opts = runner._agent_options({"command": "python", "args": []}, ["mcp__jupyter__read_notebook"])
    assert opts.model == "glm-5.3-flash:cloud"
    assert opts.env["ANTHROPIC_BASE_URL"] == "http://localhost:11434"
    assert opts.setting_sources == []  # user's Claude Code settings don't leak in
    mcp_env = runner._mcp_env(interactive=True, gui=False)
    assert mcp_env["CELLVOYAGER_UTILITY_MODEL"] == "ollama/deepseek-v4.1-flash:cloud"
    assert mcp_env["CELLVOYAGER_INTERACTIVE_MODE"] == "1" and "CELLVOYAGER_GUI_INTERACTIVE" not in mcp_env


def test_runner_rejects_openai_execution_model(tmp_path):
    from cellvoyager.execution.claude import CellVoyagerClaudeRunner

    with pytest.raises(LLMConfigError):
        CellVoyagerClaudeRunner(
            output_dir=str(tmp_path), h5ad_path="x", log_file=str(tmp_path / "l"), execution_model="openai/gpt-5"
        )


# ----- Research step ------------------------------------------------------------------------------


def test_research_openai_background_polling(monkeypatch):
    import openai

    from cellvoyager import deepresearch
    from cellvoyager.deepresearch import DeepResearcher

    monkeypatch.setattr(deepresearch, "_POLL_SECONDS", 0)
    done = {
        "id": "resp_9", "object": "response", "created_at": 0, "status": "completed", "model": "gpt-6.2-astra",
        "output": [{"type": "message", "id": "m", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": "REPORT", "annotations": []}]}],
        "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
    }
    queued = dict(done, status="queued", output=[])
    rec = Recorder((200, queued), (200, dict(queued, status="in_progress")), (200, done))
    monkeypatch.setenv("OPENAI_API_KEY", "sk")
    r = DeepResearcher(model="openai/gpt-6.2-astra")
    r._sdk = openai.OpenAI(api_key="sk", http_client=openai.DefaultHttpxClient(transport=rec.transport()), max_retries=0)
    assert r.run("research this") == "REPORT"
    first = rec.body(0)
    assert first["background"] is True
    assert first["tools"] == [{"type": "web_search"}]
    assert first["reasoning"] == {"effort": "high"}
    assert rec.requests[1].url.path == "/v1/responses/resp_9"


def test_research_anthropic_pause_turn(monkeypatch):
    from cellvoyager.deepresearch import DeepResearcher

    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant")
    r = DeepResearcher(model="anthropic/claude-sonnet-5-5")
    seen = []
    replies = [
        SimpleNamespace(stop_reason="pause_turn", content=[SimpleNamespace(type="server_tool_use")]),
        SimpleNamespace(stop_reason="end_turn", content=[SimpleNamespace(type="text", text="BACKGROUND")]),
    ]

    class Stream:
        def __init__(self, **kw):
            seen.append(kw)

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def get_final_message(self):
            return replies.pop(0)

    r._sdk = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kw: Stream(**kw)))
    assert r.run("q") == "BACKGROUND"
    assert seen[0]["tools"][0]["type"] == "web_search_20260209"
    assert seen[1]["messages"][-1]["role"] == "assistant"  # paused turn sent back to continue


def test_research_rejects_bedrock():
    from cellvoyager.deepresearch import DeepResearcher

    with pytest.raises(LLMConfigError, match="web search"):
        DeepResearcher(model="bedrock/anthropic.claude-sonnet-5-5")


# ----- Hypothesis generator and legacy executor --------------------------------------------------


PLAN = {"hypothesis": "h", "analysis_plan": ["s1", "s2"], "first_step_code": "print(1)",
        "code_description": "d", "summary": "s"}


def test_hypothesis_generator_uses_llm(tmp_path):
    from cellvoyager.hypothesis import HypothesisGenerator

    llm = FakeLLM([json.dumps(PLAN)])
    gen = HypothesisGenerator(
        model_name=None, llm=llm, prompt_dir="cellvoyager/prompts", coding_guidelines="g",
        coding_system_prompt="SYSTEM", adata_summary="a", paper_summary="p",
        logger=SimpleNamespace(log_prompt=lambda *a: None, log_response=lambda *a: None),
        use_self_critique=False,
    )
    out = gen.generate_initial_analysis("none")
    assert out["analysis_plan"] == ["s1", "s2"]
    system, messages = llm.calls[0]
    assert system == "SYSTEM" and messages[0]["role"] == "user"


def test_legacy_interpret_sends_images_to_execution_model(tmp_path):
    import nbformat as nbf

    from cellvoyager.execution.legacy import IdeaExecutor

    llm = FakeLLM(["looks fine"])
    ex = IdeaExecutor(
        hypothesis_generator=None, llm=llm, model_name=None, prompt_dir="cellvoyager/prompts",
        coding_guidelines="g", coding_system_prompt="s", adata_summary="a", paper_summary="p",
        logger=None, h5ad_path="x", output_dir=str(tmp_path), analysis_name="t",
    )
    png = base64.b64encode(b"img").decode()
    cell = nbf.v4.new_code_cell("plot()")
    cell.outputs = [
        nbf.v4.new_output("stream", name="stdout", text="n=5\n"),
        nbf.v4.new_output("display_data", data={"image/png": png[:4] + "\n" + png[4:]}),
    ]
    nb = nbf.v4.new_notebook(cells=[cell])
    assert ex.interpret_results(nb, "", "h", ["s"], "plot()") == "looks fine"
    _, messages = llm.calls[0]
    parts = messages[0]["content"]
    assert parts[0] == {"type": "image", "media_type": "image/png", "data": png}  # newline stripped
    assert parts[-1]["type"] == "text"
    assert ex.model_name == "ollama/fake"


def test_legacy_text_only_execution_model_skips_images(tmp_path):
    import nbformat as nbf

    from cellvoyager.execution.legacy import IdeaExecutor

    llm = FakeLLM(["from text only"])
    llm.spec = parse_model_spec("bedrock/us.amazon.ergo-1.0")
    ex = IdeaExecutor(
        hypothesis_generator=None, llm=llm, model_name=None, prompt_dir="cellvoyager/prompts",
        coding_guidelines="g", coding_system_prompt="s", adata_summary="a", paper_summary="p",
        logger=None, h5ad_path="x", output_dir=str(tmp_path), analysis_name="t", use_VLM=True,
    )
    assert ex.use_VLM is False
    cell = nbf.v4.new_code_cell("plot()")
    cell.outputs = [
        nbf.v4.new_output("stream", name="stdout", text="n=5\n"),
        nbf.v4.new_output("display_data", data={"image/png": base64.b64encode(b"img").decode()}),
    ]
    assert ex.interpret_results(nbf.v4.new_notebook(cells=[cell]), "", "h", ["s"], "plot()") == "from text only"
    _, messages = llm.calls[0]
    assert isinstance(messages[0]["content"], str)  # no image parts sent
