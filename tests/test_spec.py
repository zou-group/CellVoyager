import pytest

from cellvoyager.llm import LLMConfigError, check_credentials, parse_model_spec
from cellvoyager.llm.spec import ollama_host, resolve_execution_spec, resolve_research_spec


@pytest.mark.parametrize(
    "value, provider, model",
    [
        ("claude-sonnet-5-5", "anthropic", "claude-sonnet-5-5"),
        ("anthropic/claude-opus-5-5", "anthropic", "claude-opus-5-5"),
        ("gpt-5.2", "openai", "gpt-5.2-chat-latest"),
        ("o3-mini", "openai", "o3-mini"),
        ("openai/gpt-6.2-astra", "openai", "gpt-6.2-astra"),
        ("kimi-k2.5", "moonshot", "kimi-k2.5"),
        ("moonshot-v1-128k", "moonshot", "moonshot-v1-128k"),
        ("bedrock/anthropic.claude-sonnet-5-5", "bedrock", "anthropic.claude-sonnet-5-5"),
        ("us.anthropic.claude-sonnet-4-6", "bedrock", "us.anthropic.claude-sonnet-4-6"),
        ("anthropic.claude-3-5-sonnet-20240620-v1:0", "bedrock", "anthropic.claude-3-5-sonnet-20240620-v1:0"),
        ("arn:aws:bedrock:us-east-2:123:application-inference-profile/abc", "bedrock",
         "arn:aws:bedrock:us-east-2:123:application-inference-profile/abc"),
        ("ollama/deepseek-v4.1-flash:cloud", "ollama", "deepseek-v4.1-flash:cloud"),
        ("ollama_chat/qwen3", "ollama", "qwen3"),
        ("openai-compatible/Qwen/Qwen3-32B", "openai-compatible", "Qwen/Qwen3-32B"),
    ],
)
def test_parse(value, provider, model):
    spec = parse_model_spec(value)
    assert (spec.provider, spec.model) == (provider, model)


def test_unknown_bare_name_is_an_error():
    with pytest.raises(LLMConfigError, match="ollama/qwen3"):
        parse_model_spec("qwen3")


def test_bedrock_endpoint_selection():
    assert parse_model_spec("bedrock/anthropic.claude-sonnet-5-5").bedrock_endpoint == "mantle"
    assert parse_model_spec("bedrock/us.anthropic.claude-sonnet-4-6").bedrock_endpoint == "converse"
    assert parse_model_spec("bedrock/anthropic.claude-3-haiku-20240307-v1:0").bedrock_endpoint == "converse"
    assert parse_model_spec("bedrock/us.amazon.ergo-1.0").bedrock_endpoint == "converse"


def test_base_url_resolution(monkeypatch):
    assert parse_model_spec("ollama/x").resolved_base_url() == "http://localhost:11434/v1"
    monkeypatch.setenv("OLLAMA_HOST", "0.0.0.0:9999")
    assert parse_model_spec("ollama/x").resolved_base_url() == "http://localhost:9999/v1"
    assert ollama_host("http://gpu-box:11434/v1/") == "http://gpu-box:11434"
    assert parse_model_spec("openai/x", "http://h/v1").resolved_base_url() == "http://h/v1"
    with pytest.raises(LLMConfigError, match="OPENAI_COMPATIBLE_BASE_URL"):
        parse_model_spec("openai-compatible/x").resolved_base_url()


def test_public_api_detection(monkeypatch):
    assert parse_model_spec("openai/gpt-5").uses_openai_public_api
    assert not parse_model_spec("openai/gpt-5", "http://localhost:8000/v1").uses_openai_public_api
    assert parse_model_spec("anthropic/claude-sonnet-5-5").uses_anthropic_public_api
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "http://localhost:11434")
    assert not parse_model_spec("anthropic/claude-sonnet-5-5").uses_anthropic_public_api


def test_capabilities():
    assert parse_model_spec("ollama/x").supports_claude_agent
    assert parse_model_spec("bedrock/anthropic.claude-sonnet-5-5").supports_claude_agent
    assert not parse_model_spec("bedrock/us.amazon.ergo-1.0").supports_claude_agent
    assert not parse_model_spec("openai/gpt-5").supports_claude_agent
    assert parse_model_spec("openai/gpt-5").supports_web_search
    assert not parse_model_spec("bedrock/anthropic.claude-sonnet-5-5").supports_web_search


def test_execution_defaults():
    hyp = parse_model_spec("bedrock/anthropic.claude-sonnet-5-5")
    assert resolve_execution_spec(None, None, hyp, "claude") == hyp
    hyp = parse_model_spec("openai/gpt-5")
    assert resolve_execution_spec(None, None, hyp, "claude").id == "anthropic/claude-sonnet-5-5"
    assert resolve_execution_spec(None, None, hyp, "legacy") == hyp
    assert resolve_execution_spec("ollama/q", None, hyp, "claude").id == "ollama/q"
    assert resolve_execution_spec(None, "http://gw", parse_model_spec("claude-opus-5-5"), "claude").base_url == "http://gw"


def test_research_defaults(monkeypatch):
    assert resolve_research_spec(None, parse_model_spec("claude-sonnet-5-5")).id == "anthropic/claude-sonnet-5-5"
    assert resolve_research_spec(None, parse_model_spec("openai/gpt-5")).id == "openai/gpt-6.2-astra"
    assert resolve_research_spec(None, parse_model_spec("ollama/x")) is None
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    assert resolve_research_spec(None, parse_model_spec("ollama/x")).id == "openai/gpt-6.2-astra"
    assert resolve_research_spec("anthropic/claude-opus-5-5", parse_model_spec("ollama/x")).id == "anthropic/claude-opus-5-5"


def test_check_credentials(monkeypatch):
    assert "OPENAI_API_KEY" in check_credentials(parse_model_spec("openai/gpt-5"))
    assert check_credentials(parse_model_spec("openai/gpt-5", "http://localhost:8000/v1")) is None
    assert "ANTHROPIC_API_KEY" in check_credentials(parse_model_spec("claude-sonnet-5-5"))
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    assert check_credentials(parse_model_spec("claude-sonnet-5-5")) is None
    assert check_credentials(parse_model_spec("ollama/x")) is None
    assert "MOONSHOT_API_KEY" in check_credentials(parse_model_spec("kimi-k2.5"))

    bedrock = parse_model_spec("bedrock/anthropic.claude-sonnet-5-5")
    assert "region" in check_credentials(bedrock)
    monkeypatch.setenv("AWS_REGION", "us-west-2")
    assert "no AWS credentials" in check_credentials(bedrock)
    monkeypatch.setenv("AWS_BEARER_TOKEN_BEDROCK", "token")
    assert check_credentials(bedrock) is None


def test_ergo():
    for value in ("bedrock/us.amazon.ergo-1.0", "us.amazon.ergo-1.0", "global.amazon.ergo-1.0"):
        spec = parse_model_spec(value)
        assert spec.provider == "bedrock" and spec.bedrock_endpoint == "converse"
        assert not spec.supports_claude_agent
        assert not spec.supports_image_input
    assert parse_model_spec("bedrock/us.anthropic.claude-sonnet-5-5").supports_image_input

    # Claude mode keeps execution on Bedrock, with the hypothesis model's region prefix.
    us = parse_model_spec("bedrock/us.amazon.ergo-1.0")
    assert resolve_execution_spec(None, None, us, "claude").id == "bedrock/us.anthropic.claude-sonnet-5-5"
    glob = parse_model_spec("bedrock/global.amazon.ergo-1.0")
    assert resolve_execution_spec(None, None, glob, "claude").id == "bedrock/global.anthropic.claude-sonnet-5-5"
    assert resolve_execution_spec(None, None, us, "legacy") == us
    assert resolve_research_spec(None, us) is None  # no built-in web search on Bedrock
