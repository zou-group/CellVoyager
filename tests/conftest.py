import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

_PROVIDER_ENV = [
    "OPENAI_API_KEY", "OPENAI_BASE_URL", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
    "MOONSHOT_API_KEY", "MOONSHOT_BASE_URL", "OLLAMA_HOST", "OLLAMA_API_KEY", "OPENAI_COMPATIBLE_BASE_URL",
    "OPENAI_COMPATIBLE_API_KEY", "AWS_PROFILE", "AWS_REGION", "AWS_DEFAULT_REGION", "AWS_BEARER_TOKEN_BEDROCK",
    "AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "DEEP_RESEARCH_MODEL",
    "CELLVOYAGER_MAX_OUTPUT_TOKENS", "CELLVOYAGER_REASONING_EFFORT", "CELLVOYAGER_OPENAI_API",
    "CELLVOYAGER_ANTHROPIC_FALLBACKS", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_MANTLE",
]


@pytest.fixture(autouse=True)
def clean_env(monkeypatch, tmp_path):
    """Isolate tests from the developer's real credentials and endpoints."""
    for name in _PROVIDER_ENV:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.aws, no ~/.config/anthropic
    monkeypatch.setenv("AWS_CONFIG_FILE", str(tmp_path / "aws_config"))
    monkeypatch.setenv("AWS_SHARED_CREDENTIALS_FILE", str(tmp_path / "aws_credentials"))
    from cellvoyager.llm import base

    base._CACHE.clear()
    yield
    base._CACHE.clear()


class Recorder:
    """httpx2 mock transport that records requests and replies from a list of handlers."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.requests = []

    def __call__(self, request):
        import httpx2

        self.requests.append(request)
        status, body = self.responses.pop(0)
        if isinstance(body, (dict, list)):
            return httpx2.Response(status, json=body)
        return httpx2.Response(status, text=body, headers={"content-type": "text/event-stream"})

    def body(self, i=-1):
        return json.loads(self.requests[i].content)

    def transport(self):
        import httpx2

        return httpx2.MockTransport(self)
