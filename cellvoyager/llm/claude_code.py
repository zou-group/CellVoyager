"""Point the Claude Agent SDK (the Claude Code CLI it runs) at the endpoint a model spec names.

The execution agent needs an Anthropic Messages-compatible endpoint:
- anthropic/<model>            Claude API, or any Anthropic-compatible server via base_url
- bedrock/anthropic.claude-*   Claude in Amazon Bedrock (bedrock-mantle)
- bedrock/us.anthropic.claude-*, global.*, ARNs   Bedrock Invoke API
- ollama/<model>               Ollama's Anthropic-compatible API (Ollama >= 0.14)

The returned env is passed as ClaudeAgentOptions(env=...), so nothing leaks into this
process's environment.
"""
from __future__ import annotations

import os

from cellvoyager.llm.errors import LLMConfigError
from cellvoyager.llm.spec import ModelSpec, aws_region, ollama_host

_PROVIDER_SWITCHES = (
    "CLAUDE_CODE_USE_BEDROCK",
    "CLAUDE_CODE_USE_MANTLE",
    "CLAUDE_CODE_USE_VERTEX",
    "CLAUDE_CODE_USE_FOUNDRY",
)


def _pin_background_models(env: dict, model: str) -> None:
    """Make Claude Code use `model` for background tasks too, so it never asks a
    non-Anthropic server for a Claude model it doesn't have."""
    env["ANTHROPIC_DEFAULT_HAIKU_MODEL"] = model
    env["ANTHROPIC_SMALL_FAST_MODEL"] = model  # older CLI releases


def _anthropic_root(url: str) -> str:
    url = url.rstrip("/")
    return url[: -len("/v1")] if url.endswith("/v1") else url


def claude_code_settings(spec: ModelSpec, anthropic_api_key: str | None = None) -> tuple[dict[str, str], str]:
    """Return (env overrides for the Claude Code CLI, model ID to run)."""
    if not spec.supports_claude_agent:
        raise LLMConfigError(
            f"{spec.id} can't drive the Claude execution agent, which needs an Anthropic "
            "Messages-compatible endpoint: anthropic/<model> (optionally with --execution-base-url "
            "for an Anthropic-compatible server), bedrock/<Claude model ID>, or ollama/<model>. "
            "Other models (OpenAI, Amazon Ergo and other non-Claude Bedrock models, OpenAI-compatible "
            "servers) work for hypothesis generation, or for execution with --execution-mode legacy."
        )
    env: dict[str, str] = {name: "" for name in _PROVIDER_SWITCHES}

    if spec.provider == "bedrock":
        env["CLAUDE_CODE_USE_BEDROCK"] = "1"
        # With both set, Claude Code sends Mantle-format IDs (anthropic.claude-*) to the
        # bedrock-mantle endpoint and everything else to the Bedrock Invoke API.
        env["CLAUDE_CODE_USE_MANTLE"] = "1"
        region = aws_region()
        if region:
            env["AWS_REGION"] = region
        # Credentials are inherited from this process (env keys incl. AWS_SESSION_TOKEN,
        # AWS_PROFILE, AWS_BEARER_TOKEN_BEDROCK, ...). When env access keys and AWS_PROFILE are
        # both set, boto3 uses the keys but the JavaScript SDK in Claude Code prefers the profile;
        # hide the profile from the agent so every path uses the same credentials.
        if (
            os.environ.get("AWS_ACCESS_KEY_ID")
            and os.environ.get("AWS_SECRET_ACCESS_KEY")
            and os.environ.get("AWS_PROFILE")
            and not os.environ.get("AWS_BEARER_TOKEN_BEDROCK")
        ):
            env["AWS_PROFILE"] = ""
        if spec.base_url:
            key = "ANTHROPIC_BEDROCK_MANTLE_BASE_URL" if spec.bedrock_endpoint == "mantle" else "ANTHROPIC_BEDROCK_BASE_URL"
            env[key] = spec.base_url
        return env, spec.model

    if spec.provider == "ollama":
        env["ANTHROPIC_BASE_URL"] = ollama_host(spec.base_url)
        env["ANTHROPIC_AUTH_TOKEN"] = os.environ.get("OLLAMA_API_KEY") or "ollama"
        env["ANTHROPIC_API_KEY"] = ""
        _pin_background_models(env, spec.model)
        return env, spec.model

    # anthropic/<model>
    if anthropic_api_key:
        env["ANTHROPIC_API_KEY"] = anthropic_api_key
    if spec.base_url:
        env["ANTHROPIC_BASE_URL"] = _anthropic_root(spec.base_url)
        if not (anthropic_api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            env["ANTHROPIC_AUTH_TOKEN"] = "not-needed"
    if not spec.model.startswith("claude-"):
        _pin_background_models(env, spec.model)
    return env, spec.model
