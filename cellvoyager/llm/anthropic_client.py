"""Anthropic Messages API: the Claude API, Anthropic-compatible servers, and Claude in
Amazon Bedrock (bedrock-mantle endpoint)."""
from __future__ import annotations

import os

from cellvoyager.llm.base import LLMClient, NativeStructuredFailed, content_text
from cellvoyager.llm.errors import LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec, aws_region

DEFAULT_MAX_TOKENS = 16000

# Models that take the server-side refusal fallback on the first-party API.
# With fallbacks="default" the API re-runs a declined request on a fallback model
# chosen by refusal category. Set CELLVOYAGER_ANTHROPIC_FALLBACKS=0 to turn off.
_FALLBACK_MODELS = {
    "claude-fable-5-2",
    "claude-fable-5-1",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-5",
}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import anthropic

        self._anthropic = anthropic
        timeout = float(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600"))
        if spec.provider == "bedrock":
            # No explicit credentials or profile: the SDK then follows the standard AWS chain, the
            # same order as boto3 (Converse) uses: AWS_BEARER_TOKEN_BEDROCK, then env access keys
            # (with AWS_SESSION_TOKEN), then AWS_PROFILE / SSO / credentials file / instance roles.
            # Passing aws_profile would instead override env keys and API keys. Refreshable
            # credentials (SSO, assumed roles) are re-read on each request, so long runs keep working.
            self.client = anthropic.AnthropicBedrockMantle(
                aws_region=aws_region(),
                base_url=spec.base_url,
                timeout=timeout,
                max_retries=3,
            )
            self.public_api = False
        else:
            client_kwargs: dict = {"timeout": timeout, "max_retries": 3}
            if spec.base_url:
                client_kwargs["base_url"] = spec.base_url
            self.public_api = spec.uses_anthropic_public_api
            if not self.public_api and not (
                os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            ):
                client_kwargs["api_key"] = "not-needed"  # local servers usually ignore it
            self.client = anthropic.Anthropic(**client_kwargs)
        self.use_fallbacks = (
            self.public_api
            and spec.model in _FALLBACK_MODELS
            and os.environ.get("CELLVOYAGER_ANTHROPIC_FALLBACKS", "1") != "0"
        )

    # ----- request building -----------------------------------------------------------

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": content_text(c)})
                continue
            images = [
                {"type": "image", "source": {"type": "base64", "media_type": p["media_type"], "data": p["data"]}}
                for p in c
                if p["type"] == "image"
            ]
            texts = [{"type": "text", "text": p["text"]} for p in c if p["type"] == "text"]
            out.append({"role": m["role"], "content": images + texts})  # images before text
        return out

    def _kwargs(self, system, messages, max_tokens) -> dict:
        kw = {
            "model": self.model,
            "max_tokens": max_tokens or self.max_output_tokens or DEFAULT_MAX_TOKENS,
            "messages": self._convert(messages),
        }
        if system:
            kw["system"] = system
        if self.reasoning_effort:
            kw["output_config"] = {"effort": self.reasoning_effort}
        if self.use_fallbacks:
            kw["betas"] = [_FALLBACK_BETA]
            kw["fallbacks"] = "default"
        return kw

    @property
    def _messages(self):
        return self.client.beta.messages if self.use_fallbacks else self.client.messages

    def _check(self, resp, allow_truncated: bool = False) -> str:
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            category = getattr(details, "category", None)
            explanation = getattr(details, "explanation", None)
            raise LLMRefusal(f"{self.spec.id} declined the request (category={category}): {explanation or ''}".strip())
        text = "".join(getattr(b, "text", "") for b in resp.content if getattr(b, "type", None) == "text")
        if resp.stop_reason == "max_tokens" and not (allow_truncated and text.strip()):
            raise LLMError(
                f"{self.spec.id}: output hit max_tokens; raise CELLVOYAGER_MAX_OUTPUT_TOKENS (currently "
                f"{self.max_output_tokens or DEFAULT_MAX_TOKENS})"
            )
        return text

    # ----- LLMClient hooks ----------------------------------------------------------------

    def _complete_text(self, system, messages, max_tokens) -> str:
        resp = self._messages.create(**self._kwargs(system, messages, max_tokens))
        return self._check(resp, allow_truncated=True).strip()

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        an = self._anthropic
        try:
            resp = self._messages.parse(output_format=schema, **self._kwargs(system, messages, max_tokens))
        except an.BadRequestError as e:
            raise NativeStructuredFailed(f"BadRequestError: {e}", permanent=True) from e
        except ValueError as e:  # the endpoint ignored the schema and returned non-JSON
            raise NativeStructuredFailed(str(e), permanent=not self.public_api) from e
        self._check(resp)
        parsed = getattr(resp, "parsed_output", None)
        if parsed is None:
            raise NativeStructuredFailed("no parsed output in the response")
        return parsed
