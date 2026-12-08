"""Amazon Bedrock Converse API (bedrock-runtime): Claude inference profiles, Amazon Ergo,
and any other model Bedrock serves through Converse."""
from __future__ import annotations

import base64
import json
import os

from cellvoyager.llm.base import LLMClient, NativeStructuredFailed, content_text, strip_think
from cellvoyager.llm.errors import LLMConfigError, LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec, aws_region
from cellvoyager.llm.structured import parse_into, schema_name, strict_json_schema

# Default maxTokens by model family (substring of the model ID). Other models use their own default.
# Ergo always reasons and its reasoning counts against maxTokens (AWS recommends at least 8,192).
_DEFAULT_MAX_TOKENS = {"anthropic.claude": 16000, "amazon.ergo": 32000}
_REFUSAL_STOPS = {"guardrail_intervened", "content_filtered"}


def _default_max_tokens(model: str) -> int | None:
    return next((n for family, n in _DEFAULT_MAX_TOKENS.items() if family in model), None)


class BedrockConverseClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import boto3
        from botocore.config import Config

        region = aws_region()
        if not region:
            raise LLMConfigError(f"{spec.id}: no AWS region (set AWS_REGION or a region in your AWS profile)")
        self._botocore_exceptions = __import__("botocore.exceptions", fromlist=["ClientError"])
        self.client = boto3.session.Session().client(
            "bedrock-runtime",
            region_name=region,
            endpoint_url=spec.base_url,
            # The first structured-output request with a new schema can take ~90 s to compile.
            config=Config(
                read_timeout=int(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600")),
                connect_timeout=15,
                retries={"max_attempts": 6, "mode": "adaptive"},
            ),
        )

    @staticmethod
    def _convert(messages: list[dict]) -> list[dict]:
        out = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": [{"text": content_text(c) or " "}]})
                continue
            blocks = []
            for p in c:
                if p["type"] == "text":
                    blocks.append({"text": p["text"]})
                else:
                    fmt = p["media_type"].split("/")[-1].replace("jpg", "jpeg")
                    blocks.append({"image": {"format": fmt, "source": {"bytes": base64.b64decode(p["data"])}}})
            out.append({"role": m["role"], "content": blocks})
        return out

    def _request(self, system, messages, max_tokens, output_format: dict | None = None) -> dict:
        kw: dict = {"modelId": self.model, "messages": self._convert(messages)}
        if system:
            kw["system"] = [{"text": system}]
        mt = max_tokens or self.max_output_tokens or _default_max_tokens(self.model)
        if mt:
            kw["inferenceConfig"] = {"maxTokens": mt}
        output_config: dict = {}
        if self.reasoning_effort:
            output_config["effort"] = self.reasoning_effort
        if output_format:
            output_config["textFormat"] = output_format
        if output_config:
            kw["outputConfig"] = output_config
        resp = self.client.converse(**kw)
        stop = resp.get("stopReason")
        if stop in _REFUSAL_STOPS:
            raise LLMRefusal(f"{self.spec.id}: response blocked ({stop})")
        return resp

    @staticmethod
    def _text(resp: dict) -> str:
        blocks = resp.get("output", {}).get("message", {}).get("content", []) or []
        return "".join(b["text"] for b in blocks if "text" in b)

    def _complete_text(self, system, messages, max_tokens) -> str:
        resp = self._request(system, messages, max_tokens)
        text = strip_think(self._text(resp))
        if resp.get("stopReason") == "max_tokens" and not text:
            raise LLMError(f"{self.spec.id}: output hit maxTokens; raise CELLVOYAGER_MAX_OUTPUT_TOKENS")
        return text

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        fmt = {
            "type": "json_schema",
            "structure": {
                "jsonSchema": {
                    "schema": json.dumps(strict_json_schema(schema)),
                    "name": schema_name(schema),
                    "description": (schema.__doc__ or schema.__name__).strip()[:200],
                }
            },
        }
        exc = self._botocore_exceptions
        try:
            resp = self._request(system, messages, max_tokens, output_format=fmt)
        except exc.ParamValidationError as e:  # botocore too old to know outputConfig
            raise NativeStructuredFailed(str(e), permanent=True) from e
        except exc.ClientError as e:
            code = e.response.get("Error", {}).get("Code")
            if code == "ValidationException":
                raise NativeStructuredFailed(f"{code}: {e}", permanent=True) from e
            raise
        if resp.get("stopReason") == "max_tokens":
            raise LLMError(f"{self.spec.id}: output hit maxTokens before the JSON was complete; raise CELLVOYAGER_MAX_OUTPUT_TOKENS")
        try:
            return parse_into(schema, self._text(resp))
        except ValueError as e:
            raise NativeStructuredFailed(str(e)) from e
