"""Helpers for JSON-schema structured output.

Providers that support native structured output use it directly. This module holds
the shared pieces: a strict JSON schema for providers that take a raw schema, and a
prompt-based fallback (schema in the prompt, parse, validate, retry with the error)
for endpoints that reject native structured output, such as some local servers.
"""
from __future__ import annotations

import copy
import json
import re
from typing import TYPE_CHECKING, TypeVar

from pydantic import BaseModel, ValidationError

from cellvoyager.llm.errors import StructuredOutputError

if TYPE_CHECKING:  # pragma: no cover
    from cellvoyager.llm.base import LLMClient

T = TypeVar("T", bound=BaseModel)

_FENCE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)


def strict_json_schema(schema: type[BaseModel]) -> dict:
    """A JSON schema where every object lists all properties as required and
    sets additionalProperties: false, with defaults and titles removed.
    This is the subset accepted by OpenAI strict mode, Anthropic and Bedrock."""
    raw = copy.deepcopy(schema.model_json_schema())

    def walk(node):
        if isinstance(node, dict):
            node.pop("default", None)
            node.pop("title", None)
            if node.get("type") == "object" or "properties" in node:
                props = node.get("properties", {})
                node["required"] = list(props.keys())
                node["additionalProperties"] = False
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)

    walk(raw)
    return raw


def schema_name(schema: type[BaseModel]) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]", "_", schema.__name__)[:64] or "response"


def extract_json(text: str) -> object:
    """Parse the JSON object in a model reply, tolerating code fences and surrounding prose."""
    if text is None:
        raise ValueError("empty response")
    s = text.strip()
    m = _FENCE.match(s)
    if m:
        s = m.group(1).strip()
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start, end = s.find("{"), s.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("no JSON object found in the response")
    return json.loads(s[start : end + 1])


def parse_into(schema: type[T], text: str) -> T:
    return schema.model_validate(extract_json(text))


def schema_instructions(schema: type[BaseModel]) -> str:
    return (
        "Respond with only a single JSON object that conforms to this JSON Schema. "
        "Do not wrap it in markdown code fences and do not add any text before or after it.\n\n"
        + json.dumps(strict_json_schema(schema), indent=2)
    )


def complete_via_prompt(
    client: "LLMClient",
    messages: list[dict],
    schema: type[T],
    system: str | None,
    max_tokens: int | None,
    retries: int = 2,
) -> T:
    """Ask for JSON in the prompt, validate it, and retry with the validation error."""
    sys_prompt = (system + "\n\n" if system else "") + schema_instructions(schema)
    convo = list(messages)
    last_error: Exception | None = None
    for _ in range(retries + 1):
        text = client._complete_text(sys_prompt, convo, max_tokens)
        try:
            return parse_into(schema, text)
        except (ValueError, ValidationError) as e:
            last_error = e
            convo = convo + [
                {"role": "assistant", "content": text or ""},
                {
                    "role": "user",
                    "content": (
                        f"That reply was not valid against the schema: {e}\n"
                        "Reply again with only the corrected JSON object."
                    ),
                },
            ]
    raise StructuredOutputError(
        f"{client.spec.id} did not return valid {schema.__name__} JSON after {retries + 1} attempts: {last_error}"
    )
