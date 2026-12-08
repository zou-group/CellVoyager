"""Provider-neutral LLM access for CellVoyager.

    from cellvoyager.llm import get_client
    llm = get_client("bedrock/anthropic.claude-sonnet-5-5")
    text = llm.complete("Summarize ...", system="You are ...")
    plan = llm.complete_structured(messages, AnalysisPlan, system=...)

See cellvoyager/llm/spec.py for the supported providers and model spec format.
"""
from cellvoyager.llm.base import LLMClient, get_client, image_part, text_part
from cellvoyager.llm.errors import LLMConfigError, LLMError, LLMRefusal, StructuredOutputError
from cellvoyager.llm.spec import (
    DEFAULT_MODEL,
    PROVIDERS,
    ModelSpec,
    check_credentials,
    describe,
    parse_model_spec,
)

__all__ = [
    "DEFAULT_MODEL",
    "PROVIDERS",
    "LLMClient",
    "LLMConfigError",
    "LLMError",
    "LLMRefusal",
    "ModelSpec",
    "StructuredOutputError",
    "check_credentials",
    "describe",
    "get_client",
    "image_part",
    "parse_model_spec",
    "text_part",
]
