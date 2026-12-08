"""Exceptions raised by the CellVoyager LLM layer."""


class LLMError(RuntimeError):
    """A model call failed or returned something unusable."""


class LLMConfigError(LLMError, ValueError):
    """A model spec, endpoint or credential is missing or invalid."""


class LLMRefusal(LLMError):
    """The model (or a provider guardrail) declined the request."""


class StructuredOutputError(LLMError):
    """The model did not return JSON matching the requested schema."""
