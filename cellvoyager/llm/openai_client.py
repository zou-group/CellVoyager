"""OpenAI and OpenAI-compatible endpoints (Ollama, Moonshot, vLLM, LM Studio, gateways).

The public OpenAI API uses the Responses API. Other servers use Chat Completions, which
is what OpenAI-compatible servers implement most consistently. Set
CELLVOYAGER_OPENAI_API=responses|chat to override.
"""
from __future__ import annotations

import os

from cellvoyager.llm.base import LLMClient, NativeStructuredFailed, content_text, strip_think
from cellvoyager.llm.errors import LLMConfigError, LLMError, LLMRefusal
from cellvoyager.llm.spec import ModelSpec


def _data_url(part: dict) -> str:
    return f"data:{part['media_type']};base64,{part['data']}"


class OpenAIClient(LLMClient):
    def __init__(self, spec: ModelSpec, **kwargs):
        super().__init__(spec, **kwargs)
        import openai

        self._openai = openai
        self.client = openai.OpenAI(
            api_key=self._api_key(),
            base_url=spec.resolved_base_url(),
            timeout=float(os.environ.get("CELLVOYAGER_LLM_TIMEOUT", "600")),
            max_retries=3,
        )
        override = os.environ.get("CELLVOYAGER_OPENAI_API", "").strip().lower()
        if override in ("responses", "chat"):
            self.api = override
        else:
            self.api = "responses" if spec.uses_openai_public_api else "chat"

    def _api_key(self) -> str:
        p, env = self.spec.provider, os.environ
        if p == "openai":
            key = env.get("OPENAI_API_KEY")
            if key:
                return key
            if self.spec.uses_openai_public_api:
                raise LLMConfigError(f"{self.spec.id}: OPENAI_API_KEY is not set")
            return "not-needed"
        if p == "ollama":
            return env.get("OLLAMA_API_KEY") or "ollama"
        if p == "moonshot":
            key = env.get("MOONSHOT_API_KEY")
            if not key:
                raise LLMConfigError(f"{self.spec.id}: MOONSHOT_API_KEY is not set")
            return key
        return env.get("OPENAI_COMPATIBLE_API_KEY") or "not-needed"

    # ----- message conversion -------------------------------------------------------

    @staticmethod
    def _responses_input(messages: list[dict]) -> list[dict]:
        items = []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                items.append({"role": m["role"], "content": content_text(c)})
                continue
            parts = []
            for p in c:
                if p["type"] == "text":
                    parts.append({"type": "input_text", "text": p["text"]})
                else:
                    parts.append({"type": "input_image", "image_url": _data_url(p)})
            items.append({"role": m["role"], "content": parts})
        return items

    @staticmethod
    def _chat_messages(system: str | None, messages: list[dict]) -> list[dict]:
        out = [{"role": "system", "content": system}] if system else []
        for m in messages:
            c = m["content"]
            if isinstance(c, str) or m["role"] == "assistant":
                out.append({"role": m["role"], "content": content_text(c)})
                continue
            parts = []
            for p in c:
                if p["type"] == "text":
                    parts.append({"type": "text", "text": p["text"]})
                else:
                    parts.append({"type": "image_url", "image_url": {"url": _data_url(p)}})
            out.append({"role": m["role"], "content": parts})
        return out

    # ----- request building -------------------------------------------------------------

    def _responses_kwargs(self, system, messages, max_tokens) -> dict:
        kw = {"model": self.model, "input": self._responses_input(messages), "store": False}
        if system:
            kw["instructions"] = system
        mt = max_tokens or self.max_output_tokens
        if mt:
            kw["max_output_tokens"] = mt
        if self.reasoning_effort:
            kw["reasoning"] = {"effort": self.reasoning_effort}
        return kw

    def _chat_kwargs(self, system, messages, max_tokens) -> dict:
        kw = {"model": self.model, "messages": self._chat_messages(system, messages)}
        mt = max_tokens or self.max_output_tokens
        if mt:
            # Compatible servers widely accept max_tokens; OpenAI's own API wants max_completion_tokens.
            kw["max_completion_tokens" if self.spec.uses_openai_public_api else "max_tokens"] = mt
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort
        return kw

    # ----- response checks ----------------------------------------------------------------

    def _check_responses(self, resp) -> None:
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "message":
                for c in getattr(item, "content", None) or []:
                    if getattr(c, "type", None) == "refusal":
                        raise LLMRefusal(f"{self.spec.id} refused: {getattr(c, 'refusal', '')}")
        if getattr(resp, "status", None) == "incomplete":
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", None)
            if reason == "content_filter":
                raise LLMRefusal(f"{self.spec.id}: response blocked by content filter")
            if not (getattr(resp, "output_text", "") or "").strip():
                raise LLMError(f"{self.spec.id}: incomplete response ({reason}); try a larger CELLVOYAGER_MAX_OUTPUT_TOKENS")
        if getattr(resp, "status", None) == "failed":
            raise LLMError(f"{self.spec.id}: response failed: {getattr(resp, 'error', None)}")

    def _check_choice(self, resp):
        if not resp.choices:
            raise LLMError(f"{self.spec.id}: empty response")
        choice = resp.choices[0]
        if getattr(choice.message, "refusal", None):
            raise LLMRefusal(f"{self.spec.id} refused: {choice.message.refusal}")
        if choice.finish_reason == "content_filter":
            raise LLMRefusal(f"{self.spec.id}: response blocked by content filter")
        return choice

    # ----- LLMClient hooks ------------------------------------------------------------------

    def _complete_text(self, system, messages, max_tokens) -> str:
        if self.api == "responses":
            resp = self.client.responses.create(**self._responses_kwargs(system, messages, max_tokens))
            self._check_responses(resp)
            return resp.output_text or ""
        resp = self.client.chat.completions.create(**self._chat_kwargs(system, messages, max_tokens))
        choice = self._check_choice(resp)
        return strip_think(choice.message.content)

    def _complete_native_structured(self, system, messages, schema, max_tokens):
        oa = self._openai
        try:
            if self.api == "responses":
                resp = self.client.responses.parse(
                    text_format=schema, **self._responses_kwargs(system, messages, max_tokens)
                )
                self._check_responses(resp)
                parsed = resp.output_parsed
            else:
                resp = self.client.chat.completions.parse(
                    response_format=schema, **self._chat_kwargs(system, messages, max_tokens)
                )
                choice = self._check_choice(resp)
                parsed = choice.message.parsed
        except (oa.BadRequestError, oa.UnprocessableEntityError, oa.NotFoundError) as e:
            if isinstance(e, oa.NotFoundError) and "model" in str(e).lower():
                raise  # a missing model is not a structured-output problem
            raise NativeStructuredFailed(f"{type(e).__name__}: {e}", permanent=True) from e
        except oa.LengthFinishReasonError as e:
            raise LLMError(
                f"{self.spec.id}: output hit the token limit before the JSON was complete; "
                "raise CELLVOYAGER_MAX_OUTPUT_TOKENS"
            ) from e
        except ValueError as e:  # the server accepted the schema but the model ignored it
            raise NativeStructuredFailed(str(e), permanent=not self.spec.uses_openai_public_api) from e
        if parsed is None:
            raise NativeStructuredFailed("no parsed output in the response")
        return parsed
