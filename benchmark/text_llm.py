"""Text-conditioned forecasting for Chronos-3 with an OpenAI chat model.

``chronos.chronos3.text.Translator`` isolates the vendor-specific piece into a
single abstract method::

    _complete(system: Sequence[str], user: str, tool: Mapping) -> dict

It must send the (multi-part) system prompt, one user message and the
``tool.json`` schema to a chat model and return the *input dict of the model's
tool call*. Raising ``TranslationError`` marks the call unusable: the item is
asked again (``max_attempts``), then recorded in ``ForecastTexts.failures`` and
forecast without text. Any other exception aborts ``translate_df``.

Classes:

- ``OpenAITranslator``   -- ``/chat/completions`` with tool calling via the
  official ``openai`` SDK. Works with OpenAI and OpenAI-compatible endpoints
  (``base_url=`` for vLLM, LM Studio, OpenRouter, ...).
- ``ScriptedTranslator`` -- canned/programmatic replies, no network: dry-runs,
  prompt inspection and tests.

The API key comes from ``OPENAI_API_KEY`` (or ``api_key=``) and is never
written to logs or error messages.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any, Callable

from openai import APIConnectionError, APIStatusError, APITimeoutError, OpenAI

from chronos.chronos3.text import TranslationError, Translator

__all__ = ["OpenAITranslator", "ScriptedTranslator"]

# HTTP statuses where retrying can succeed -> TranslationError (item is re-asked)
_TRANSIENT_STATUS = {408, 409, 429, 500, 502, 503, 504, 520, 521, 522, 524}


class OpenAITranslator(Translator):
    """``Translator`` over an OpenAI-compatible ``/chat/completions`` endpoint.

    Parameters
    ----------
    model
        Model id, e.g. "gpt-4o".
    api_key
        Defaults to ``OPENAI_API_KEY``.
    base_url
        Defaults to ``OPENAI_BASE_URL`` (so OpenAI-compatible servers work:
        "http://localhost:8000/v1" for vLLM, etc.).
    max_completion_tokens
        Cap on reply tokens when set; reasoning models need headroom.
    extra_body
        Provider-specific fields merged into the request body, e.g.
        ``{"reasoning_effort": "high"}``.
    timeout
        Per-call seconds; long system prompt + reasoning can take a while.
    **kwargs
        Passed to ``Translator`` (max_workers, context_length, max_attempts, ...).
    """

    def __init__(
        self,
        model: str,
        *,
        api_key: str | None = None,
        base_url: str | None = None,
        max_completion_tokens: int | None = None,
        extra_body: Mapping[str, Any] | None = None,
        timeout: float = 240.0,
        **kwargs,
    ):
        super().__init__(**kwargs)
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("no API key: pass api_key= or set OPENAI_API_KEY")
        # SDK retries disabled: the framework re-asks an item on TranslationError
        # already; double retry layers would multiply the calls.
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout, max_retries=0)
        self.model = model
        self.max_completion_tokens = max_completion_tokens
        self.extra_body = dict(extra_body or {})

    def _complete(self, system: Sequence[str], user: str, tool: Mapping[str, Any]) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "\n\n".join(system)},
                {"role": "user", "content": user},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": tool["input_schema"],
                    },
                }
            ],
            # not forced, so the model can reason before it calls the tool
            "tool_choice": "auto",
            "extra_body": self.extra_body,
        }
        if self.max_completion_tokens is not None:
            kwargs["max_completion_tokens"] = self.max_completion_tokens
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except (APIConnectionError, APITimeoutError) as e:
            raise TranslationError(f"OpenAI request failed: {type(e).__name__}") from e
        except APIStatusError as e:
            if e.status_code in _TRANSIENT_STATUS:
                raise TranslationError(f"OpenAI HTTP {e.status_code}") from e
            # 4xx (auth, model id, malformed request): retrying cannot fix it -> fatal
            raise RuntimeError(f"OpenAI HTTP {e.status_code}: {e.message}") from e
        if not resp.choices:
            raise TranslationError("OpenAI: no choices in reply")
        choice = resp.choices[0]
        if choice.finish_reason == "length":
            raise TranslationError("OpenAI: reply truncated (max_completion_tokens)")
        for call in (choice.message.tool_calls if choice.message else None) or []:
            if getattr(call.function, "name", None) != tool["name"]:
                continue
            args = call.function.arguments
            if isinstance(args, dict):  # the spec sends a JSON string; some proxies send the object
                return args
            try:
                args = json.loads(args)
            except (json.JSONDecodeError, TypeError) as e:
                raise TranslationError(
                    f"OpenAI: tool arguments not JSON: {str(args)[:200]!r}"
                ) from e
            if isinstance(args, dict):
                return args
        raise TranslationError(
            f"OpenAI: no {tool['name']} tool call (finish_reason={choice.finish_reason!r})"
        )


class ScriptedTranslator(Translator):
    """``Translator`` without a network: canned or computed replies.

    Use it to dry-run ``translate_df`` and inspect exactly what an LLM would be
    sent — every ``_complete`` call is appended to ``self.calls`` as
    ``(system_parts, user_message)`` — and for tests.

    Parameters
    ----------
    reply
        A fixed tool-call input dict returned for every item.
    responder
        ``fn(system, user, tool) -> dict`` computing the reply per call; raise
        ``TranslationError`` to simulate an unusable reply (item is retried,
        then recorded as a failure). Overrides ``reply``.
    """

    def __init__(
        self,
        reply: Mapping[str, Any] | None = None,
        *,
        responder: Callable[[Sequence[str], str, Mapping[str, Any]], dict[str, Any]] | None = None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.reply = dict(reply or {"per_variate": []})
        self.responder = responder
        self.calls: list[tuple[list[str], str]] = []

    def _complete(self, system: Sequence[str], user: str, tool: Mapping[str, Any]) -> dict[str, Any]:
        self.calls.append((list(system), user))
        if self.responder is not None:
            return self.responder(system, user, tool)
        return self.reply
