from __future__ import annotations

import json
import math
from typing import Any

from openai import OpenAI

from .audit import AuditTrail, json_safe


class ChatCompletionsJsonClient:
    """Auditable Chat Completions client with token logprob capture."""

    def __init__(self, model: str, audit: AuditTrail, client: OpenAI | None = None) -> None:
        self.model = model
        self.audit = audit
        self.client = client or OpenAI()
        self.last_logprobs: list[dict[str, Any]] = []
        self.last_logprob_confidence: float | None = None

    def request_json(
        self,
        *,
        event: str,
        instructions: str,
        prompt: str,
        schema_name: str,
        schema: dict[str, Any],
    ) -> dict[str, Any]:
        request_metadata = {
            "model": self.model,
            "endpoint": "chat.completions",
            "messages": [
                {"role": "system", "content": instructions},
                {"role": "user", "content": prompt},
            ],
            # "reasoning_effort": "low",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema_name,
                    "strict": True,
                    "schema": schema,
                },
            },
            "temperature": 0.1,
            "logprobs": True,
            "top_logprobs": 5,
        }
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "system", "content": instructions},
                    {"role": "user", "content": prompt},
                ],
                # reasoning_effort="low",
                temperature=0.1,
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": schema_name,
                        "strict": True,
                        "schema": schema,
                    },
                },
                logprobs=True,
                top_logprobs=5,
            )
            choice = response.choices[0]
            output_text = choice.message.content or ""
            parsed = json_safe(json.loads(output_text))
            raw_logprobs = getattr(choice, "logprobs", None)
            content_logprobs = getattr(raw_logprobs, "content", None) or []
            self.last_logprobs = json_safe(content_logprobs)
            probabilities = [
                math.exp(float(item["logprob"]))
                for item in self.last_logprobs
                if isinstance(item, dict) and item.get("logprob") is not None
            ]
            self.last_logprob_confidence = (
                sum(probabilities) / len(probabilities) if probabilities else None
            )
            response_metadata = {
                "id": getattr(response, "id", None),
                "request_id": getattr(response, "_request_id", None),
                "finish_reason": getattr(choice, "finish_reason", None),
                "model": getattr(response, "model", self.model),
                "usage": json_safe(getattr(response, "usage", None)),
                "output_text": output_text,
                "logprob_confidence": self.last_logprob_confidence,
            }
            self.audit.record(
                event,
                request=request_metadata,
                response=response_metadata,
                logprobs=self.last_logprobs,
            )
            return parsed
        except Exception as exc:
            self.last_logprobs = []
            self.last_logprob_confidence = None
            self.audit.record(event, request=request_metadata, error=f"{type(exc).__name__}: {exc}")
            raise
