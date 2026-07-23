from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


@dataclass
class AuditEvent:
    event: str
    timestamp: str
    request: dict[str, Any] | None = None
    response: dict[str, Any] | None = None
    logprobs: Any = None
    error: str | None = None


@dataclass
class AuditTrail:
    events: list[AuditEvent] = field(default_factory=list)

    def record(
        self,
        event: str,
        *,
        request: dict[str, Any] | None = None,
        response: dict[str, Any] | None = None,
        logprobs: Any = None,
        error: str | None = None,
    ) -> None:
        self.events.append(
            AuditEvent(
                event=event,
                timestamp=utc_now(),
                request=request,
                response=response,
                logprobs=logprobs,
                error=error,
            )
        )

    def as_dict(self) -> list[dict[str, Any]]:
        return [asdict(event) for event in self.events]


def json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if hasattr(value, "model_dump"):
        return json_safe(value.model_dump(mode="json"))
    if hasattr(value, "__dict__"):
        return json_safe(vars(value))
    return str(value)


def integrity_hash(payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def write_output(payload: dict[str, Any], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
