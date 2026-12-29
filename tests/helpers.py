from __future__ import annotations

from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def chat_request(
    prompt: Any = "How do I reset my password?",
    *,
    model: str = "test-model",
    system: Any = None,
    context: list[dict[str, Any]] | None = None,
    **extra: Any,
) -> dict[str, Any]:
    messages: list[dict[str, Any]] = []
    if system is not None:
        if isinstance(system, list):
            messages.extend(system)
        else:
            messages.append({"role": "system", "content": system})
    if context:
        messages.extend(context)
    messages.append({"role": "user", "content": prompt})
    payload: dict[str, Any] = {"model": model, "messages": messages}
    payload.update(extra)
    return payload

