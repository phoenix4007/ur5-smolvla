from __future__ import annotations

import json
import os
from typing import Any


class OptionalOpenAIClient:
    """Thin optional OpenAI wrapper.

    The project still works without this package or without an API key. This
    keeps exhibit task routing deterministic and avoids unnecessary API calls.
    """

    def __init__(self, model: str | None = None) -> None:
        self.model = model or os.environ.get("OPENAI_MODEL", "")
        self.api_key = os.environ.get("OPENAI_API_KEY", "")
        self._client = None
        if self.api_key and self.model:
            try:
                from openai import OpenAI

                self._client = OpenAI(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None and bool(self.model)

    def answer_with_context(self, question: str, context: str) -> str | None:
        if not self.available or not context.strip():
            return None
        prompt = (
            "You are the exhibit host for a BS capstone UR5 cube-sorting robot. "
            "Answer from the provided project context only. Be concise, factual, "
            "and suitable for a visitor. If context is insufficient, say what is known."
        )
        try:
            response = self._client.responses.create(
                model=self.model,
                input=[
                    {"role": "system", "content": prompt},
                    {
                        "role": "user",
                        "content": f"Question: {question}\n\nProject context:\n{context}",
                    },
                ],
            )
            return getattr(response, "output_text", None) or None
        except Exception:
            return None

    def classify_task(self, text: str, allowed_tasks: dict[int, dict[str, Any]]) -> dict[str, Any] | None:
        if not self.available:
            return None
        allowed = {
            str(task_id): {
                "label": task.get("label"),
                "prompt": task.get("canonical_prompt"),
                "aliases": task.get("aliases", []),
            }
            for task_id, task in allowed_tasks.items()
        }
        try:
            response = self._client.responses.create(
                model=self.model,
                input=[
                    {
                        "role": "system",
                        "content": (
                            "Classify a visitor utterance for a robot exhibit. "
                            "Return strict JSON with keys intent, task_id, confidence, reason. "
                            "intent must be question, robot_task, or unsupported. "
                            "Only choose task ids from the allowed map."
                        ),
                    },
                    {
                        "role": "user",
                        "content": f"Allowed tasks:\n{json.dumps(allowed)}\n\nUtterance: {text}",
                    },
                ],
            )
            raw = getattr(response, "output_text", "") or ""
            start = raw.find("{")
            end = raw.rfind("}")
            if start >= 0 and end > start:
                return json.loads(raw[start : end + 1])
        except Exception:
            return None
        return None
