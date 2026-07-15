from __future__ import annotations

import re
from typing import Any

from .config import load_yaml, workspace_str
from .knowledge_base import ProjectKnowledgeBase
from .llm import OptionalOpenAIClient
from .schemas import TaskSelection


QUESTION_WORDS = {
    "what", "why", "how", "when", "where", "who", "explain", "tell", "describe",
    "difference", "working", "architecture", "dataset", "training", "checkpoint",
    "libero", "smolvla", "digital", "twin", "agent", "agents",
}

ACTION_WORDS = {
    "pick", "place", "move", "sort", "put", "grab", "lift", "execute", "run",
    "demo", "perform", "show",
}


class ExhibitHostTaskGroundingAgent:
    """Visitor-facing agent for project Q&A and safe task grounding."""

    def __init__(self, registry_path=None, model: str | None = None) -> None:
        self.registry = load_yaml(registry_path) if registry_path else load_yaml()
        self.tasks = {
            int(task_id): task
            for task_id, task in dict(self.registry.get("tasks", {})).items()
            if int(task_id) in set(self.registry.get("project", {}).get("supported_task_ids", []))
        }
        self.knowledge = ProjectKnowledgeBase()
        self.llm = OptionalOpenAIClient(model=model)

    def answer_question(self, text: str) -> str:
        cached = self.knowledge.cached_answer(text)
        if cached:
            return cached
        local = self.knowledge.local_answer(text)
        if self.knowledge.has_direct_answer(text):
            self.knowledge.remember_answer(text, local)
            return local
        context = self.knowledge.context_for_llm(text)
        llm_answer = self.llm.answer_with_context(text, context) if context else None
        answer = llm_answer or local
        self.knowledge.remember_answer(text, answer)
        return answer

    def _deterministic_task_match(self, text: str) -> tuple[int | None, float, str]:
        lower = text.lower()
        explicit_far = any(word in lower for word in ["far", "farthest", "back cube", "rear cube"])
        if explicit_far:
            return None, 0.0, "The public exhibit only supports closest-cube tasks right now."

        scores: dict[int, float] = {}
        for task_id, task in self.tasks.items():
            score = 0.0
            color = str(task.get("color", "")).lower()
            if color and re.search(rf"\b{re.escape(color)}\b", lower):
                score += 3.0
            for alias in task.get("aliases", []):
                if str(alias).lower() in lower:
                    score += 1.2
            if task.get("target_bin") and "bin" in lower:
                score += 0.5
            scores[int(task_id)] = score

        if not scores:
            return None, 0.0, "No supported task matched."
        best_id = max(scores, key=scores.get)
        best_score = scores[best_id]
        if best_score <= 0:
            return None, 0.0, "No supported color/task was mentioned."
        confidence = min(0.98, 0.45 + (best_score / 6.0))
        return best_id, confidence, "Matched by supported demo color and task aliases."

    def classify(self, text: str) -> TaskSelection:
        clean = text.strip()
        if not clean:
            return TaskSelection(intent="unsupported", text=text, reason="Empty visitor input.")

        lower = clean.lower()
        has_action = any(re.search(rf"\b{word}\b", lower) for word in ACTION_WORDS)
        has_question = clean.endswith("?") or any(re.search(rf"\b{word}\b", lower) for word in QUESTION_WORDS)

        task_id, confidence, reason = self._deterministic_task_match(clean)
        if has_action and task_id is not None:
            task = self.tasks[task_id]
            return TaskSelection(
                intent="robot_task",
                text=clean,
                task_id=task_id,
                label=str(task.get("label", f"Task {task_id}")),
                canonical_prompt=str(task["canonical_prompt"]),
                checkpoint_path=workspace_str(str(task["checkpoint_path"])),
                source_cube=str(task["source_cube"]),
                target_bin=str(task["target_bin"]),
                confidence=confidence,
                reason=reason,
            )

        if has_question and task_id is None:
            answer = self.answer_question(clean)
            return TaskSelection(intent="question", text=clean, answer=answer, confidence=1.0, reason="Answered from local project knowledge base.")

        if has_action and task_id is None:
            return TaskSelection(
                intent="unsupported",
                text=clean,
                confidence=0.0,
                reason=reason + " Supported demos are closest red cube and closest green cube.",
            )

        # LLM classification is only a fallback when text is ambiguous.
        llm_class = self.llm.classify_task(clean, self.tasks)
        if llm_class and llm_class.get("intent") == "robot_task":
            try:
                llm_task_id = int(llm_class.get("task_id"))
            except Exception:
                llm_task_id = -1
            if llm_task_id in self.tasks:
                task = self.tasks[llm_task_id]
                return TaskSelection(
                    intent="robot_task",
                    text=clean,
                    task_id=llm_task_id,
                    label=str(task.get("label", f"Task {llm_task_id}")),
                    canonical_prompt=str(task["canonical_prompt"]),
                    checkpoint_path=workspace_str(str(task["checkpoint_path"])),
                    source_cube=str(task["source_cube"]),
                    target_bin=str(task["target_bin"]),
                    confidence=float(llm_class.get("confidence", 0.75)),
                    reason=str(llm_class.get("reason", "Classified by LLM fallback.")),
                )

        answer = self.answer_question(clean)
        return TaskSelection(intent="question", text=clean, answer=answer, confidence=1.0, reason="Answered from local project knowledge base.")

    def select_task_by_id(self, task_id: int) -> TaskSelection:
        task_id = int(task_id)
        if task_id not in self.tasks:
            return TaskSelection(
                intent="unsupported",
                text=f"task {task_id}",
                reason="Supported demo task ids are 0 and 2.",
            )
        task = self.tasks[task_id]
        return TaskSelection(
            intent="robot_task",
            text=f"task {task_id}",
            task_id=task_id,
            label=str(task.get("label", f"Task {task_id}")),
            canonical_prompt=str(task["canonical_prompt"]),
            checkpoint_path=workspace_str(str(task["checkpoint_path"])),
            source_cube=str(task["source_cube"]),
            target_bin=str(task["target_bin"]),
            confidence=1.0,
            reason="Selected explicitly by task id.",
        )

    def supported_tasks_summary(self) -> str:
        lines = []
        for task_id, task in sorted(self.tasks.items()):
            lines.append(f"Task {task_id}: {task['canonical_prompt']} ({workspace_str(task['checkpoint_path'])})")
        return "\n".join(lines)
