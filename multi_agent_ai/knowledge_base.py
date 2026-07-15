from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import REPO_ROOT, ensure_output_dir


DOC_PATHS = [
    "AUTOMATIC_DATASET_COLLECTION_CHAPTER.md",
    "THESIS_CHAPTER_TASK0_FINE_TUNING.md",
    "LIBERO_UR5_CUBE_SORTING_ENV.md",
    "DIGITAL_TWIN_SETUP.md",
    "REAL_UR5_URSIM_WORKFLOW.md",
    "PI05_UR5_CUBE_SORTING_WORKFLOW.md",
    "lerobot-remote/README.md",
    "tasks/lessons.md",
]


STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does",
    "for", "from", "how", "i", "in", "is", "it", "of", "on", "or", "our",
    "project", "robot", "the", "this", "to", "ur5", "what", "why", "with",
}


@dataclass(frozen=True)
class Snippet:
    path: str
    heading: str
    text: str
    score: float


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-zA-Z0-9_]+", text.lower())
        if len(token) > 2 and token not in STOPWORDS
    ]


def _split_markdown(path: Path) -> list[tuple[str, str]]:
    if not path.exists():
        return []
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections: list[tuple[str, list[str]]] = []
    current_heading = path.name
    current_lines: list[str] = []
    for line in text.splitlines():
        if line.startswith("#"):
            if current_lines:
                sections.append((current_heading, current_lines))
            current_heading = line.strip("# ").strip() or path.name
            current_lines = []
        else:
            current_lines.append(line)
    if current_lines:
        sections.append((current_heading, current_lines))

    out: list[tuple[str, str]] = []
    for heading, lines in sections:
        body = "\n".join(lines).strip()
        if len(body) < 80:
            continue
        paragraphs = re.split(r"\n\s*\n", body)
        buffer: list[str] = []
        size = 0
        for para in paragraphs:
            para = para.strip()
            if not para:
                continue
            buffer.append(para)
            size += len(para)
            if size >= 1200:
                out.append((heading, "\n\n".join(buffer)))
                buffer = []
                size = 0
        if buffer:
            out.append((heading, "\n\n".join(buffer)))
    return out


class ProjectKnowledgeBase:
    """Small local retriever over the project docs.

    It keeps Q&A cheap by using local retrieval and templated answers first.
    An LLM, if configured by the caller, only sees a few short snippets.
    """

    def __init__(self, doc_paths: list[str] | None = None) -> None:
        self.doc_paths = doc_paths or DOC_PATHS
        self._snippets = self._load_snippets()
        self.cache_path = ensure_output_dir("outputs/agentic_exhibit/cache") / "qa_cache.json"
        self._cache = self._load_cache()

    def _load_snippets(self) -> list[Snippet]:
        snippets: list[Snippet] = []
        for rel in self.doc_paths:
            path = REPO_ROOT / rel
            for heading, text in _split_markdown(path):
                snippets.append(Snippet(path=rel, heading=heading, text=text, score=0.0))
        return snippets

    def _load_cache(self) -> dict[str, str]:
        if not self.cache_path.exists():
            return {}
        try:
            data = json.loads(self.cache_path.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    def save_cache(self) -> None:
        self.cache_path.write_text(json.dumps(self._cache, indent=2), encoding="utf-8")

    def cached_answer(self, question: str) -> str | None:
        key = " ".join(_tokens(question))
        return self._cache.get(key)

    def remember_answer(self, question: str, answer: str) -> None:
        key = " ".join(_tokens(question))
        if key:
            self._cache[key] = answer
            self.save_cache()

    @staticmethod
    def has_direct_answer(question: str) -> bool:
        lower = question.lower()
        return (
            ("why" in lower and ("two" in lower or "2" in lower) and ("cube" in lower or "task" in lower))
            or "what is libero" in lower
            or lower.strip() == "libero"
            or "what is smolvla" in lower
            or lower.strip() == "smolvla"
        )

    def retrieve(self, question: str, limit: int = 5) -> list[Snippet]:
        q_tokens = _tokens(question)
        if not q_tokens:
            return []
        q_set = set(q_tokens)
        scored: list[Snippet] = []
        for snippet in self._snippets:
            text_tokens = _tokens(snippet.heading + " " + snippet.text)
            if not text_tokens:
                continue
            text_set = set(text_tokens)
            overlap = len(q_set & text_set)
            phrase_bonus = sum(1 for token in q_set if token in snippet.text.lower()) * 0.15
            score = overlap + phrase_bonus
            if score <= 0:
                continue
            scored.append(Snippet(snippet.path, snippet.heading, snippet.text, score))
        scored.sort(key=lambda item: item.score, reverse=True)
        return scored[:limit]

    def local_answer(self, question: str) -> str:
        lower = question.lower()
        if "why" in lower and ("two" in lower or "2" in lower) and ("cube" in lower or "task" in lower):
            return (
                "Right now the exhibit exposes two manipulation skills: task 0 for the closest red cube and task 2 "
                "for the closest green cube. The other two suite tasks are far-cube variants, but they are not part "
                "of the public demo until their checkpoints, real-table layout injection, and guarded execution gates "
                "are validated to the same reliability level. This is an engineering safety choice, not a limitation "
                "of the LIBERO suite itself."
            )
        if "what is libero" in lower or "libero" == lower.strip():
            return (
                "LIBERO is the benchmark/simulation framework used here to define tabletop manipulation tasks. "
                "This project adds a custom UR5 cube-sorting suite on top of it, so the robot can train and evaluate "
                "vision-language-action policies with fixed task ids and natural-language instructions."
            )
        if "what is smolvla" in lower or "smolvla" == lower.strip():
            return (
                "SmolVLA is the vision-language-action policy family used for the demo. It consumes camera images, "
                "robot state, and a language prompt, then predicts robot actions for the cube-sorting task."
            )
        snippets = self.retrieve(question, limit=3)
        if not snippets:
            return (
                "I can answer questions about the UR5 cube-sorting setup, LIBERO environment, dataset collection, "
                "SmolVLA fine-tuning, digital twin calibration, and real-robot replay. Please ask about one of those."
            )
        answer_lines = [
            "Here is the project-grounded answer from the retained documentation:",
        ]
        for snippet in snippets:
            compact = re.sub(r"\s+", " ", snippet.text).strip()
            if len(compact) > 520:
                compact = compact[:520].rsplit(" ", 1)[0] + "..."
            answer_lines.append(f"- {snippet.heading} ({snippet.path}): {compact}")
        return "\n".join(answer_lines)

    def context_for_llm(self, question: str, limit: int = 4) -> str:
        parts = []
        for snippet in self.retrieve(question, limit=limit):
            text = re.sub(r"\s+", " ", snippet.text).strip()
            parts.append(f"[{snippet.path} | {snippet.heading}]\n{text[:1000]}")
        return "\n\n".join(parts)
