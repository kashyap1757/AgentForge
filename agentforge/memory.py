"""Short-term (per-episode) and long-term (cross-episode) memory."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ShortTermMemory:
    """Observations and tool errors within one episode."""
    steps: list[dict] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    invalid_replies: list[str] = field(default_factory=list)
    last_invalid_repeat: bool = False

    def add_step(self, tool: str, args: dict, observation: str, ok: bool) -> None:
        self.steps.append({"tool": tool, "args": args, "observation": observation[:300], "ok": ok})
        if not ok:
            self.errors.append(f"{tool}: {observation[:200]}")

    def last_failure_is_repeat(self) -> bool:
        """True if the latest step failed and the identical call already failed earlier in the episode."""
        if not self.steps or self.steps[-1]["ok"]:
            return False
        key = lambda s: (s["tool"], json.dumps(s["args"], sort_keys=True))
        last = key(self.steps[-1])
        return any(not s["ok"] and key(s) == last for s in self.steps[:-1])

    def add_invalid_reply(self, text: str) -> bool:
        """Record a rejected reply; return True if the identical reply was already rejected before."""
        t = text.strip()
        seen = t in self.invalid_replies
        self.invalid_replies.append(t)
        return seen

    def add_error(self, msg: str) -> None:
        self.errors.append(msg[:200])

    def error_summary(self, last: int = 3) -> str:
        if not self.errors:
            return "none"
        return "\n".join(f"- {e}" for e in self.errors[-last:])


_WORD = re.compile(r"[a-z]+")


class LongTermMemory:
    """Lessons learned from past failures, stored as JSON and retrieved by template / keyword overlap."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.lessons: list[dict] = []
        if self.path.exists():
            self.lessons = json.loads(self.path.read_text(encoding="utf-8"))

    def add(self, task: dict, lesson: str) -> None:
        self.lessons.append({"template": task.get("template"), "question": task["question"], "lesson": lesson})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.lessons[-500:], indent=2), encoding="utf-8")

    def retrieve(self, task: dict, k: int = 3) -> list[str]:
        q = set(_WORD.findall(task["question"].lower()))

        def score(l):
            s = len(q & set(_WORD.findall(l["question"].lower())))
            return s + (5 if l.get("template") and l.get("template") == task.get("template") else 0)

        ranked = sorted(self.lessons, key=score, reverse=True)
        seen, out = set(), []
        for l in ranked:
            if score(l) > 0 and l["lesson"] not in seen:
                seen.add(l["lesson"])
                out.append(l["lesson"])
            if len(out) >= k:
                break
        return out
