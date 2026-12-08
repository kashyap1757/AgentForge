"""Automatic verification of trajectories: final-answer check + tool-call validity."""
from __future__ import annotations

import re

_NUM = re.compile(r"-?\d+(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    return [float(x) for x in _NUM.findall(text.replace(",", ""))]


def check_answer(pred: str | None, gold, answer_type: str) -> bool:
    if pred is None:
        return False
    pred = str(pred).strip()
    if answer_type == "number":
        nums = _numbers(pred)
        if not nums or len(nums) > 3:          # refuse answers that list many numbers
            return False
        g = float(gold)
        tol = max(0.011, abs(g) * 1e-3)
        return any(abs(n - g) <= tol for n in nums)
    norm = lambda s: re.sub(r"[^a-z0-9 ]", "", s.lower()).strip()
    p, g = norm(pred), norm(str(gold))
    return bool(g) and g in p and len(p) <= len(g) + 40


def failure_mode(traj: dict, correct: bool) -> str:
    if correct:
        return "success"
    if traj["final_answer"] is None:
        return "no_final_answer"
    kinds = traj.get("error_kinds", [])
    if kinds and kinds.count("parse_error") + kinds.count("truncated") >= 2:
        return "format_errors"
    if traj.get("n_tool_errors", 0) >= 3:
        return "tool_error_loop"
    if traj.get("n_tool_calls", 0) == 0:
        return "answered_without_tools"
    return "wrong_answer"


def verify(traj: dict, task: dict, max_steps: int) -> dict:
    correct = check_answer(traj["final_answer"], task["answer"], task["answer_type"])
    clean = (correct and traj["stop_reason"] == "final_answer" and traj["n_invalid"] == 0
             and traj.get("n_reflection_invalid", 0) == 0 and traj["steps"] <= max_steps)
    return {"correct": correct, "clean": clean, "failure_mode": failure_mode(traj, correct),
            "gold": task["answer"]}
