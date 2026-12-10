"""Export recorded evaluation runs into docs/demo/runs.json for the GitHub Pages replay demo.

Usage:  python scripts/build_pages_demo.py
Reads results/<tag>__tasks.jsonl and .summary.json; writes a compact JSON the static page replays.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "demo" / "runs.json"
TAGS = {
    "teacher": "Teacher · Qwen2.5-7B",
    "student_base": "Student · Qwen2.5-1.5B (base)",
    "student_ft": "Student · Qwen2.5-1.5B (fine-tuned)",
}
MAX_OBS = 1200  # keep the page light: long tool outputs are clipped


def clip(text, n=MAX_OBS):
    text = "" if text is None else str(text)
    return text if len(text) <= n else text[:n] + f"\n… [{len(text) - n} more characters]"


def inner(text, key):
    """Events store the raw model reply; pull one field out of it when it parses."""
    try:
        return json.loads(text).get(key)
    except (ValueError, AttributeError, TypeError):
        return None


def compact_event(e):
    t = e.get("type")
    if t == "plan":
        return {"type": "plan", "plan": e.get("plan") or [], "ok": e.get("ok", True)}
    if t == "action":
        return {"type": "action", "tool": e.get("tool"), "args": e.get("args"), "thought": e.get("thought")}
    if t == "observation":
        return {"type": "observation", "tool": e.get("tool"), "text": clip(e.get("observation")), "ok": e.get("ok", True)}
    if t == "reflection":
        return {"type": "reflection", "text": clip(e.get("reflection") or inner(e.get("text", ""), "reflection") or e.get("text"), 600)}
    if t == "invalid":
        return {"type": "invalid", "text": clip(e.get("text"), 600), "error": e.get("error")}
    if t == "final":
        return {"type": "final", "answer": e.get("answer"), "thought": e.get("thought")}
    return {"type": t or "unknown", "text": clip(json.dumps(e), 600)}


def main():
    runs, summaries = {}, {}
    for tag in TAGS:
        path = ROOT / "results" / f"{tag}__tasks.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            runs.setdefault(r["task_id"], {"question": r["question"], "gold": r.get("gold"), "template": r.get("template"), "runs": {}})
            runs[r["task_id"]]["runs"][tag] = {
                "model": r.get("model"),
                "events": [compact_event(e) for e in r.get("events", [])],
                "final_answer": r.get("final_answer"),
                "correct": r.get("correct"),
                "failure_mode": r.get("failure_mode"),
                "steps": r.get("steps"),
                "n_tool_calls": r.get("n_tool_calls"),
                "n_tool_errors": r.get("n_tool_errors"),
                "latency_s": r.get("wall_time_s"),
                "completion_tokens": r.get("completion_tokens"),
            }
        summaries[tag] = json.loads((ROOT / "results" / f"{tag}__tasks.summary.json").read_text(encoding="utf-8"))

    tasks = [{"task_id": k, **v} for k, v in sorted(runs.items())]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"labels": TAGS, "summaries": summaries, "tasks": tasks}, ensure_ascii=False), encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT)}: {len(tasks)} tasks, {OUT.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
