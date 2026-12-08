"""External benchmark subsets: GSM8K (run through the agent) and BFCL simple (single-turn function calling)."""
from __future__ import annotations

import json
import re

from agentforge.guardrails import extract_json


def gsm8k_tasks(n: int, world: str, seed: int = 0) -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="test").shuffle(seed=seed).select(range(n))
    tasks = []
    for i, r in enumerate(ds):
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        tasks.append({"id": f"gsm8k-{i:04d}", "world": world, "template": "gsm8k",
                      "question": r["question"] + " Give the final answer as a number.",
                      "answer": float(ans), "answer_type": "number"})
    return tasks


# ----------------------------------------------------------------------------- BFCL
BFCL_SYSTEM = """You can call exactly one of these functions to answer the user:
{functions}

Reply with ONE JSON object and nothing else: {{"tool": "<function name>", "args": {{...}}}}"""


def _load_json_lines(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def bfcl_items(repo: str, q_file: str, a_file: str, n: int) -> list[dict]:
    """Load BFCL questions + possible answers from the HF dataset repo (JSON-lines files)."""
    from huggingface_hub import hf_hub_download
    qs = _load_json_lines(hf_hub_download(repo, q_file, repo_type="dataset"))
    ans = {a["id"]: a["ground_truth"] for a in _load_json_lines(hf_hub_download(repo, a_file, repo_type="dataset"))}
    items = []
    for q in qs:
        if q["id"] not in ans:
            continue
        turns = q["question"][0] if q["question"] and isinstance(q["question"][0], list) else q["question"]
        user = "\n".join(m["content"] for m in turns if m.get("role") == "user")
        items.append({"id": q["id"], "user": user, "functions": q["function"], "ground_truth": ans[q["id"]]})
        if len(items) >= n:
            break
    return items


def _norm(v):
    if isinstance(v, str):
        return re.sub(r"\s+", " ", v.strip().lower())
    if isinstance(v, float) and v.is_integer():
        return int(v)
    if isinstance(v, list):
        return [_norm(x) for x in v]
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    return v


def bfcl_score(pred_text: str, ground_truth: list[dict]) -> tuple[bool, bool, str]:
    """Return (valid_json_call, correct, reason). AST-style match on name + argument values."""
    obj = extract_json(pred_text)
    if not obj or not isinstance(obj.get("tool"), str) or not isinstance(obj.get("args", {}), dict):
        return False, False, "invalid_format"
    gt = ground_truth[0]
    fname, expected = next(iter(gt.items()))
    if obj["tool"] != fname:
        return True, False, "wrong_function"
    args = obj.get("args", {})
    for k, allowed in expected.items():
        optional = "" in allowed
        if k not in args:
            if optional:
                continue
            return True, False, f"missing_arg:{k}"
        if _norm(args[k]) not in [_norm(a) for a in allowed if a != ""]:
            return True, False, f"wrong_value:{k}"
    extra = [k for k in args if k not in expected]
    if extra:
        return True, False, f"unexpected_arg:{extra[0]}"
    return True, True, "ok"


def bfcl_messages(item: dict) -> list[dict]:
    fns = "\n".join(json.dumps(f) for f in item["functions"])
    return [{"role": "system", "content": BFCL_SYSTEM.format(functions=fns)},
            {"role": "user", "content": item["user"]}]
