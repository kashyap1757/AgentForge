"""Build SFT datasets from trajectories (rejection sampling + ablation subsets).

python -m agentforge.data --traj data/trajectories/teacher_train.jsonl --filter strict
python -m agentforge.data --traj data/trajectories/teacher_train.jsonl --filter unfiltered
"""
from __future__ import annotations

import argparse
import random
from collections import Counter, defaultdict
from pathlib import Path

from agentforge.config import load_config, read_jsonl, write_jsonl

FILTERS = {
    "strict": lambda t: t["clean"],                 # correct + finished + every call valid
    "correct_only": lambda t: t["correct"],         # correct, may contain invalid calls / errors
    "unfiltered": lambda t: t["final_answer"] is not None,
}


def select(trajs: list[dict], how: str, max_per_task: int) -> list[dict]:
    keep = [t for t in trajs if FILTERS[how](t)]
    by_task = defaultdict(list)
    for t in keep:
        by_task[t["task_id"]].append(t)
    out = []
    for tid, ts in by_task.items():
        ts.sort(key=lambda t: (t["steps"], t["n_tool_errors"], t["completion_tokens"]))  # prefer short, clean
        out.extend(ts[:max_per_task])
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--traj", required=True, nargs="+", help="one or more trajectory jsonl files")
    ap.add_argument("--filter", default=None, choices=list(FILTERS))
    ap.add_argument("--max-per-task", type=int, default=None)
    ap.add_argument("--name", default=None, help="dataset name prefix")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    how = args.filter or cfg["data"]["filter"]
    mpt = args.max_per_task or cfg["data"]["max_per_task"]
    trajs = [t for p in args.traj for t in read_jsonl(p)]
    chosen = select(trajs, how, mpt)
    rng = random.Random(cfg["seed"])
    rng.shuffle(chosen)

    name = args.name or Path(args.traj[0]).stem + f"-{how}"
    out_dir = Path(cfg["paths"]["sft_dir"])
    rows = [{"messages": t["messages"], "task_id": t["task_id"], "template": t["template"]} for t in chosen]
    write_jsonl(out_dir / f"{name}-all.jsonl", rows)
    print(f"{len(trajs)} trajectories -> {len(rows)} kept with filter '{how}'")
    print("templates:", dict(Counter(r["template"] for r in rows)))
    for n in cfg["data"]["sizes"]:
        if n <= len(rows):
            write_jsonl(out_dir / f"{name}-{n}.jsonl", rows[:n])   # nested subsets: 100 subset of 300 ...
            print(f"wrote {name}-{n}.jsonl")
        else:
            print(f"skip size {n}: only {len(rows)} trajectories available")


if __name__ == "__main__":
    main()
