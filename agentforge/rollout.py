"""Teacher rollouts: run the agent on training tasks and save every verified trajectory.

python -m agentforge.rollout --model teacher --split train
python -m agentforge.rollout --model teacher --split train --no-reflection --out data/trajectories/teacher_noreflect.jsonl

Resumable: (task_id, sample) pairs already in the output file are skipped.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from agentforge.agent import Agent
from agentforge.config import append_jsonl, load_config, read_jsonl
from agentforge.llm import make_llm
from agentforge.verify import verify


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    ap.add_argument("--model", default="teacher", help="key under models: in the config")
    ap.add_argument("--split", default="train")
    ap.add_argument("--samples", type=int, default=None, help="rollouts per task (default: config)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--limit", type=int, default=None, help="only the first N tasks (for a dry run)")
    ap.add_argument("--no-reflection", action="store_true")
    ap.add_argument("--no-plan", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    tasks = read_jsonl(Path(cfg["paths"]["tasks_dir"]) / f"{args.split}.jsonl")
    if not tasks:
        raise SystemExit("No tasks found. Run: python -m agentforge.tasks.generator")
    tasks = tasks[: args.limit] if args.limit else tasks
    k = args.samples or cfg["rollout"]["samples_per_task"]
    temp = args.temperature if args.temperature is not None else (cfg["rollout"]["temperature"] if k > 1 else None)

    tag = f"{args.model}_{args.split}" + ("_noreflect" if args.no_reflection else "") + ("_noplan" if args.no_plan else "")
    out = Path(args.out) if args.out else Path(cfg["paths"]["traj_dir"]) / f"{tag}.jsonl"
    done = {(r["task_id"], r["sample"]) for r in read_jsonl(out)}

    llm = make_llm(cfg["models"][args.model])
    agent = Agent(llm, cfg, cfg["paths"]["world_dir"], use_plan=not args.no_plan,
                  use_reflection=not args.no_reflection, temperature=temp)

    stats = Counter()
    todo = [(t, s) for t in tasks for s in range(k) if (t["id"], s) not in done]
    print(f"{len(todo)} rollouts to run -> {out}")
    for i, (task, s) in enumerate(todo, 1):
        try:
            traj = agent.run(task)
        except Exception as e:  # keep going on backend hiccups; the task can be retried by re-running
            print(f"[{i}/{len(todo)}] {task['id']} crashed: {e}")
            stats["crashed"] += 1
            continue
        traj.update(sample=s, template=task["template"], world=task["world"], **verify(traj, task, cfg["agent"]["max_steps"]))
        append_jsonl(out, traj)
        stats["correct"] += traj["correct"]
        stats["clean"] += traj["clean"]
        stats["n"] += 1
        if i % 10 == 0 or i == len(todo):
            print(f"[{i}/{len(todo)}] success {stats['correct']}/{stats['n']}  clean {stats['clean']}  "
                  f"last {traj['llm_latency_s']:.1f}s")
    print(dict(stats))


if __name__ == "__main__":
    main()
