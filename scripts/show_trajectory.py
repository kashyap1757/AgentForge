"""Viva demo: print one saved trajectory step by step, with the verifier's verdict.

python scripts/show_trajectory.py                                   # first clean teacher trajectory
python scripts/show_trajectory.py --task world_000-001              # a specific task
python scripts/show_trajectory.py --file results/student_ft__tasks.jsonl --failed   # first failure
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.stdout.reconfigure(encoding="utf-8")

ap = argparse.ArgumentParser()
ap.add_argument("--file", default="data/trajectories/teacher_train.jsonl")
ap.add_argument("--task", default=None)
ap.add_argument("--failed", action="store_true", help="show the first incorrect trajectory")
args = ap.parse_args()

rows = [json.loads(l) for l in open(ROOT / args.file, encoding="utf-8") if l.strip()]
if args.task:
    rows = [r for r in rows if r["task_id"] == args.task]
elif args.failed:
    rows = [r for r in rows if not r.get("correct")]
else:
    rows = [r for r in rows if r.get("clean")] or rows
if not rows:
    sys.exit("no matching trajectory")
r = rows[0]

print(f"TASK {r['task_id']}  ({r.get('template', '')})  model: {r['model']}")
print(f"Q: {r['question']}\n")
for e in r["events"]:
    t = e["type"]
    if t == "plan":
        print("PLAN     ", e.get("plan") or e["text"][:200])
    elif t == "action":
        print(f"ACT      {e['tool']}: {json.dumps(e['args'])[:220]}")
    elif t == "observation":
        obs = e["observation"].replace("\n", " | ")
        print(f"{'OBSERVE ' if e['ok'] else 'ERROR   '} {obs[:220]}")
    elif t == "invalid":
        print(f"REJECTED {e['error'][:200]}")
    elif t == "reflection":
        print(f"REFLECT  {(e.get('reflection') or e['text'])[:220]}")
    elif t == "final":
        print(f"FINAL    {e.get('answer')}" + ("   (forced by step limit)" if e.get("forced") else ""))
print()
print(f"gold answer: {r.get('gold')}   correct: {r.get('correct')}   clean: {r.get('clean')}   "
      f"failure mode: {r.get('failure_mode')}")
print(f"steps: {r['steps']}   tool calls: {r['n_tool_calls']}   invalid replies: {r['n_invalid']}   "
      f"tool errors: {r['n_tool_errors']}   model time: {r['llm_latency_s']} s")
