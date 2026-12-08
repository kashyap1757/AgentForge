"""Evaluation: held-out tasks, GSM8K and BFCL subsets, plus a comparison table.

python -m agentforge.evaluate run --model student_base --bench tasks
python -m agentforge.evaluate run --model student_ft   --bench tasks gsm8k bfcl
python -m agentforge.evaluate run --model teacher      --bench tasks --no-reflection --tag teacher-noreflect
python -m agentforge.evaluate compare            # -> results/comparison.md
"""
from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from agentforge.config import dump_json, load_config, read_jsonl, write_jsonl


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    calls = sum(r["n_tool_calls"] for r in rows)
    attempts = calls + sum(r["n_invalid"] for r in rows)
    ok_calls = calls - sum(r["n_tool_errors"] for r in rows)
    return {
        "n": n,
        "success_rate": round(sum(r["correct"] for r in rows) / n, 4),
        "tool_call_validity": round(calls / attempts, 4) if attempts else None,      # passed the guardrail
        "tool_call_success": round(ok_calls / attempts, 4) if attempts else None,    # valid AND executed fine
        "avg_steps": round(statistics.mean(r["steps"] for r in rows), 2),
        "avg_latency_s": round(statistics.mean(r["llm_latency_s"] for r in rows), 2),
        "avg_completion_tokens": round(statistics.mean(r["completion_tokens"] for r in rows), 1),
        "failure_modes": dict(Counter(r["failure_mode"] for r in rows)),
        "success_by_template": {t: round(sum(r["correct"] for r in rows if r["template"] == t) /
                                         sum(1 for r in rows if r["template"] == t), 3)
                                for t in sorted({r["template"] for r in rows})},
    }


def run_agent_bench(cfg, llm, tasks, args, out_path: Path) -> dict:
    from agentforge.agent import Agent
    from agentforge.verify import verify
    agent = Agent(llm, cfg, cfg["paths"]["world_dir"], use_plan=not args.no_plan,
                  use_reflection=not args.no_reflection, use_long_term_memory=args.ltm or None)
    done = {r["task_id"]: r for r in read_jsonl(out_path)}
    rows = list(done.values())
    for i, t in enumerate(tasks, 1):
        if t["id"] in done:
            continue
        traj = agent.run(t)
        v = verify(traj, t, cfg["agent"]["max_steps"])
        agent.learn(t, traj, v["correct"])
        traj.update(template=t["template"], **v)
        rows.append(traj)
        with open(out_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(traj, ensure_ascii=False) + "\n")
        if i % 10 == 0:
            print(f"  [{i}/{len(tasks)}] success so far {sum(r['correct'] for r in rows)}/{len(rows)}")
    return summarize(rows)


def run_bfcl(cfg, llm, out_path: Path) -> dict:
    from agentforge.benchmarks import bfcl_items, bfcl_messages, bfcl_score
    e = cfg["eval"]
    items = bfcl_items(e["bfcl_repo"], e["bfcl_questions_file"], e["bfcl_answers_file"], e["bfcl_n"])
    rows = []
    for it in items:
        g = llm.chat(bfcl_messages(it), temperature=0.0)
        valid, correct, reason = bfcl_score(g.text, it["ground_truth"])
        rows.append({"id": it["id"], "pred": g.text, "valid": valid, "correct": correct, "reason": reason,
                     "latency_s": g.latency_s})
    write_jsonl(out_path, rows)
    return {"n": len(rows), "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4),
            "valid_call_rate": round(sum(r["valid"] for r in rows) / len(rows), 4),
            "avg_latency_s": round(statistics.mean(r["latency_s"] for r in rows), 2),
            "errors": dict(Counter(r["reason"] for r in rows if not r["correct"]))}


def cmd_run(args):
    from agentforge.llm import make_llm
    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    res_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or args.model
    mcfg = dict(cfg["models"][args.model])
    if args.adapter:
        mcfg["adapter"] = args.adapter
    llm = make_llm(mcfg)
    for bench in args.bench:
        out = res_dir / f"{tag}__{bench}.jsonl"
        print(f"== {tag} on {bench}")
        if bench == "tasks":
            tasks = read_jsonl(Path(cfg["paths"]["tasks_dir"]) / "test.jsonl")[: args.limit or cfg["eval"]["n_test_tasks"]]
            summary = run_agent_bench(cfg, llm, tasks, args, out)
        elif bench == "gsm8k":
            from agentforge.benchmarks import gsm8k_tasks
            world = read_jsonl(Path(cfg["paths"]["tasks_dir"]) / "test.jsonl")[0]["world"]
            summary = run_agent_bench(cfg, llm, gsm8k_tasks(cfg["eval"]["gsm8k_n"], world, cfg["seed"]), args, out)
        elif bench == "bfcl":
            summary = run_bfcl(cfg, llm, out)
        else:
            raise SystemExit(f"unknown bench {bench}")
        summary.update(model=llm.name, tag=tag, bench=bench)
        dump_json(res_dir / f"{tag}__{bench}.summary.json", summary)
        print(json.dumps({k: v for k, v in summary.items() if k != "success_by_template"}, indent=2))


def cmd_compare(args):
    cfg = load_config(args.config)
    res_dir = Path(cfg["paths"]["results_dir"])
    sums = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res_dir.glob("*.summary.json"))]
    lines = []
    for bench in ["tasks", "gsm8k"]:
        rows = [s for s in sums if s["bench"] == bench]
        if not rows:
            continue
        lines += [f"## {bench}", "", "| run | success | tool-call validity | tool-call success | avg steps | "
                  "avg latency (s) |", "|---|---|---|---|---|---|"]
        for s in rows:
            lines.append(f"| {s['tag']} | {s['success_rate']:.1%} | {s['tool_call_validity'] or 0:.1%} | "
                         f"{s['tool_call_success'] or 0:.1%} | {s['avg_steps']} | {s['avg_latency_s']} |")
        lines.append("")
    rows = [s for s in sums if s["bench"] == "bfcl"]
    if rows:
        lines += ["## bfcl (simple)", "", "| run | accuracy | valid call rate |", "|---|---|---|"]
        lines += [f"| {s['tag']} | {s['accuracy']:.1%} | {s['valid_call_rate']:.1%} |" for s in rows]
    out = res_dir / "comparison.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\nwritten to {out}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", default=None)
    r.add_argument("--model", required=True, help="key under models: in the config")
    r.add_argument("--adapter", default=None, help="override the LoRA adapter path")
    r.add_argument("--bench", nargs="+", default=["tasks"], choices=["tasks", "gsm8k", "bfcl"])
    r.add_argument("--tag", default=None)
    r.add_argument("--no-reflection", action="store_true")
    r.add_argument("--no-plan", action="store_true")
    r.add_argument("--ltm", action="store_true", help="enable long-term memory")
    r.add_argument("--limit", type=int, default=None, help="only the first N held-out tasks")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.add_argument("--config", default=None)
    c.set_defaults(fn=cmd_compare)
    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    main()
