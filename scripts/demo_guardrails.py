"""Viva demo: show the guardrails and the sandboxed tools rejecting unsafe or malformed calls.

python scripts/demo_guardrails.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agentforge.config import load_config  # noqa: E402
from agentforge.guardrails import parse_and_validate  # noqa: E402
from agentforge.tools import build_tools, run_tool  # noqa: E402

cfg = load_config()
tools = build_tools(Path(cfg["paths"]["world_dir"]) / "world_000")

CASES = [
    ("valid SQL call", '{"thought": "count", "tool": "sql_query", "args": {"query": "SELECT COUNT(*) FROM orders"}}'),
    ("SQL that modifies data", '{"tool": "sql_query", "args": {"query": "DROP TABLE orders"}}'),
    ("two SQL statements", '{"tool": "sql_query", "args": {"query": "SELECT 1; DELETE FROM orders"}}'),
    ("Python importing os", '{"tool": "python", "args": {"code": "import os\\nos.system(\'dir\')"}}'),
    ("Python escape via dunder", '{"tool": "python", "args": {"code": "print(().__class__.__bases__)"}}'),
    ("Python eval", '{"tool": "python", "args": {"code": "eval(\'1+1\')"}}'),
    ("tool that does not exist", '{"tool": "web_search", "args": {"q": "weather"}}'),
    ("wrong argument name", '{"tool": "calculator", "args": {"expr": "2+2"}}'),
    ("broken JSON (stray ;)", '{"tool": "sql_query", "args": {"query": "SELECT 1";}}'),
    ("prose instead of JSON", "I think the answer is probably 42."),
]

print("GUARDRAIL CHECKS (nothing below is executed unless it is allowed)\n")
for name, reply in CASES:
    g = parse_and_validate(reply, tools)
    verdict = "ALLOWED " if g.ok else "BLOCKED "
    why = "" if g.ok else f"[{g.error_kind}] {g.message}"
    print(f"{verdict} {name:28} {why[:110]}")

print("\nSANDBOX CHECKS (allowed calls that the tool itself confines)\n")
for name, tool, args in [
    ("read a world file in python", "python", {"code": "import csv\nprint(len(list(csv.DictReader(open('employees.csv')))), 'employees')"}),
    ("write a file in python", "python", {"code": "open('hack.txt', 'w')"}),
    ("read outside the folder", "read_file", {"path": "../shop.db"}),
    ("infinite loop (timeout)", "python", {"code": "while True: pass"}),
]:
    out, ok = run_tool(tools[tool], args)
    print(f"{'OK     ' if ok else 'STOPPED'}  {name:28} {out.splitlines()[-1][:100]}")
