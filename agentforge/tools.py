"""The agent's tools. Each tool is bound to one world directory.

Tools: python (restricted sandbox), calculator, sql_query (read-only SQLite),
search_files and read_file (local files of the world).
"""
from __future__ import annotations

import ast
import json
import math
import operator
import os
import sqlite3
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


class ToolError(Exception):
    """Raised by a tool when the call ran but failed (bad SQL, exception in code, missing file...)."""


@dataclass
class Tool:
    name: str
    description: str
    args: dict[str, str]                # arg name -> JSON type ("string")
    fn: Callable[[dict], str]
    required: list[str] = field(default_factory=list)

    def spec(self) -> str:
        a = ", ".join(f'"{k}": <{v}>' for k, v in self.args.items())
        return f"- {self.name}: {self.description}\n  args: {{{a}}}"


# ---------------------------------------------------------------- calculator
_BIN = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow}
_UN = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {"sqrt": math.sqrt, "log": math.log, "exp": math.exp, "abs": abs, "round": round, "min": min,
          "max": max, "floor": math.floor, "ceil": math.ceil, "sum": sum}


def safe_eval(expr: str) -> float:
    def ev(n):
        if isinstance(n, ast.Expression):
            return ev(n.body)
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return n.value
        if isinstance(n, ast.BinOp) and type(n.op) in _BIN:
            l, r = ev(n.left), ev(n.right)
            if isinstance(n.op, ast.Pow) and abs(r) > 100:
                raise ToolError("exponent too large")
            return _BIN[type(n.op)](l, r)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _UN:
            return _UN[type(n.op)](ev(n.operand))
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in _FUNCS and not n.keywords:
            return _FUNCS[n.func.id](*[ev(a) for a in n.args])
        if isinstance(n, (ast.List, ast.Tuple)):
            return [ev(e) for e in n.elts]
        if isinstance(n, ast.Name) and n.id in ("pi", "e"):
            return getattr(math, n.id)
        raise ToolError(f"unsupported expression element: {ast.dump(n)[:60]}")

    try:
        tree = ast.parse(expr.replace("^", "**"), mode="eval")
    except SyntaxError as e:
        raise ToolError(f"invalid expression: {e.msg}")
    try:
        return ev(tree)
    except ZeroDivisionError:
        raise ToolError("division by zero")


def calculator(args: dict) -> str:
    v = safe_eval(str(args["expression"]))
    if isinstance(v, float) and v.is_integer() and abs(v) < 1e15:
        v = int(v)
    return str(v)


# ---------------------------------------------------------------- python sandbox
_PRELUDE = r'''
import csv as _csv, io as _io, json as _json, os as _os
_ROOT = _os.path.realpath({root!r})
def _resolve(name):
    p = _os.path.realpath(_os.path.join(_ROOT, name))
    if not (p == _ROOT or p.startswith(_ROOT + _os.sep)):
        raise PermissionError("access outside the world files is not allowed")
    return p
_builtin_open = open
def open(name, mode="r", *args, **kwargs):
    # Read-only open() restricted to the world's files; paths are relative to that folder.
    if any(c in str(mode) for c in "wax+"):
        raise PermissionError("files can only be opened for reading")
    if "b" not in str(mode):
        kwargs.setdefault("encoding", "utf-8")
    return _builtin_open(_resolve(name), mode, *args, **kwargs)
def read_file(name):
    with open(name) as f:
        return f.read()
def read_csv(name):
    return list(_csv.DictReader(_io.StringIO(read_file(name))))
def read_json(name):
    return _json.loads(read_file(name))
'''


def make_python(files_dir: Path, timeout_s: int) -> Callable[[dict], str]:
    def python(args: dict) -> str:
        code = str(args["code"])
        prelude = _PRELUDE.format(root=str(files_dir))
        with tempfile.TemporaryDirectory() as td:
            script = Path(td) / "snippet.py"
            script.write_text(prelude + "\n" + code, encoding="utf-8")
            env = {"PATH": os.environ.get("PATH", ""), "SYSTEMROOT": os.environ.get("SYSTEMROOT", ""),
                   "PYTHONIOENCODING": "utf-8"}
            try:
                proc = subprocess.run([sys.executable, "-I", str(script)], cwd=td, env=env,
                                      capture_output=True, text=True, timeout=timeout_s, encoding="utf-8")
            except subprocess.TimeoutExpired:
                raise ToolError(f"code timed out after {timeout_s}s")
        if proc.returncode != 0:
            err = proc.stderr.strip().splitlines()
            raise ToolError("\n".join(err[-4:]) or "code failed")
        out = proc.stdout.strip()
        return out if out else "(no output; use print() to show results)"
    return python


# ---------------------------------------------------------------- sqlite
def make_sql(db_path: Path) -> Callable[[dict], str]:
    def sql_query(args: dict) -> str:
        q = str(args["query"]).strip().rstrip(";")
        con = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            cur = con.execute(q)
            rows = cur.fetchmany(51)
            cols = [d[0] for d in cur.description] if cur.description else []
        except sqlite3.Error as e:
            raise ToolError(f"SQL error: {e}")
        finally:
            con.close()
        lines = [" | ".join(cols)] + [" | ".join("NULL" if v is None else str(v) for v in r) for r in rows[:50]]
        if len(rows) > 50:
            lines.append("... (truncated to 50 rows)")
        if not rows:
            lines.append("(no rows)")
        return "\n".join(lines)
    return sql_query


SCHEMA = ("customers(id, name, city); products(id, name, category, price); "
          "orders(id, customer_id, product_id, quantity, order_date 'YYYY-MM-DD')")


# ---------------------------------------------------------------- files
def make_files(files_dir: Path):
    root = files_dir.resolve()

    def _safe(path: str) -> Path:
        p = (root / path).resolve()
        if p != root and root not in p.parents:
            raise ToolError("path is outside the allowed folder")
        return p

    def search_files(args: dict) -> str:
        query = str(args.get("query", "")).lower().strip()
        hits = []
        for p in sorted(root.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(root).as_posix()
            if not query:
                hits.append(rel)
                continue
            text = p.read_text(encoding="utf-8", errors="ignore")
            lines = [l.strip() for l in text.splitlines() if query in l.lower()]
            if query in rel.lower() or lines:
                hits.append(rel + ("".join(f"\n    > {l[:160]}" for l in lines[:3])))
        if not hits:
            return f"no files match '{query}'. Call search_files with an empty query to list all files."
        return "\n".join(hits)

    def read_file(args: dict) -> str:
        p = _safe(str(args["path"]))
        if not p.is_file():
            raise ToolError(f"file not found: {args['path']}. Use search_files to list files.")
        return p.read_text(encoding="utf-8", errors="ignore")

    return search_files, read_file


def build_tools(world_dir: str | Path, python_timeout_s: int = 10) -> dict[str, Tool]:
    world_dir = Path(world_dir)
    files_dir = world_dir / "files"
    search_files, read_file = make_files(files_dir)
    tools = [
        Tool("sql_query", f"Run one read-only SQL SELECT on the shop database. Schema: {SCHEMA}",
             {"query": "string"}, make_sql(world_dir / "shop.db"), ["query"]),
        Tool("python", "Run Python 3 code and return what it prints. The local files can be opened read-only "
                       "inside the code, e.g. csv.DictReader(open('employees.csv')) or json.load(open("
                       "'inventory.json')). Write real multi-line code: put each statement on its own line "
                       "using \\n in the JSON string; never put def/for/with blocks on one line. "
                       "Allowed imports: math, statistics, json, csv, re, itertools, "
                       "collections, datetime, fractions, decimal, functools.",
             {"code": "string"}, make_python(files_dir, python_timeout_s), ["code"]),
        Tool("calculator", "Evaluate ONE short arithmetic expression, e.g. '(120.5*3)*(1-0.15)'. No variables, "
                           "loops or data lists (use python for those). "
                           "Supports + - * / ** % sqrt log exp round abs min max floor ceil.",
             {"expression": "string"}, calculator, ["expression"]),
        Tool("search_files", "Search the local files (notes/*.txt, employees.csv, inventory.json) for a keyword. "
                             "Empty query lists all files.", {"query": "string"}, search_files, []),
        Tool("read_file", "Read a local file by its relative path, e.g. 'notes/promotion.txt'.",
             {"path": "string"}, read_file, ["path"]),
    ]
    return {t.name: t for t in tools}


def tool_specs(tools: dict[str, Tool]) -> str:
    return "\n".join(t.spec() for t in tools.values())


def run_tool(tool: Tool, args: dict, max_chars: int = 1200) -> tuple[str, bool]:
    """Execute a validated tool call. Returns (observation, ok)."""
    try:
        out = tool.fn(args)
        ok = True
    except ToolError as e:
        out, ok = f"Error: {e}", False
    except Exception as e:  # unexpected tool crash: report, don't kill the episode
        out, ok = f"Error: {type(e).__name__}: {e}", False
    if len(out) > max_chars:
        out = out[:max_chars] + f"\n... (truncated, {len(out)} chars total)"
    return out, ok


__all__ = ["Tool", "ToolError", "build_tools", "tool_specs", "run_tool", "safe_eval", "json"]
