"""Guardrail node logic: parse the model's JSON action, validate it, and block unsafe calls.

The Python tool runs in a separate process with a timeout, but it is a *restricted*
sandbox, not a security boundary. The static checks below block the obvious escapes
(imports outside an allowlist, dunder access, exec/eval/open, file writes).
For a stronger boundary run the python tool inside Docker.
"""
from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass

ALLOWED_IMPORTS = {"math", "statistics", "json", "csv", "re", "itertools", "collections", "datetime",
                   "fractions", "decimal", "functools", "string", "heapq", "bisect", "random", "operator"}
BLOCKED_CALLS = {"exec", "eval", "compile", "__import__", "globals", "locals", "vars", "getattr",
                 "setattr", "delattr", "input", "breakpoint", "exit", "quit", "memoryview"}
SQL_BLOCKED = re.compile(r"\b(insert|update|delete|drop|alter|create|attach|detach|pragma|replace|vacuum)\b", re.I)


@dataclass
class Action:
    kind: str                    # "tool" | "final" | "plan" | "reflection"
    tool: str | None = None
    args: dict | None = None
    final_answer: str | None = None
    thought: str | None = None
    data: dict | None = None


@dataclass
class GuardResult:
    ok: bool
    action: Action | None = None
    error_kind: str | None = None     # parse_error | unknown_tool | bad_args | unsafe_code | unsafe_sql
    message: str = ""


def extract_json(text: str) -> dict | None:
    """Find the first JSON object in the text (handles ```json fences and leading prose)."""
    text = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    candidates = [fence.group(1)] if fence else []
    start = text.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(text)):
            c = text[i]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start:i + 1])
                    break
        start = text.find("{", start + 1) if not candidates else -1
    for c in candidates:
        try:
            obj = json.loads(c, strict=False)   # allow raw newlines inside strings (multi-line code)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    return None


def json_error_hint(text: str) -> str:
    """Explain exactly where the reply stops being valid JSON, so the model can fix that spot."""
    a, b = text.find("{"), text.rfind("}")
    if a == -1 or b <= a:
        return "response is not a JSON object; reply with one JSON object only"
    frag = text[a:b + 1]
    try:
        json.loads(frag, strict=False)
        return "response is not a valid JSON object"
    except json.JSONDecodeError as e:
        near = frag[max(0, e.pos - 40): e.pos + 20].replace("\n", " ")
        tips = []
        if re.search(r":\s*'", frag):
            tips.append("JSON strings must use double quotes, not single quotes")
        if re.search(r";\s*\}", frag):
            tips.append("remove the ';' before the closing brace")
        tip = (" Hint: " + "; ".join(tips) + ".") if tips else ""
        return f"invalid JSON ({e.msg}) near: ...{near}...{tip}"


def check_python(code: str) -> str | None:
    """Return an error message if the code is unsafe, else None."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        # Code that does not parse cannot execute anything, so it is not a safety issue: let the tool
        # run it and report the SyntaxError as a normal tool error (the JSON call itself was valid).
        return None
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"import of '{a.name}' is not allowed"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"import from '{node.module}' is not allowed"
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            return f"call to '{node.func.id}' is not allowed"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("_"):
            return f"access to private attribute '{node.attr}' is not allowed"
        elif isinstance(node, ast.Name) and node.id.startswith("_"):
            return f"use of private name '{node.id}' is not allowed"
    return None


def check_sql(query: str) -> str | None:
    q = query.strip().rstrip(";").strip()
    if ";" in q:
        return "only one SQL statement is allowed"
    if not re.match(r"^(select|with)\b", q, re.I):
        return "only SELECT queries are allowed"
    if SQL_BLOCKED.search(q):
        return "the query contains a forbidden keyword"
    return None


def parse_and_validate(text: str, tools: dict, expect: str = "action") -> GuardResult:
    """Validate one assistant message.

    expect="action": {"thought", "tool", "args"} or {"thought", "final_answer"}
    expect="plan":   {"plan": [...]}
    expect="reflection": {"reflection": "..."}
    """
    obj = extract_json(text)
    if obj is None:
        s = text.strip()
        if s.count("{") > s.count("}"):
            return GuardResult(False, error_kind="truncated",
                               message="your reply was cut off because it was too long. Do not paste data into "
                                       "tool calls; aggregate in SQL or open the file in python.")
        return GuardResult(False, error_kind="parse_error", message=json_error_hint(s))

    if expect == "plan":
        plan = obj.get("plan")
        if not isinstance(plan, list) or not plan:
            return GuardResult(False, error_kind="parse_error", message='expected {"plan": [list of steps]}')
        return GuardResult(True, Action("plan", data=obj))
    if expect == "reflection":
        if not isinstance(obj.get("reflection"), str):
            return GuardResult(False, error_kind="parse_error", message='expected {"reflection": "..."}')
        return GuardResult(True, Action("reflection", data=obj))

    thought = obj.get("thought")
    if "final_answer" in obj:
        return GuardResult(True, Action("final", final_answer=str(obj["final_answer"]), thought=thought, data=obj))

    name = obj.get("tool")
    if not isinstance(name, str):
        return GuardResult(False, error_kind="parse_error", message='missing "tool" (or "final_answer") key')
    if name not in tools:
        return GuardResult(False, error_kind="unknown_tool",
                           message=f"unknown tool '{name}'. Available: {', '.join(tools)}")
    args = obj.get("args", {})
    if not isinstance(args, dict):
        return GuardResult(False, error_kind="bad_args", message='"args" must be a JSON object')
    tool = tools[name]
    missing = [k for k in tool.required if k not in args]
    extra = [k for k in args if k not in tool.args]
    if missing or extra:
        return GuardResult(False, error_kind="bad_args",
                           message=f"bad args for {name}: missing={missing} unexpected={extra}; "
                                   f"expected keys {list(tool.args)}")
    for k, v in args.items():
        if tool.args[k] == "string" and not isinstance(v, str):
            args[k] = json.dumps(v) if isinstance(v, (dict, list)) else str(v)

    if name == "python":
        err = check_python(args["code"])
        if err:
            return GuardResult(False, error_kind="unsafe_code", message=err)
    if name == "sql_query":
        err = check_sql(args["query"])
        if err:
            return GuardResult(False, error_kind="unsafe_sql", message=err)

    return GuardResult(True, Action("tool", tool=name, args=args, thought=thought, data=obj))
