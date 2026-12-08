"""Offline tests: worlds, task gold answers, tools, guardrails, agent loop (mock LLM), verifier, data filter."""
import json
import sqlite3

import pytest

from agentforge.agent import Agent
from agentforge.config import load_config
from agentforge.data import select
from agentforge.guardrails import check_python, check_sql, parse_and_validate
from agentforge.llm import MockLLM
from agentforge.tasks.generator import TEMPLATES, generate_tasks
from agentforge.tasks.world import build_worlds
from agentforge.tools import build_tools, run_tool
from agentforge.verify import check_answer, verify


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("worlds")
    worlds = build_worlds(root, 2, base_seed=7)
    cfg = load_config()
    cfg["paths"]["memory_file"] = str(root / "lessons.json")
    return cfg, root, worlds


def test_tasks_cover_all_templates(env):
    _, _, worlds = env
    tasks = generate_tasks(worlds, 40, seed=1)
    assert len(tasks) == 40
    assert {t["template"] for t in tasks} == set(TEMPLATES)
    assert len({(t["world"], t["question"]) for t in tasks}) == len(tasks)


def test_tools(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    out, ok = run_tool(tools["sql_query"], {"query": "SELECT COUNT(*) AS n FROM orders"})
    assert ok and "300" in out
    out, ok = run_tool(tools["calculator"], {"expression": "(2+3)*4^2"})
    assert ok and out == "80"
    out, ok = run_tool(tools["python"], {"code": "rows = read_csv('employees.csv')\nprint(len(rows))"})
    assert ok and out == "30", out
    out, ok = run_tool(tools["search_files"], {"query": "discount"})
    assert ok and "notes/promotion.txt" in out
    out, ok = run_tool(tools["read_file"], {"path": "../shop.db"})
    assert not ok and "outside" in out
    out, ok = run_tool(tools["sql_query"], {"query": "SELECT nope FROM orders"})
    assert not ok and out.startswith("Error")


def test_python_open_is_read_only_and_confined(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    code = "import csv\nrows = list(csv.DictReader(open('employees.csv')))\nprint(len(rows))"
    assert check_python(code) is None
    out, ok = run_tool(tools["python"], {"code": code})
    assert ok and out == "30", out
    out, ok = run_tool(tools["python"], {"code": "open('x.txt', 'w')"})
    assert not ok and "reading" in out
    out, ok = run_tool(tools["python"], {"code": "print(open('../shop.db', 'rb').read(5))"})
    assert not ok and "outside" in out


def test_multiline_code_json_and_truncation(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    g = parse_and_validate('{"tool": "python", "args": {"code": "x = 1\nprint(x)"}}', tools)
    assert g.ok and g.action.args["code"] == "x = 1\nprint(x)"
    g = parse_and_validate('{"tool": "calculator", "args": {"expression": "1 + 2 + 3 +', tools)
    assert g.error_kind == "truncated"


def test_python_syntax_error_is_tool_error_not_invalid_call(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    g = parse_and_validate('{"tool": "python", "args": {"code": "def f(n):    return n    print(f(1))"}}', tools)
    assert g.ok
    out, ok = run_tool(tools["python"], g.action.args)
    assert not ok and "SyntaxError" in out


def test_repeat_failure_is_flagged(env):
    cfg, root, worlds = env
    task = {"id": "t3", "world": worlds[0].name, "template": "x", "question": "q", "answer": 300,
            "answer_type": "number"}
    bad = '{"tool": "sql_query", "args": {"query": "SELECT nope FROM orders"}}'
    refl = '{"reflection": "r"}'
    replies = ['{"plan": ["a"]}', bad, refl, bad, refl, '{"final_answer": "300"}']
    agent = Agent(MockLLM(replies), cfg, root)
    traj = agent.run(task)
    user_msgs = [m["content"] for m in traj["messages"] if m["role"] == "user"]
    assert sum("exact failing reply" in m for m in user_msgs) == 1

    broken = '{"tool": "sql_query", "args": {"query": "SELECT 1";}}'
    agent = Agent(MockLLM(['{"plan": ["a"]}', broken, refl, broken, refl, '{"final_answer": "300"}']), cfg, root)
    traj = agent.run(task)
    user_msgs = [m["content"] for m in traj["messages"] if m["role"] == "user"]
    assert sum("exact failing reply" in m for m in user_msgs) == 1
    assert "remove the ';'" in traj["events"][1]["error"]


def test_sql_tool_is_read_only(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    out, ok = run_tool(tools["sql_query"], {"query": "INSERT INTO customers VALUES (999,'x','y')"})
    assert not ok
    (n,), = sqlite3.connect(worlds[0] / "shop.db").execute("SELECT COUNT(*) FROM customers").fetchall()
    assert n == 40


def test_guardrails(env):
    _, _, worlds = env
    tools = build_tools(worlds[0])
    assert check_python("import os\nos.system('dir')")
    assert check_python("__import__('os')")
    assert check_python("print(_os.listdir('.'))")
    assert check_python("import builtins")
    assert check_python("print(_builtin_open('x'))")
    assert check_python("import math\nprint(math.sqrt(2))") is None
    assert check_sql("DROP TABLE orders")
    assert check_sql("SELECT 1; DELETE FROM orders")
    assert check_sql("WITH x AS (SELECT 1) SELECT * FROM x") is None
    g = parse_and_validate('Sure! ```json\n{"thought": "t", "tool": "calculator", "args": {"expression": "1+1"}}\n```', tools)
    assert g.ok and g.action.tool == "calculator"
    assert parse_and_validate('{"tool": "web_search", "args": {}}', tools).error_kind == "unknown_tool"
    assert parse_and_validate('{"tool": "calculator", "args": {"expr": "1"}}', tools).error_kind == "bad_args"
    assert parse_and_validate("I think the answer is 4", tools).error_kind == "parse_error"
    assert parse_and_validate('{"final_answer": "4"}', tools).action.kind == "final"


def test_check_answer():
    assert check_answer("1234.50", 1234.5, "number")
    assert check_answer("The total is 1,234.50 INR", 1234.5, "number")
    assert not check_answer("1 2 3 4 1234.5", 1234.5, "number")
    assert not check_answer("1200", 1234.5, "number")
    assert check_answer("Diya Sharma", "Diya Sharma", "string")
    assert not check_answer(None, 3, "number")


def _solve_with_mock(cfg, root, task, use_reflection=True, bad_first=False):
    tools = build_tools(root / task["world"])
    replies = ['{"plan": ["query the database", "answer"]}']
    if bad_first:
        replies += ['{"tool": "sql_query", "args": {"query": "SELECT nope FROM orders"}}',
                    '{"reflection": "column does not exist; use the schema"}']
    replies += [json.dumps({"thought": "count", "tool": "sql_query",
                            "args": {"query": "SELECT COUNT(*) FROM orders"}}),
                json.dumps({"thought": "done", "final_answer": str(task["answer"])})]
    agent = Agent(MockLLM(replies), cfg, root, use_reflection=use_reflection)
    return agent.run(task)


def test_agent_loop_and_verify(env):
    cfg, root, worlds = env
    task = {"id": "t1", "world": worlds[0].name, "template": "x", "question": "How many orders are there?",
            "answer": 300, "answer_type": "number"}
    traj = _solve_with_mock(cfg, root, task)
    v = verify(traj, task, cfg["agent"]["max_steps"])
    assert v["correct"] and v["clean"]
    roles = [m["role"] for m in traj["messages"]]
    assert roles[:3] == ["system", "user", "assistant"] and roles[-1] == "assistant"
    assert traj["n_tool_calls"] == 1

    traj2 = _solve_with_mock(cfg, root, task, bad_first=True)
    assert [e["type"] for e in traj2["events"]] == ["plan", "action", "observation", "reflection",
                                                    "action", "observation", "final"]
    assert traj2["n_tool_errors"] == 1 and verify(traj2, task, 10)["correct"]


def test_max_steps(env):
    cfg, root, worlds = env
    task = {"id": "t2", "world": worlds[0].name, "template": "x", "question": "loop", "answer": 1,
            "answer_type": "number"}
    loop = json.dumps({"tool": "calculator", "args": {"expression": "1+1"}})
    agent = Agent(MockLLM(['{"plan": ["a"]}'] + [loop] * 30), cfg, root)
    traj = agent.run(task)
    assert traj["stop_reason"] == "max_steps" and traj["steps"] == cfg["agent"]["max_steps"]


def test_data_filter():
    base = dict(steps=3, n_tool_errors=0, completion_tokens=10, final_answer="1")
    trajs = [dict(base, task_id="a", clean=True, correct=True),
             dict(base, task_id="a", clean=True, correct=True, steps=2),
             dict(base, task_id="b", clean=False, correct=True),
             dict(base, task_id="c", clean=False, correct=False)]
    s = select(trajs, "strict", 1)
    assert len(s) == 1 and s[0]["steps"] == 2
    assert len(select(trajs, "correct_only", 1)) == 2
    assert len(select(trajs, "unfiltered", 5)) == 4
