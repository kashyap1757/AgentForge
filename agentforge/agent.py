r"""The agent: a LangGraph state machine  plan -> act -> guardrail -> tool -> (reflect) -> act ... -> final.

    START -> plan -> act --final--> END
                     |  \--invalid--> reflect (or act, if reflection is off)
                     \--tool--> tool --error--> reflect --> act
                                  \--ok--> act
"""
from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from agentforge import prompts
from agentforge.guardrails import parse_and_validate
from agentforge.llm import ChatLLM
from agentforge.memory import LongTermMemory, ShortTermMemory
from agentforge.tools import build_tools, run_tool, tool_specs


class AgentState(TypedDict, total=False):
    task: dict
    tools: dict
    stm: ShortTermMemory
    messages: list[dict]
    events: list[dict]
    steps: int
    n_tool_calls: int
    n_tool_errors: int
    n_invalid: int
    n_reflection_invalid: int
    error_kinds: list[str]
    last_error: str | None
    route: str
    pending: dict | None
    final_answer: str | None
    stop_reason: str | None
    latency_s: float
    prompt_tokens: int
    completion_tokens: int


class Agent:
    def __init__(self, llm: ChatLLM, cfg: dict, world_root: str | Path,
                 use_plan: bool | None = None, use_reflection: bool | None = None,
                 use_long_term_memory: bool | None = None, temperature: float | None = None,
                 on_event: Callable[[dict], None] | None = None):
        a = cfg["agent"]
        self.llm, self.world_root = llm, Path(world_root)
        self.max_steps = a["max_steps"]
        self.use_plan = a["use_plan"] if use_plan is None else use_plan
        self.use_reflection = a["use_reflection"] if use_reflection is None else use_reflection
        use_ltm = a["use_long_term_memory"] if use_long_term_memory is None else use_long_term_memory
        self.ltm = LongTermMemory(cfg["paths"]["memory_file"]) if use_ltm else None
        self.obs_chars, self.py_timeout = a["observation_max_chars"], a["python_timeout_s"]
        self.temperature, self.on_event = temperature, on_event
        self.graph = self._build()

    # ------------------------------------------------------------------ helpers
    def _call(self, s: AgentState) -> str:
        g = self.llm.chat(s["messages"], temperature=self.temperature)
        s["latency_s"] += g.latency_s
        s["prompt_tokens"] += g.prompt_tokens
        s["completion_tokens"] += g.completion_tokens
        s["messages"].append({"role": "assistant", "content": g.text})
        return g.text

    def _emit(self, s: AgentState, ev: dict) -> None:
        s["events"].append(ev)
        if self.on_event:
            self.on_event(ev)

    @staticmethod
    def _user(s: AgentState, text: str) -> None:
        if s["messages"] and s["messages"][-1]["role"] == "user":
            s["messages"][-1]["content"] += "\n\n" + text
        else:
            s["messages"].append({"role": "user", "content": text})

    # ------------------------------------------------------------------ nodes
    def plan(self, s: AgentState) -> AgentState:
        text = self._call(s)
        g = parse_and_validate(text, s["tools"], expect="plan")
        self._emit(s, {"type": "plan", "text": text, "ok": g.ok,
                       "plan": g.action.data["plan"] if g.ok else None})
        self._user(s, prompts.AFTER_PLAN)
        return s

    def act(self, s: AgentState) -> AgentState:
        if s["steps"] >= self.max_steps:
            self._user(s, prompts.MAX_STEPS)
            text = self._call(s)
            g = parse_and_validate(text, s["tools"])
            if g.ok and g.action.kind == "final":
                s["final_answer"], s["stop_reason"] = g.action.final_answer, "max_steps_forced_answer"
            else:
                s["stop_reason"] = "max_steps"
            self._emit(s, {"type": "final", "text": text, "answer": s["final_answer"], "forced": True})
            s["route"] = "end"
            return s

        s["steps"] += 1
        text = self._call(s)
        g = parse_and_validate(text, s["tools"])
        if not g.ok:
            s["n_invalid"] += 1
            s["error_kinds"].append(g.error_kind)
            s["last_error"] = f"{g.error_kind}: {g.message}"
            s["stm"].add_error(s["last_error"])
            s["stm"].last_invalid_repeat = s["stm"].add_invalid_reply(text)
            self._emit(s, {"type": "invalid", "text": text, "error": s["last_error"]})
            if not self.use_reflection:
                self._user(s, prompts.INVALID.format(message=g.message)
                           + (prompts.REPEAT if s["stm"].last_invalid_repeat else ""))
            s["route"] = "invalid"
        elif g.action.kind == "final":
            s["final_answer"], s["stop_reason"] = g.action.final_answer, "final_answer"
            self._emit(s, {"type": "final", "text": text, "answer": g.action.final_answer,
                           "thought": g.action.thought})
            s["route"] = "end"
        else:
            s["pending"] = {"tool": g.action.tool, "args": g.action.args}
            self._emit(s, {"type": "action", "text": text, "tool": g.action.tool, "args": g.action.args,
                           "thought": g.action.thought})
            s["route"] = "tool"
        return s

    def tool(self, s: AgentState) -> AgentState:
        p = s["pending"]
        obs, ok = run_tool(s["tools"][p["tool"]], p["args"], self.obs_chars)
        s["n_tool_calls"] += 1
        s["stm"].add_step(p["tool"], p["args"], obs, ok)
        self._emit(s, {"type": "observation", "tool": p["tool"], "observation": obs, "ok": ok})
        self._user(s, prompts.OBSERVATION.format(tool=p["tool"], observation=obs))
        if not ok:
            s["n_tool_errors"] += 1
            s["error_kinds"].append("tool_error")
            s["last_error"] = obs
        s["pending"] = None
        s["route"] = "error" if not ok else "ok"
        return s

    def reflect(self, s: AgentState) -> AgentState:
        stm = s["stm"]
        repeat = prompts.REPEAT if ((s["route"] == "error" and stm.last_failure_is_repeat())
                                    or (s["route"] == "invalid" and stm.last_invalid_repeat)) else ""
        self._user(s, prompts.REFLECT.format(error=s["last_error"], repeat=repeat,
                                             errors=s["stm"].error_summary()))
        text = self._call(s)
        g = parse_and_validate(text, s["tools"], expect="reflection")
        if not g.ok:
            s["n_reflection_invalid"] += 1
        self._emit(s, {"type": "reflection", "text": text,
                       "reflection": g.action.data["reflection"] if g.ok else None})
        self._user(s, prompts.AFTER_REFLECT)
        return s

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(AgentState)
        g.add_node("plan", self.plan)
        g.add_node("act", self.act)
        g.add_node("tool", self.tool)
        g.add_node("reflect", self.reflect)
        g.add_edge(START, "plan" if self.use_plan else "act")
        g.add_edge("plan", "act")
        after_invalid = "reflect" if self.use_reflection else "act"
        g.add_conditional_edges("act", lambda s: s["route"],
                                {"end": END, "tool": "tool", "invalid": after_invalid})
        g.add_conditional_edges("tool", lambda s: s["route"],
                                {"ok": "act", "error": "reflect" if self.use_reflection else "act"})
        g.add_edge("reflect", "act")
        return g.compile()

    # ------------------------------------------------------------------ run
    def run(self, task: dict) -> dict:
        tools = build_tools(self.world_root / task["world"], self.py_timeout)
        lessons = ""
        if self.ltm:
            items = self.ltm.retrieve(task)
            if items:
                lessons = prompts.LESSONS.format(items="\n".join(f"- {x}" for x in items))
        user = (prompts.TASK_WITH_PLAN if self.use_plan else prompts.TASK_NO_PLAN).format(question=task["question"])
        state: AgentState = {
            "task": task, "tools": tools, "stm": ShortTermMemory(),
            "messages": [{"role": "system", "content": prompts.SYSTEM.format(tools=tool_specs(tools),
                                                                              lessons=lessons)},
                         {"role": "user", "content": user}],
            "events": [], "steps": 0, "n_tool_calls": 0, "n_tool_errors": 0, "n_invalid": 0,
            "n_reflection_invalid": 0, "error_kinds": [], "last_error": None, "route": "", "pending": None,
            "final_answer": None, "stop_reason": None, "latency_s": 0.0, "prompt_tokens": 0,
            "completion_tokens": 0,
        }
        t0 = time.perf_counter()
        out = self.graph.invoke(state, {"recursion_limit": self.max_steps * 4 + 10})
        return {
            "task_id": task["id"], "model": self.llm.name, "question": task["question"],
            "use_plan": self.use_plan, "use_reflection": self.use_reflection,
            "messages": out["messages"], "events": out["events"], "final_answer": out["final_answer"],
            "stop_reason": out["stop_reason"], "steps": out["steps"], "n_tool_calls": out["n_tool_calls"],
            "n_tool_errors": out["n_tool_errors"], "n_invalid": out["n_invalid"],
            "n_reflection_invalid": out["n_reflection_invalid"], "error_kinds": out["error_kinds"],
            "llm_latency_s": round(out["latency_s"], 3), "wall_time_s": round(time.perf_counter() - t0, 3),
            "prompt_tokens": out["prompt_tokens"], "completion_tokens": out["completion_tokens"],
        }

    def learn(self, task: dict, traj: dict, correct: bool) -> None:
        """Long-term memory update: store the last reflection of a failed episode as a lesson."""
        if not self.ltm or correct:
            return
        refl = [e["reflection"] for e in traj["events"] if e["type"] == "reflection" and e.get("reflection")]
        if refl:
            self.ltm.add(task, refl[-1])
