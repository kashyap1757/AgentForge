"""AgentForge demo:  streamlit run app/streamlit_app.py"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentforge.agent import Agent  # noqa: E402
from agentforge.config import load_config, read_jsonl  # noqa: E402
from agentforge.llm import make_llm  # noqa: E402
from agentforge.verify import verify  # noqa: E402

st.set_page_config(page_title="AgentForge", layout="wide")
cfg = load_config()


@st.cache_resource(show_spinner="Loading model...")
def get_llm(key: str):
    return make_llm(cfg["models"][key])


tab_run, tab_results = st.tabs(["Run the agent", "Results"])

with tab_run:
    c1, c2 = st.columns([1, 2])
    with c1:
        model_key = st.selectbox("Model", list(cfg["models"]), index=0)
        use_plan = st.checkbox("Plan step", value=cfg["agent"]["use_plan"])
        use_refl = st.checkbox("Reflection step", value=cfg["agent"]["use_reflection"])
        use_ltm = st.checkbox("Long-term memory", value=False)
        tasks = read_jsonl(Path(cfg["paths"]["tasks_dir"]) / "test.jsonl")
        if not tasks:
            st.error("No tasks yet. Run `python -m agentforge.tasks.generator` first.")
            st.stop()
        labels = [f"{t['id']} · {t['template']}" for t in tasks]
        idx = st.selectbox("Held-out task", range(len(tasks)), format_func=lambda i: labels[i])
        task = dict(tasks[idx])
        custom = st.text_area("...or ask your own question about this task's world", "")
        go = st.button("Run", type="primary")
    with c2:
        st.markdown(f"**Task:** {custom or task['question']}")
        if not custom:
            st.caption(f"Gold answer (hidden from the agent): {task['answer']}")
        if go:
            if custom:
                task = {**task, "id": "custom", "question": custom, "answer": "", "answer_type": "string"}
            box = st.container()
            icons = {"plan": "🗺️", "action": "🛠️", "observation": "👀", "reflection": "🔁",
                     "invalid": "⛔", "final": "✅"}

            def show(ev):
                with box:
                    t = ev["type"]
                    with st.expander(f"{icons.get(t, '')} {t}" + (f" · {ev.get('tool')}" if ev.get("tool") else ""),
                                     expanded=t in ("final", "invalid", "reflection")):
                        if t == "plan" and ev.get("plan"):
                            st.write(ev["plan"])
                        elif t == "action":
                            st.caption(ev.get("thought") or "")
                            st.code(json.dumps(ev["args"], indent=2), language="json")
                        elif t == "observation":
                            st.code(ev["observation"])
                        elif t == "final":
                            st.success(f"Answer: {ev.get('answer')}")
                        else:
                            st.write(ev.get("reflection") or ev.get("error") or ev.get("text"))

            agent = Agent(get_llm(model_key), cfg, cfg["paths"]["world_dir"], use_plan=use_plan,
                          use_reflection=use_refl, use_long_term_memory=use_ltm, on_event=show)
            with st.spinner("Agent working..."):
                traj = agent.run(task)
            m = st.columns(4)
            m[0].metric("Steps", traj["steps"])
            m[1].metric("Tool calls", traj["n_tool_calls"])
            m[2].metric("Invalid calls", traj["n_invalid"])
            m[3].metric("LLM time (s)", f"{traj['llm_latency_s']:.1f}")
            if not custom:
                v = verify(traj, task, cfg["agent"]["max_steps"])
                (st.success if v["correct"] else st.error)(f"Verifier: {v['failure_mode']}")

with tab_results:
    res = Path(cfg["paths"]["results_dir"])
    sums = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res.glob("*.summary.json"))]
    if not sums:
        st.info("No evaluation results yet. Run `python -m agentforge.evaluate run ...`.")
    else:
        import pandas as pd
        df = pd.DataFrame([{k: v for k, v in s.items() if not isinstance(v, dict)} for s in sums])
        st.dataframe(df, use_container_width=True)
        tasks_df = df[df["bench"] == "tasks"]
        if not tasks_df.empty:
            st.bar_chart(tasks_df.set_index("tag")[["success_rate", "tool_call_validity"]])
        comp = res / "comparison.md"
        if comp.exists():
            st.markdown(comp.read_text(encoding="utf-8"))
