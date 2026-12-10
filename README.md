# 🛠️ AgentForge

**Teaching a small open model to use tools by learning from a bigger one.**

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![LangGraph](https://img.shields.io/badge/Agent-LangGraph-1C3C3C)
![QLoRA](https://img.shields.io/badge/Fine--tuning-QLoRA%20(PEFT%2C%204--bit)-FF6F00)
![Ollama](https://img.shields.io/badge/Teacher-Qwen2.5--7B%20via%20Ollama-000000)
![Streamlit](https://img.shields.io/badge/Demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/tests-12%20passing-brightgreen)

### ▶ [Try the live demo](https://kashyap1757.github.io/AgentForge/): replay real agent runs step by step and compare the teacher with the student before and after fine-tuning

> **Academic project**, 3rd semester, Advanced GenAI, MIT-ADT University
> **Author:** Kashyap Barad · also see [HalluciGuard](https://github.com/kashyap1757/Hallucination-Mitigation), my LLM hallucination-mitigation pipeline

![AgentForge demo: the agent plans, runs three SQL queries, answers 8, and the verifier confirms success](docs/assets/demo.gif)

*Live run of the Streamlit demo on a held-out task: the teacher agent plans, calls `sql_query` three times, answers **8** (gold answer: 8), and the automatic verifier marks it a success. The 165 s run is sped up.*

---

## 💡 The idea in 30 seconds

Good tool-using agents usually need large models or paid APIs. AgentForge asks whether a **1.5B-parameter model that runs on an 8 GB laptop GPU** can learn agent behaviour from a **7B teacher**:

1. A teacher agent (Qwen2.5-7B) solves auto-generated, multi-step data tasks using real tools (SQL, Python, file search).
2. Every run is **checked automatically** against a gold answer computed in code.
3. Only the clean, correct runs are kept (**rejection sampling**).
4. A small student (Qwen2.5-1.5B) is **QLoRA fine-tuned** on them, then benchmarked against its base version and the teacher on **held-out worlds** it never saw.

```mermaid
flowchart LR
    A[Task generator<br/>25 worlds, 800 train / 200 test] --> B[Teacher agent<br/>Qwen2.5-7B + LangGraph]
    B --> C{Auto-verify<br/>gold answer + clean trace}
    C -- correct --> D[SFT dataset]
    C -- wrong --> X[discarded]
    D --> E[QLoRA fine-tune<br/>Qwen2.5-1.5B, 4-bit]
    E --> F[Evaluate on unseen worlds<br/>+ GSM8K / BFCL]
    F --> G[Streamlit demo]
```

## 🧰 What I built

- **A LangGraph agent loop** (plan → act → guardrail → tool → reflect → answer), with short-term memory for errors in a run and a long-term store of lessons across runs.
- **Five sandboxed tools:** read-only SQL, Python in a subprocess with a timeout, a safe AST calculator, file search and file read.
- **Guardrails:** JSON action parsing, schema validation, and static safety checks on generated Python and SQL.
- **A procedural task generator:** 11 multi-step task templates over synthetic "worlds" (a shop database, CSV, JSON and text notes). Train and test use **different worlds**, so the student can't memorise answers.
- **Automatic verification and failure labelling:** every trajectory is tagged `success`, `wrong_answer`, `tool_error_loop`, `no_final_answer` or `answered_without_tools`.
- **A QLoRA training pipeline** (r = 16, α = 32, all attention and MLP projections) with the loss on assistant turns only, plus data-size, filtering and reflection ablations.
- **An evaluation harness** measuring task success, tool-call validity, tool-call success, steps, latency and tokens, plus GSM8K and BFCL subsets.

## 📊 First results (pilot run)

A small pilot run checked the whole pipeline end to end: the student was fine-tuned on **20 verified teacher trajectories** and tested on held-out tasks.

| Model | Task success | Tool-call validity | Tool-call success | Avg steps | Avg latency | Avg output tokens |
|---|---|---|---|---|---|---|
| Teacher (Qwen2.5-7B) | **60.0%** | 92.1% | 74.6% | 5.07 | 34 s | 677 |
| Student, base (1.5B) | 16.7% | 90.0% | 36.0% | 8.50 | 309 s | 1391 |
| Student, fine-tuned (1.5B) | 16.7% | 79.5% | 13.6% | 7.83 | **96 s** | **920** |

**What the pilot shows**

- ⚡ **3.2× faster and 34% fewer tokens.** After fine-tuning, the student stops rambling: average latency fell from 309 s to 96 s, and output length from 1391 to 920 tokens.
- 🎯 **It learned the shape of a good run.** In 3 of 6 runs the base student either never gave a final answer or skipped the tools entirely. After fine-tuning, neither failure appeared; its misses became wrong answers and tool-error loops instead.
- ⚠️ **Accuracy did not move yet.** Task success stayed at 16.7%, and tool-call success dropped. With only 20 training examples and 6 test tasks this is expected: the model picked up the *format* of good runs before the *skill*. The full run (hundreds of trajectories) and the 100 / 300 / 600 data-size ablation test exactly this.

> Honest numbers from `results/`, regenerated with `python -m agentforge.evaluate compare`. Sample sizes are small (6 student tasks, 15 teacher tasks), so treat them as a pipeline check, not a final benchmark.

## 🚀 Quick start

```powershell
pip install -r requirements.txt
python -m pytest -q                     # 12 offline tests, no GPU or model needed
ollama pull qwen2.5:7b-instruct         # teacher model (https://ollama.com)
streamlit run app/streamlit_app.py      # interactive demo + results tab
```

## 🔁 Run the full pipeline

```powershell
python -m agentforge.tasks.generator                        # 25 worlds, 800 train / 200 test tasks
python -m agentforge.rollout --model teacher --limit 20     # dry run first, check the success rate
python -m agentforge.rollout --model teacher                # full run (hours; resumable)
python -m agentforge.data --traj data/trajectories/teacher_train.jsonl --filter strict
python -m agentforge.train --data data/sft/teacher_train-strict-all.jsonl --out runs/qwen2.5-1.5b-strict-all
python -m agentforge.evaluate run --model student_base --bench tasks gsm8k bfcl
python -m agentforge.evaluate run --model student_ft   --bench tasks gsm8k bfcl
python -m agentforge.evaluate run --model teacher      --bench tasks gsm8k
python -m agentforge.evaluate compare
```

Llama-3.2-3B-Instruct (the optional second student) is gated on Hugging Face: accept the licence there, then run `huggingface-cli login`.

## 🧪 Ablations

| Ablation | How |
|---|---|
| Data size 100/300/600 | `train --data data/sft/teacher_train-strict-{100,300,600}.jsonl` (a size is only written if enough trajectories exist) |
| Filtered vs unfiltered | `data --filter unfiltered`, then train on that file |
| With vs without reflection | `rollout --no-reflection` → data → train; evaluate with `--no-reflection` |
| Second student | set `train.base_model` / `--base-model meta-llama/Llama-3.2-3B-Instruct` |
| Fair latency | evaluate `teacher_hf` (same HF backend as the students) instead of the Ollama teacher |

## 🗂️ Code map

| Path | What it does |
|---|---|
| `agentforge/tasks/world.py` | Builds "worlds": a shop SQLite DB, `employees.csv`, `inventory.json` and `notes/*.txt`. Each world has different data. |
| `agentforge/tasks/generator.py` | 11 multi-step task templates. Gold answers are computed in code. Train and test tasks use **different worlds**. |
| `agentforge/tools.py` | `sql_query` (read-only), `python` (subprocess with timeout), `calculator` (safe AST), `search_files`, `read_file` |
| `agentforge/guardrails.py` | JSON action parsing, schema checks, Python/SQL safety checks |
| `agentforge/agent.py` | LangGraph state machine: plan → act → guardrail → tool → reflect → … → final answer |
| `agentforge/memory.py` | Short-term memory (errors within an episode) and long-term lesson store (across episodes) |
| `agentforge/llm.py` | Backends: Ollama, Hugging Face (4-bit, plus an optional LoRA adapter), and a Mock |
| `agentforge/verify.py` | Final-answer check, clean-trajectory check, failure-mode labels |
| `agentforge/rollout.py` | Teacher rollouts to `data/trajectories/*.jsonl` (resumable) |
| `agentforge/data.py` | Filters (strict / correct_only / unfiltered) and nested 100/300/600 subsets |
| `agentforge/train.py` | QLoRA SFT with the loss on assistant turns only |
| `agentforge/evaluate.py`, `benchmarks.py` | Metrics, GSM8K and BFCL-simple subsets, comparison table |
| `app/streamlit_app.py` | Interactive demo plus a results tab |

Model checkpoints (`runs/`) are not in the repo because of their size; `agentforge.train` recreates them.

## 📝 Notes

- **8 GB GPU:** Ollama and training cannot run at the same time. Stop Ollama (`ollama stop qwen2.5:7b-instruct`) before training. For the 3B student, keep `max_seq_len: 2048` and batch size 1. Trajectories longer than that are dropped, not truncated.
- **Sandbox:** the Python tool runs in a separate process with a timeout and static checks. It is a restricted sandbox, not a security boundary. Use Docker if you need real isolation.
- **Colab/Kaggle:** copy the repo, `pip install -r requirements.txt`, and run `train` / `evaluate` with the `hf` backends. For teacher rollouts there, use `teacher_hf` instead of Ollama.

## 🛣️ Roadmap

- [x] End-to-end pipeline: generate → rollout → verify → filter → QLoRA → evaluate → demo
- [x] Pilot run on 20 verified trajectories
- [ ] Full teacher run and the 100 / 300 / 600 data-size ablation
- [ ] GSM8K and BFCL numbers for all three models
- [ ] Second student (Llama-3.2-3B)
- [ ] Publish the fine-tuned adapter on Hugging Face

---

**Kashyap Barad** · AI/ML student, open to **AI/ML internships** · [GitHub](https://github.com/kashyap1757)
