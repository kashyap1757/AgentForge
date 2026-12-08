# AgentForge

Improving small open-weight tool-calling agents through trajectory distillation and QLoRA.

A teacher agent (Qwen2.5-7B-Instruct via Ollama) solves procedurally generated multi-step tasks with tools.
Each trajectory is verified automatically. Only the clean, correct ones are kept (rejection sampling), and those
are used to QLoRA-fine-tune a small student (Qwen2.5-1.5B/3B-Instruct). The base student, the fine-tuned student
and the teacher are then compared on held-out tasks, GSM8K and BFCL.

```
tasks.generator ──> rollout (teacher) ──> verify ──> data (filter) ──> train (QLoRA) ──> evaluate ──> app
   worlds + gold       LangGraph agent      auto       rejection         PEFT 4-bit        metrics     Streamlit
```

## Layout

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

## Setup

```powershell
pip install -r requirements.txt
```

Install Ollama from https://ollama.com, then:

```powershell
ollama pull qwen2.5:7b-instruct
```

Llama-3.2-3B-Instruct is gated on Hugging Face. Accept the licence there, then run `huggingface-cli login`.

## Run the pipeline

```powershell
python -m pytest -q                                         # offline tests
python -m agentforge.tasks.generator                        # 25 worlds, 800 train / 200 test tasks
python -m agentforge.rollout --model teacher --limit 20     # dry run first, check the success rate
python -m agentforge.rollout --model teacher                # full run (hours; resumable)
python -m agentforge.data --traj data/trajectories/teacher_train.jsonl --filter strict
python -m agentforge.train --data data/sft/teacher_train-strict-all.jsonl --out runs/qwen2.5-1.5b-strict-all
python -m agentforge.evaluate run --model student_base --bench tasks gsm8k bfcl
python -m agentforge.evaluate run --model student_ft   --bench tasks gsm8k bfcl
python -m agentforge.evaluate run --model teacher      --bench tasks gsm8k
python -m agentforge.evaluate compare
streamlit run app/streamlit_app.py
```

## Ablations

| Ablation | How |
|---|---|
| Data size 100/300/600 | `train --data data/sft/teacher_train-strict-{100,300,600}.jsonl` (a size is only written if enough trajectories exist) |
| Filtered vs unfiltered | `data --filter unfiltered`, then train on that file |
| With vs without reflection | `rollout --no-reflection` → data → train; evaluate with `--no-reflection` |
| Second student | set `train.base_model` / `--base-model meta-llama/Llama-3.2-3B-Instruct` |
| Fair latency | evaluate `teacher_hf` (same HF backend as the students) instead of the Ollama teacher |

## Notes

- **8 GB GPU:** Ollama and training cannot run at the same time. Stop Ollama (`ollama stop qwen2.5:7b-instruct`) before training.
  For the 3B student, keep `max_seq_len: 2048` and batch size 1. Trajectories longer than that are dropped, not truncated.
- **Sandbox:** the Python tool runs in a separate process with a timeout and static checks. It is a restricted
  sandbox, not a security boundary. Use Docker if you need real isolation.
- **Colab/Kaggle:** copy the repo, `pip install -r requirements.txt`, and run `train` / `evaluate` with the `hf` backends.
  For teacher rollouts there, use `teacher_hf` instead of Ollama.
