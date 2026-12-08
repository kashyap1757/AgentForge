#!/usr/bin/env bash
# Mini end-to-end AgentForge run: every stage of the pipeline on a small scale (about 1.5 hours on an 8 GB GPU).
# Full scale = drop the --limit flags.
set -e
cd "$(dirname "$0")/.."
TEACH_N=${TEACH_N:-60}
EVAL_N=${EVAL_N:-15}
log() { echo "[$(date +%H:%M:%S)] $*"; }

log "STAGE 1/6  teacher rollouts on $TEACH_N training tasks (Ollama, Qwen2.5-7B)"
python -u -m agentforge.rollout --model teacher --limit "$TEACH_N"

log "STAGE 2/6  teacher evaluation on $EVAL_N held-out tasks"
python -u -m agentforge.evaluate run --model teacher --bench tasks --limit "$EVAL_N" --tag teacher

log "STAGE 3/6  free the GPU: stop the Ollama model"
# Unload through the HTTP API (works even when the ollama CLI is not on PATH).
curl -s http://localhost:11434/api/generate -d '{"model": "qwen2.5:7b-instruct", "keep_alive": 0}' > /dev/null || true

log "STAGE 4/6  verify + filter trajectories into an SFT dataset (rejection sampling)"
python -u -m agentforge.data --traj data/trajectories/teacher_train.jsonl --filter strict --name mini

log "STAGE 5/6  QLoRA fine-tuning of Qwen2.5-1.5B-Instruct"
python -u -m agentforge.train --data data/sft/mini-all.jsonl --out runs/qwen2.5-1.5b-mini --epochs 3

log "STAGE 6/6  evaluate base vs fine-tuned student on the same $EVAL_N held-out tasks"
python -u -m agentforge.evaluate run --model student_base --bench tasks --limit "$EVAL_N" --tag student_base
python -u -m agentforge.evaluate run --model student_ft --adapter runs/qwen2.5-1.5b-mini --bench tasks --limit "$EVAL_N" --tag student_ft
python -u -m agentforge.evaluate compare
log "DONE"
