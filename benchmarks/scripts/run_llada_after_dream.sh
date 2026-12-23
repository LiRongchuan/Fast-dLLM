#!/usr/bin/env bash
# Queue LLaDA behind the currently running Dream job on the Dream GPU (GPU1).
#
#   bash benchmarks/scripts/run_llada_after_dream.sh
#
# LLaDA was paused mid native/MATH; --resume keeps those samples and
# --skip-done skips the native cells that are already complete.
set -uo pipefail

cd "$(dirname "$0")/../.."
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=1

mkdir -p /tmp/full_bench
echo "[$(date)] queued; waiting for Dream to finish" | tee -a /tmp/full_bench/llada_after_dream.log
while pgrep -f "benchmarks/run_matrix.py --model dream" >/dev/null; do
  sleep 30
done
echo "[$(date)] Dream finished; waiting for GPU1 to drain" | tee -a /tmp/full_bench/llada_after_dream.log
while pgrep -f "benchmarks/run_matrix.py" >/dev/null; do
  sleep 15
done

echo "[$(date)] starting LLaDA on the Dream GPU (GPU1)" | tee -a /tmp/full_bench/llada_after_dream.log
CUDA_VISIBLE_DEVICES=1 python benchmarks/run_matrix.py \
  --model llada --device cuda:0 \
  --algs native,self_spec,traj_spec \
  --datasets gsm8k,humaneval,mbpp,math \
  --limit 0 --progress --resume --skip-done \
  --output-root benchmarks/results \
  >> /tmp/full_bench/llada_after_dream.log 2>&1

echo "[$(date)] LLaDA done; rescoring code cells" | tee -a /tmp/full_bench/llada_after_dream.log
python benchmarks/rescore.py benchmarks/results \
  --datasets humaneval --workers 8 >> /tmp/full_bench/llada_after_dream.log 2>&1
python benchmarks/summarize.py benchmarks/results --detail \
  --md benchmarks/results/report.md >> /tmp/full_bench/llada_after_dream.log 2>&1
echo "[$(date)] report regenerated" | tee -a /tmp/full_bench/llada_after_dream.log
