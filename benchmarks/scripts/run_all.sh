#!/usr/bin/env bash
# Full four-dataset x four-decoder sweep.
#
#   bash benchmarks/scripts/run_all.sh            # both models, GPU0 + GPU1
#   bash benchmarks/scripts/run_all.sh llada      # one model
#
# Optional per-dataset cap (0 = full split):
#   BENCH_LIMIT=40 bash benchmarks/scripts/run_all.sh both
#
# Results land in benchmarks/results/<model>/<alg>/<dataset>/.
set -euo pipefail

cd "$(dirname "$0")/../.."
export HF_ALLOW_CODE_EVAL=1
export HF_DATASETS_TRUST_REMOTE_CODE=1
export PYTHONUNBUFFERED=1
# Models and all four datasets are already in the HF cache; avoid flaky
# mirror HEAD requests stalling the run.
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export HF_DATASETS_OFFLINE="${HF_DATASETS_OFFLINE:-1}"
export TRANSFORMERS_OFFLINE="${TRANSFORMERS_OFFLINE:-1}"

MODEL="${1:-both}"
DATASETS="${DATASETS:-humaneval,gsm8k,mbpp,math}"
# The unaccelerated Vanilla baseline is ~5-10x slower than the accelerated
# decoders; opt in with ALGS=vanilla,native,... when collecting the paper table.
ALGS="${ALGS:-native,self_spec,traj_spec,chunk_spec}"

# run_matrix.py caps are per dataset; use the smallest non-zero cap when the
# caller asks for a quick subset.
LIMIT="${BENCH_LIMIT:-0}"
if [[ "${LIMIT}" == "0" ]]; then
  for var in BENCH_LIMIT_HUMANEVAL BENCH_LIMIT_GSM8K BENCH_LIMIT_MBPP BENCH_LIMIT_MATH; do
    value="${!var:-0}"
    if [[ "${value}" != "0" ]]; then
      LIMIT="${value}"
      break
    fi
  done
fi

run_model() {
  local model="$1" gpu="$2"
  echo ">>> ${model} (GPU ${gpu}, limit ${LIMIT})"
  CUDA_VISIBLE_DEVICES="${gpu}" python benchmarks/run_matrix.py \
    --model "${model}" --device cuda:0 \
    --algs "${ALGS}" --datasets "${DATASETS}" \
    --limit "${LIMIT}" --progress --output-root benchmarks/results
}

if [[ "${MODEL}" == "both" ]]; then
  run_model llada 0 & pid_a=$!
  run_model dream 1 & pid_b=$!
  wait "${pid_a}" "${pid_b}"
elif [[ "${MODEL}" == "llada" ]]; then
  run_model llada 0
elif [[ "${MODEL}" == "dream" ]]; then
  run_model dream 1
elif [[ "${MODEL}" == "dream_base" ]]; then
  # The reference Fast-dLLM / trajectory-spec Dream tables use the Base
  # checkpoint (full 512-token canvas, no EOS filler).
  run_model dream_base 1
else
  echo "usage: $0 [both|llada|dream]" >&2
  exit 2
fi

python benchmarks/summarize.py benchmarks/results \
  --detail --md benchmarks/results/report.md
