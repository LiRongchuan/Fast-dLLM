#!/usr/bin/env bash
# Clean reproduction of the Dream-v0-Instruct-7B self-spec (SCSD v3) cells
# into benchmarks/results/dream/self_spec_repro/ (the archived
# benchmarks/results/dream/self_spec/ results are left untouched).
#
# Protocol (see start.md §2/§6.3 and benchmarks/configs/dream_self_spec.yaml):
#   GSM8K     : lmeval per-document 5-shot, suppress_eos=full, no BOS
#   HumanEval : --add-bos --eos-policy after_block
#   MBPP/MATH : --no-suppress-eos (legacy protocol used by the report table)
#
# Usage:
#   DEVICE=cuda:1 bash benchmarks/scripts/run_self_spec_repro.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

out=benchmarks/results/dream/self_spec_repro
dev=${DEVICE:-cuda:1}
cfg=benchmarks/configs/dream_self_spec.yaml

run_cell() {
  local name=$1
  shift
  echo "===== START ${name} $(date -u +%FT%TZ) ====="
  python benchmarks/run_bench.py --model dream --alg self_spec \
    --config "${cfg}" --output-dir "${out}/${name}" --device "${dev}" \
    --resume "$@"
  local rc=$?
  echo "===== EXIT ${rc} ${name} $(date -u +%FT%TZ) ====="
  if [ "${rc}" -ne 0 ]; then
    echo "aborting after ${name} failure" >&2
    exit "${rc}"
  fi
}

run_cell humaneval --dataset humaneval --add-bos --eos-policy after_block
run_cell gsm8k --dataset gsm8k
run_cell mbpp --dataset mbpp --no-suppress-eos
run_cell math --dataset math --no-suppress-eos

echo "===== ALL CELLS DONE $(date -u +%FT%TZ) ====="
