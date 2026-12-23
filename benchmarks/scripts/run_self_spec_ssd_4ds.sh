#!/usr/bin/env bash
# Paper-aligned self-spec (SSD, Algorithm 1) full four-dataset run for
# Dream-v0-Instruct-7B.  Outputs go to a new directory so the archived
# SCSD v3 cells under results/dream/self_spec{,_repro}/ are left untouched.
#
# Protocol (see start.md §2/§6.3/§6.5):
#   GSM8K     : lm-eval per-document 5-shot, suppress_eos=full, no BOS
#   HumanEval : --add-bos --eos-policy after_block
#   MBPP/MATH : --no-suppress-eos (legacy protocol used by the report table)
# All cells: block_length=32, gen_length=512, max_spec_tokens=4, dual cache.
#
# Usage:
#   DEVICE=cuda:1 bash benchmarks/scripts/run_self_spec_ssd_4ds.sh
set -uo pipefail
cd "$(dirname "$0")/../.."

out=benchmarks/results/dream/self_spec_ssd_4ds
dev=${DEVICE:-cuda:1}
cfg=benchmarks/configs/dream_self_spec.yaml

run_cell() {
  local name=$1
  shift
  echo "===== START ${name} $(date -u +%FT%TZ) ====="
  python benchmarks/run_bench.py --model dream --alg self_spec \
    --config "${cfg}" --output-dir "${out}/${name}" --device "${dev}" \
    --resume --progress "$@"
  local rc=$?
  echo "===== EXIT ${rc} ${name} $(date -u +%FT%TZ) ====="
  if [ "${rc}" -ne 0 ]; then
    echo "aborting after ${name} failure" >&2
    exit "${rc}"
  fi
}

# Fastest cell first so a completed result exists early.
run_cell humaneval --dataset humaneval --add-bos --eos-policy after_block
run_cell gsm8k --dataset gsm8k
run_cell mbpp --dataset mbpp --no-suppress-eos
run_cell math --dataset math --no-suppress-eos

echo "===== ALL CELLS DONE $(date -u +%FT%TZ) ====="
