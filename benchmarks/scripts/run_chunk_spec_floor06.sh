#!/usr/bin/env bash
# Full four-dataset chunk-spec run with the low-confidence commit floor 0.6.
#
# Cells are written to benchmarks/results/dream/chunk_spec_floor06/<dataset>
# (the path summarize.py picks up as "chunk-spec, τ=0.95, floor=0.6").
# GSM8K / HumanEval use the Instruct protocol; MBPP / MATH use the legacy
# no-EOS-suppression protocol of the existing chunk-spec cells.
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU=${GPU:-cuda:1}
OUT=${OUT:-benchmarks/results/dream/chunk_spec_floor06}
CFG=benchmarks/configs/dream_chunk_spec.yaml
FLOOR=0.6

run_cell() {  # dataset, extra args...
  local ds=$1; shift
  local dir="$OUT/$ds"
  if [ -f "$dir/metrics.json" ]; then
    echo "skip $ds (done)"
    return
  fi
  local resume=""
  if [ -s "$dir/samples.jsonl" ]; then
    resume="--resume"
  fi
  echo "run  $ds -> $dir"
  python benchmarks/run_bench.py --model dream --alg chunk_spec \
    --dataset "$ds" --config "$CFG" --device "$GPU" \
    --low-commit-threshold "$FLOOR" --output-dir "$dir" $resume "$@"
}

run_cell gsm8k
run_cell humaneval --add-bos --eos-policy after_block
run_cell mbpp --no-suppress-eos
run_cell math --no-suppress-eos
echo "floor06 four-dataset run done -> $OUT"
