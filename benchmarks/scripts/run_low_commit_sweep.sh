#!/usr/bin/env bash
# Sweep chunk-spec's low-confidence commit floor (--low-commit-threshold).
#
# Every low (conf <= tau) decision below the floor is left masked for a later
# round instead of being verified and committed on the current context.
#
#   FLOORS="0.0 0.6 0.75 0.85 0.9 0.95" GPU=cuda:1 \
#     bash benchmarks/scripts/run_low_commit_sweep.sh
#
# Cells are skipped when their metrics.json already exists, so the script can
# be re-run to fill gaps.  Results go to benchmarks/results_low_commit/.
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU=${GPU:-cuda:1}
OUT=${OUT:-benchmarks/results_low_commit}
GSM8K_LIMIT=${GSM8K_LIMIT:-200}
HE_LIMIT=${HE_LIMIT:-0}
FLOORS=${FLOORS:-"0.0 0.6 0.75 0.85 0.9 0.95"}
CFG=benchmarks/configs/dream_chunk_spec.yaml

tag_of() { echo "f${1/./p}"; }

run_cell() {  # dataset, floor, extra args...
  local ds=$1 floor=$2; shift 2
  local tag; tag=$(tag_of "$floor")
  local dir="$OUT/dream/chunk_spec/$ds/$tag"
  if [ -f "$dir/metrics.json" ]; then
    echo "skip $ds floor=$floor (done)"
    return
  fi
  echo "run  $ds floor=$floor -> $dir"
  local resume=""
  # A cell killed mid-run has samples but no metrics: continue where it stopped.
  if [ -s "$dir/samples.jsonl" ] && [ ! -f "$dir/metrics.json" ]; then
    resume="--resume"
  fi
  python benchmarks/run_bench.py --model dream --alg chunk_spec \
    --dataset "$ds" --config "$CFG" --device "$GPU" \
    --low-commit-threshold "$floor" --output-dir "$dir" $resume "$@"
}

for f in $FLOORS; do
  run_cell gsm8k "$f" --limit "$GSM8K_LIMIT"
  run_cell humaneval "$f" --limit "$HE_LIMIT" \
    --add-bos --eos-policy after_block
done
echo "sweep done -> $OUT"
