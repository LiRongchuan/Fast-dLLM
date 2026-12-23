#!/usr/bin/env bash
# Full four-dataset Dream runs for the two native confidence decoders:
#   1. threshold = 0.95  (commit every position with confidence >= 0.95)
#   2. top-1             (commit only the most confident position per round)
#
# Waits for the chunk-spec floor=0.6 four-dataset run to finish first, then
# runs the two variants back to back.  Results go to
# benchmarks/results/dream/native_thr095/<dataset> and
# benchmarks/results/dream/native_top1/<dataset>.
set -euo pipefail
cd "$(dirname "$0")/../.."

GPU=${GPU:-cuda:1}
THR095_CFG=benchmarks/configs/dream_native.yaml
TOP1_CFG=benchmarks/configs/dream_native_top1.yaml

# ------------------------------------------------------------------ wait
if pgrep -f run_chunk_spec_floor06.sh >/dev/null; then
  echo "waiting for chunk-spec floor=0.6 run to finish..."
  while pgrep -f run_chunk_spec_floor06.sh >/dev/null; do sleep 60; done
fi
echo "chunk-spec floor=0.6 run is no longer running; starting native variants"

run_cell() {  # algdir config threshold(-|empty) dataset extra args...
  local algdir=$1 cfg=$2 thr=$3 ds=$4; shift 4
  local dir="benchmarks/results/dream/$algdir/$ds"
  if [ -f "$dir/metrics.json" ]; then
    echo "skip $algdir/$ds (done)"
    return
  fi
  local resume=""
  [ -s "$dir/samples.jsonl" ] && resume="--resume"
  local thrarg=""
  if [ -n "$thr" ] && [ "$thr" != "-" ]; then thrarg="--threshold $thr"; fi
  echo "run  $algdir/$ds"
  python benchmarks/run_bench.py --model dream --alg native \
    --dataset "$ds" --config "$cfg" --device "$GPU" \
    --output-dir "$dir" $thrarg $resume "$@"
}

for spec in \
  "native_thr095 $THR095_CFG 0.95 gsm8k" \
  "native_thr095 $THR095_CFG 0.95 humaneval --add-bos --eos-policy after_block" \
  "native_thr095 $THR095_CFG 0.95 mbpp --no-suppress-eos" \
  "native_thr095 $THR095_CFG 0.95 math --no-suppress-eos" \
  "native_top1 $TOP1_CFG - gsm8k" \
  "native_top1 $TOP1_CFG - humaneval --add-bos --eos-policy after_block" \
  "native_top1 $TOP1_CFG - mbpp --no-suppress-eos" \
  "native_top1 $TOP1_CFG - math --no-suppress-eos"
do
  # shellcheck disable=SC2086
  run_cell $spec
done
echo "native thr=0.95 / top-1 four-dataset runs done"
