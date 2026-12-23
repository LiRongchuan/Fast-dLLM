#!/usr/bin/env bash
# Launch an evaluation cell fully detached from the calling shell/session.
#
#   bash benchmarks/scripts/run_detached.sh /tmp/eval_gsm8k.log -- \
#       python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
#       --config benchmarks/configs/dream_native.yaml \
#       --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume
#
# The child runs in its own session (setsid) with nohup, stdin closed and both
# streams redirected, so it survives terminal/session teardown.  Progress:
#   tail -f <log>;  kill $(pgrep -f 'run_bench.py ...')
set -euo pipefail

log="${1:?usage: run_detached.sh <log> -- <command...>}"
shift
if [[ "${1:-}" == "--" ]]; then
  shift
fi
mkdir -p "$(dirname "$log")"

setsid nohup "$@" >"$log" 2>&1 </dev/null &
pid=$!
echo "launched pid ${pid} (sid ${pid}) -> ${log}"
