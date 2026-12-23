"""Re-score stored generations without re-running the model.

Useful when the scoring/postprocessing changes (e.g. switching HumanEval to
the official ``sanitize`` postprocess). Rewrites ``samples.jsonl`` and
``metrics.json`` in place.

    python benchmarks/rescore.py benchmarks/results --datasets humaneval,mbpp
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
sys.path.insert(0, str(REPO_DIR / "v1"))
sys.path.insert(0, str(BENCH_DIR))

import eval_utils as ev  # noqa: E402
from run_bench import load_dataset, percentile  # noqa: E402

CODE_DATASETS = ("humaneval", "mbpp")


def _read(path: Path) -> List[Dict]:
    records: List[Dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            # A half-written concatenation from an interrupted run.
            continue
    return records


def _mean(values: List[float]):
    return sum(values) / len(values) if values else None


def rescore_cell(cell: Path, dataset: str, timeout: float, workers: int,
                 dry_run: bool) -> Tuple[int, int, int]:
    samples = cell / "samples.jsonl"
    if not samples.exists():
        return 0, 0, 0
    records = _read(samples)
    if not records:
        return 0, 0, 0
    data = load_dataset(dataset)

    def score(record: Dict) -> Tuple[bool, str]:
        example = data[record["dataset_index"]]
        ok, err, _prog = ev.score_code(
            dataset, example, record["output"], timeout
        )
        return ok, err

    before = sum(1 for r in records if r["correct"])
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(score, records))
    after = 0
    for record, (ok, err) in zip(records, results):
        record["correct"] = bool(ok)
        record["error"] = err or None
        after += int(bool(ok))

    if not dry_run:
        metrics_path = cell / "metrics.json"
        old = {}
        if metrics_path.exists():
            try:
                old = json.loads(metrics_path.read_text())
            except json.JSONDecodeError:
                old = {}
        # Older records do not carry ``committed_tokens``. These runs fill the
        # whole generation canvas (EOS padding included), so the committed
        # count is ``gen_length``; do not use this fallback for early-stop
        # runs.
        gen_length = int((old.get("config") or {}).get("gen_length") or 512)
        incl_tpf: List[float] = []
        total_committed = 0
        for r in records:
            committed = r.get("committed_tokens")
            if committed is None:
                committed = gen_length
            r["committed_tokens"] = committed
            fw = r.get("forwards") or 0
            r["tokens_per_forward_incl_eos"] = (
                committed / fw if fw else None
            )
            elapsed = r.get("gen_seconds") or 0.0
            r["tokens_per_second_incl_eos"] = (
                committed / elapsed if elapsed else None
            )
            total_committed += committed
            if fw:
                incl_tpf.append(committed / fw)
        samples.write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in records
            ),
            encoding="utf-8",
        )
        n = len(records)
        gen = [r["gen_seconds"] for r in records if r.get("gen_seconds")]
        e2e = [r["e2e_seconds"] for r in records if r.get("e2e_seconds")]
        total_emit = sum(r.get("emitted_tokens") or 0 for r in records)
        total_gen = sum(gen)
        ans_tpf = [r["answer_tokens_per_forward"] for r in records
                   if r.get("answer_tokens_per_forward") is not None]
        ans_steps = [r["answer_forwards"] for r in records
                     if r.get("answer_forwards") is not None]
        total_ans_emit = sum(r.get("answer_tokens") or 0 for r in records)
        total_ans_gen = sum(r.get("answer_seconds") or 0.0 for r in records)
        metrics = {
            "model": records[0]["model"],
            "alg": records[0]["alg"],
            "dataset": dataset,
            "n": n,
            "correct": after,
            "accuracy": after / n,
            "tokens_per_forward": _mean(
                [r["tokens_per_forward"] for r in records
                 if r.get("tokens_per_forward")]
            ),
            # Same convention as run_bench.py / summarize.py: total valid
            # tokens over total generation time (a per-sample mean would
            # over-weight short, fast problems).
            "tokens_per_second": total_emit / total_gen if total_gen else None,
            "steps": _mean(
                [r["forwards"] for r in records if r.get("forwards")]
            ),
            "answer_steps": _mean(ans_steps),
            "answer_tokens_per_forward": _mean(ans_tpf),
            "answer_tokens_per_second": (
                total_ans_emit / total_ans_gen if total_ans_gen else None
            ),
            "tokens_per_forward_incl_eos": _mean(incl_tpf),
            "tokens_per_second_incl_eos": (
                total_committed / total_gen if total_gen else None
            ),
            "mean_gen_seconds": _mean(gen),
            "mean_e2e_seconds": _mean(e2e),
            "p50_e2e_seconds": percentile(e2e, 50),
            "p95_e2e_seconds": percentile(e2e, 95),
            "total_generation_seconds": sum(gen),
            "config": old.get("config", {}),
        }
        metrics_path.write_text(
            json.dumps(metrics, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
    return before, after, len(records)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="benchmarks/results")
    ap.add_argument("--datasets", default=",".join(CODE_DATASETS))
    ap.add_argument("--timeout", type=float, default=10.0)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    datasets = set(args.datasets.split(","))
    root = Path(args.results)
    for cell in sorted(root.glob("*/*/*")):
        if cell.name not in datasets:
            continue
        dataset = cell.name
        before, after, n = rescore_cell(
            cell, dataset, args.timeout, args.workers, args.dry_run
        )
        if n:
            print(
                f"{cell}: {before}/{n} -> {after}/{n} "
                f"({after / n * 100:.1f}%)"
            )


if __name__ == "__main__":
    main()
