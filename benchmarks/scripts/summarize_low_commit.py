"""Summarize the chunk-spec low-commit-threshold sweep.

Reads ``benchmarks/results_low_commit/<model>/chunk_spec/<dataset>/f*/`` (the
layout written by ``run_low_commit_sweep.sh``) and prints one markdown table
per dataset.  ``f0`` is the reference cell: ``dAcc``/``dSteps``/``dTPS`` are
shown relative to it, and ``+/−`` is the paired per-sample win/loss count with
an exact McNemar p-value.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT = ROOT / "results_low_commit"


def load_cell(path: Path):
    metrics = json.loads((path / "metrics.json").read_text())
    samples = {}
    with open(path / "samples.jsonl", encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                r = json.loads(line)
                samples[r["dataset_index"]] = bool(r["correct"])
    return metrics, samples


def mcnemar_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def floor_of(tag: str) -> float:
    return float(tag[1:].replace("p", "."))


def main() -> None:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT
    for ds in ("gsm8k", "humaneval"):
        cells = sorted(
            (p for p in (root / "dream/chunk_spec" / ds).glob("f*")
             if (p / "metrics.json").exists()),
            key=lambda p: floor_of(p.name),
        )
        if not cells:
            continue
        loaded = {p.name: load_cell(p) for p in cells}
        ref = loaded.get("f00") or loaded[cells[0].name]
        print(f"\n### {ds} (n={ref[0]['n']}, reference = {cells[0].name})\n")
        print("| floor | acc | Steps | TPF | TPS | dAcc | dSteps | dTPS | +/- | p |")
        print("|---|---|---|---|---|---|---|---|---|---|")
        ref_name = cells[0].name
        for p in cells:
            m, s = loaded[p.name]
            smp = ref[1]
            common = sorted(set(s) & set(smp))
            wins = sum(s[i] and not smp[i] for i in common)
            losses = sum(smp[i] and not s[i] for i in common)
            pval = mcnemar_p(wins, losses)
            print(
                f"| {floor_of(p.name):.2f} | {m['accuracy']:.1%} "
                f"| {m['steps']:.1f} | {m['tokens_per_forward']:.2f} "
                f"| {m['tokens_per_second']:.1f} "
                f"| {(m['accuracy'] - ref[0]['accuracy']) * 100:+.1f}pp "
                f"| {(m['steps'] / ref[0]['steps'] - 1) * 100:+.1f}% "
                f"| {(m['tokens_per_second'] / ref[0]['tokens_per_second'] - 1) * 100:+.1f}% "
                f"| +{wins}/-{losses} | {pval:.3f} |"
            )


if __name__ == "__main__":
    main()
