"""Aggregate benchmark metrics into Markdown / CSV tables.

Expected layout (produced by ``run_bench.py``)::

    benchmarks/results/<model>/<alg>/<dataset>/metrics.json

Usage::

    python benchmarks/summarize.py benchmarks/results
    python benchmarks/summarize.py benchmarks/results --md report.md

The first table per model mirrors the paper layout (TPS / Steps / Acc /
Speedup relative to the unaccelerated Vanilla baseline); a detailed table with
TPF and latency follows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional

DATASETS = ["gsm8k", "humaneval", "mbpp", "math"]
DATASET_TITLE = {
    "humaneval": "HumanEval-164",
    "gsm8k": "GSM8K-1319",
    "mbpp": "MBPP-500",
    "math": "MATH-500",
}
DATASET_LABEL = {
    "humaneval": "HumanEval",
    "gsm8k": "GSM8K",
    "mbpp": "MBPP",
    "math": "MATH",
}
ALGS = [
    "vanilla",
    "native",
    "self_spec",
    "traj_spec",
    "chunk_spec",
    "chunk_spec_tau099",
    "chunk_spec_floor06",
    "native_thr095",
    "native_top1",
]
ALG_TITLE = {
    "vanilla": "Vanilla",
    "native": "Fast-dLLM (DC)",
    "self_spec": "Ours (self-spec)",
    "traj_spec": "Ours (traj-spec)",
    "chunk_spec": "Ours (chunk-spec, τ=0.95)",
    "chunk_spec_tau099": "Ours (chunk-spec, τ=0.99)",
    "chunk_spec_floor06": "Ours (chunk-spec, τ=0.95, floor=0.6)",
    "native_thr095": "Fast-dLLM (DC, thr=0.95)",
    "native_top1": "Fast-dLLM (DC, top-1)",
}
MODELS = ["dream_base", "dream", "llada"]
MODEL_TITLE = {
    "llada": "LLaDA-8B-Instruct",
    "dream": "Dream-v0-Instruct-7B",
    "dream_base": "Dream-v0-Base-7B",
}


def load(results: Path, model: str, alg: str, dataset: str) -> Optional[Dict]:
    cell = results / model / alg / dataset
    path = cell / "metrics.json"
    if not path.exists():
        return None
    try:
        metrics = json.loads(path.read_text())
    except json.JSONDecodeError:
        return None
    # Recompute throughput as total valid tokens / total generation time so
    # cells produced before the switch away from the per-sample mean are
    # comparable: the reference tables use the aggregate convention.
    samples = cell / "samples.jsonl"
    if samples.exists():
        emit = gen = 0.0
        for line in samples.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            emit += record.get("emitted_tokens") or 0
            gen += record.get("gen_seconds") or 0.0
        if gen > 0:
            metrics["tokens_per_second"] = emit / gen
    return metrics


def fmt(value, digits=2, pct=False):
    if value is None:
        return "—"
    return f"{value * 100:.{digits}f}%" if pct else f"{value:.{digits}f}"


def paper_table(results: Path, model: str) -> str:
    """Paper layout: one block per dataset, speedup vs Vanilla TPS."""
    lines = [
        f"## {MODEL_TITLE[model]}",
        "",
        "| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for dataset in DATASETS:
        metrics = {alg: load(results, model, alg, dataset) for alg in ALGS}
        if not any(metrics.values()):
            continue
        vanilla_tps = (metrics["vanilla"] or {}).get("tokens_per_second")
        for alg in ALGS:
            m = metrics[alg]
            if not m:
                continue
            tps = m.get("tokens_per_second")
            speedup = (
                f"{tps / vanilla_tps:.1f}×"
                if tps and vanilla_tps
                else "—"
            )
            lines.append(
                f"| {DATASET_LABEL[dataset]} | {ALG_TITLE[alg]} | "
                f"{fmt(tps, 1)} | {fmt(m.get('steps'), 1)} | "
                f"{fmt(m.get('accuracy'), 1, pct=True)} | {speedup} |"
            )
    lines.append("")
    return "\n".join(lines)


def chunk_tau_table(results: Path, model: str) -> str:
    """chunk-spec tau=0.95 vs tau=0.99 side by side (only cells present)."""
    rows = []
    for dataset in DATASETS:
        base = load(results, model, "chunk_spec", dataset)
        alt = load(results, model, "chunk_spec_tau099", dataset)
        if base and alt:
            rows.append((dataset, base, alt))
    if not rows:
        return ""
    lines = [
        f"## {MODEL_TITLE[model]} — chunk-spec τ sweep",
        "",
        "| Benchmark | τ | TPS↑ | Steps↓ | Acc.↑ | TPF |",
        "|---|---|---:|---:|---:|---:|",
    ]

    def delta(value, digits=2, suffix=""):
        if value is None:
            return "—"
        return f"{value:+.{digits}f}{suffix}"

    for dataset, base, alt in rows:
        for name, m in (("0.95", base), ("0.99", alt)):
            lines.append(
                f"| {DATASET_LABEL[dataset]} | {name} | "
                f"{fmt(m.get('tokens_per_second'), 1)} | "
                f"{fmt(m.get('steps'), 1)} | "
                f"{fmt(m.get('accuracy'), 1, pct=True)} | "
                f"{fmt(m.get('tokens_per_forward'))} |"
            )
        lines.append(
            f"| {DATASET_LABEL[dataset]} | Δ (0.99−0.95) | "
            f"{delta(alt.get('tokens_per_second') - base.get('tokens_per_second'), 1)} | "
            f"{delta(alt.get('steps') - base.get('steps'), 1)} | "
            f"{delta(100 * (alt.get('accuracy') - base.get('accuracy')), 1, 'pp')} | "
            f"{delta(alt.get('tokens_per_forward') - base.get('tokens_per_forward'))} |"
        )
    lines.append("")
    return "\n".join(lines)


def eos_incl_table(results: Path, model: str) -> str:
    """MBPP/MATH throughput with EOS padding counted as generated tokens."""
    rows = []
    for dataset in ("mbpp", "math"):
        for alg in ALGS:
            m = load(results, model, alg, dataset)
            if not m or m.get("tokens_per_forward_incl_eos") is None:
                continue
            rows.append(
                f"| {DATASET_LABEL[dataset]} | {ALG_TITLE[alg]} | "
                f"{fmt(m.get('accuracy'), 1, pct=True)} | "
                f"{fmt(m.get('steps'), 1)} | "
                f"{fmt(m.get('tokens_per_forward'))} | "
                f"**{fmt(m.get('tokens_per_forward_incl_eos'))}** | "
                f"{fmt(m.get('tokens_per_second'), 1)} | "
                f"**{fmt(m.get('tokens_per_second_incl_eos'), 1)}** |"
            )
    if not rows:
        return ""
    return "\n".join(
        [
            f"## {MODEL_TITLE[model]} — EOS-inclusive TPF/TPS (MBPP/MATH)",
            "",
            "Every committed canvas position counts as a generated token, "
            "including EOS padding: `TPF = 512 / forwards`, "
            "`TPS = 512 / generation seconds`. Accuracy/Steps are unchanged; "
            "the old valid-token columns are kept for comparison.",
            "",
            "| Dataset | Method | Acc.↑ | Steps↓ | TPF (valid) | "
            "TPF (EOS-incl.) | TPS (valid) | TPS (EOS-incl.) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
            *rows,
            "",
        ]
    )


def detail_table(results: Path, model: str) -> str:
    lines = [
        f"## {MODEL_TITLE[model]} — detail",
        "",
        "| decoder | dataset | acc | correct/n | TPF | Steps | tok/s | "
        "gen s | e2e mean s |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for alg in ALGS:
        for dataset in DATASETS:
            m = load(results, model, alg, dataset)
            if not m:
                continue
            lines.append(
                f"| {ALG_TITLE[alg]} | {DATASET_TITLE[dataset]} | "
                f"{fmt(m.get('accuracy'), pct=True)} | "
                f"{m.get('correct', 0)}/{m.get('n', 0)} | "
                f"{fmt(m.get('tokens_per_forward'))} | "
                f"{fmt(m.get('steps'), 1)} | "
                f"{fmt(m.get('tokens_per_second'))} | "
                f"{fmt(m.get('mean_gen_seconds'))} | "
                f"{fmt(m.get('mean_e2e_seconds'))} |"
            )
    lines.append("")

    lines.append(
        "| decoder | micro acc | macro acc | mean TPF | mean Steps | "
        "mean tok/s |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|")
    for alg in ALGS:
        cells = [load(results, model, alg, d) for d in DATASETS]
        cells = [c for c in cells if c and c.get("n")]
        if not cells:
            continue
        correct = sum(c["correct"] for c in cells)
        total = sum(c["n"] for c in cells)
        macro = sum(c["accuracy"] for c in cells) / len(cells)
        tpf = [c["tokens_per_forward"] for c in cells if c.get("tokens_per_forward")]
        steps = [c["steps"] for c in cells if c.get("steps")]
        tps = [c["tokens_per_second"] for c in cells if c.get("tokens_per_second")]
        lines.append(
            f"| {ALG_TITLE[alg]} | {fmt(correct / total, pct=True)} | "
            f"{fmt(macro, pct=True)} | "
            f"{fmt(sum(tpf) / len(tpf) if tpf else None)} | "
            f"{fmt(sum(steps) / len(steps) if steps else None, 1)} | "
            f"{fmt(sum(tps) / len(tps) if tps else None)} |"
        )
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("results", nargs="?", default="benchmarks/results")
    ap.add_argument("--md", default=None, help="write the report here")
    ap.add_argument(
        "--detail", action="store_true", help="also emit per-cell latency table"
    )
    args = ap.parse_args()

    results = Path(args.results)
    chunks = ["# Fast-dLLM speculative decoding benchmark", ""]
    for model in MODELS:
        if (results / model).exists():
            chunks.append(paper_table(results, model))
            tau_table = chunk_tau_table(results, model)
            if tau_table:
                chunks.append(tau_table)
            incl = eos_incl_table(results, model)
            if incl:
                chunks.append(incl)
            if args.detail:
                chunks.append(detail_table(results, model))
    report = "\n".join(chunks)
    print(report)
    if args.md:
        Path(args.md).write_text(report)
        print(f"wrote {args.md}")


if __name__ == "__main__":
    main()
