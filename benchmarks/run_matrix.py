"""Run several (decoder, dataset) cells while loading the model only once.

``run_bench.py`` is convenient for a single cell but reloads an 8B checkpoint
for every cell.  This driver keeps one model resident and sweeps the requested
decoders/datasets, which is both faster and far more stable on a single GPU.

    python benchmarks/run_matrix.py --model llada --device cuda:0 --limit 40

Results use the same directory layout and ``samples.jsonl`` / ``metrics.json``
schema as ``run_bench.py``, so ``summarize.py`` reads them unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List

import torch

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
sys.path.insert(0, str(REPO_DIR / "v1"))
sys.path.insert(0, str(BENCH_DIR))

import run_bench as rb  # noqa: E402
from dllm_spec import SpecDecoder  # noqa: E402
from dllm_spec.adapters import load_model  # noqa: E402


GSM8K_FORMAT = "lmeval"


def apply_dataset_protocol(cfg, model: str, alg: str, dataset: str) -> bool:
    """Apply the per-dataset overrides used by ``run_bench.py`` for the cells.

    Only Dream-Instruct needs them: HumanEval decodes the answer/code block
    normally (``after_block`` EOS suppression + BOS), while the legacy
    MBPP/MATH protocol disables EOS suppression.  Returns whether the prompt
    needs a BOS prefix.
    """
    if model != "dream":
        return False
    if dataset == "humaneval":
        cfg.eos_policy = "after_block"
        # Native needs the calibrated threshold; chunk/self/traj-spec ignore it.
        if alg == "native":
            cfg.threshold = 0.9955
        return True
    if dataset in ("mbpp", "math"):
        cfg.suppress_eos = False
    return False


def run_cell(model, tokenizer, decoder, cfg, dataset, limit, out_dir,
             gsm8k_fewshot=False, progress=False, offset=0,
             resume=False, add_bos=False) -> Dict:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"

    data = rb.load_dataset(dataset)
    indices = list(range(len(data)))
    if offset:
        indices = indices[offset:]
    if limit > 0:
        indices = indices[:limit]

    done_indices = set()
    if resume and samples_path.exists():
        for line in samples_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                done_indices.add(int(json.loads(line)["dataset_index"]))
            except (json.JSONDecodeError, KeyError, TypeError, ValueError):
                continue
        indices = [i for i in indices if i not in done_indices]
        if done_indices:
            print(
                f"  resume: {len(done_indices)} samples already present, "
                f"{len(indices)} remaining",
                flush=True,
            )

    records: List[Dict] = []
    mode = "a" if done_indices else "w"
    with open(samples_path, mode, encoding="utf-8") as fout:
        for step, index in enumerate(indices, 1):
            example = data[index]
            prompt = rb.ev.build_prompt(
                dataset,
                example,
                gsm8k_fewshot=gsm8k_fewshot,
                dream_style=args.model.startswith("dream"),
                gsm8k_format=GSM8K_FORMAT,
                index=index,
            )
            prompt_text = rb.ev.encode_prompt(
                tokenizer, prompt, args.model, add_bos=add_bos
            )
            input_ids = tokenizer(prompt_text)["input_ids"]
            ids = torch.tensor(
                input_ids, dtype=torch.long, device=args.device
            ).unsqueeze(0)

            started = time.perf_counter()
            result = decoder.generate(ids)
            e2e_s = time.perf_counter() - started
            text = rb.mask_generated(
                tokenizer, result.sequences, ids.shape[1],
                rb.EOS_IDS[args.model],
            )

            if dataset in ("humaneval", "mbpp"):
                correct, err, _ = rb.ev.score_code(
                    dataset, example, text, args.code_timeout
                )
                pred = gold = None
            else:
                correct, pred, gold = rb.ev.score_answer(
                    dataset, example, text,
                    strict_match=(dataset == "gsm8k"
                                  and GSM8K_FORMAT == "lmeval"),
                )
                err = None

            record = {
                "model": args.model,
                "alg": decoder.cfg.alg,
                "dataset": dataset,
                "task_id": rb.task_id(dataset, example, index),
                "dataset_index": index,
                "correct": bool(correct),
                "error": err or None,
                "prediction": pred,
                "gold": gold,
                "prompt_text": prompt_text,
                "output": text,
                "forwards": result.forwards,
                "emitted_tokens": result.emitted_tokens,
                "tokens_per_forward": result.tokens_per_forward,
                "gen_seconds": result.elapsed_s,
                "tokens_per_second": (
                    result.emitted_tokens / result.elapsed_s
                    if result.elapsed_s else None
                ),
                "e2e_seconds": e2e_s,
                "rounds": result.rounds,
                "mean_accepted": result.mean_accepted,
                "per_block_rounds": result.per_block_rounds,
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            records.append(record)
            if progress and (step % 5 == 0 or step == len(indices)):
                acc = sum(r["correct"] for r in records) / len(records)
                tpf = sum(r["tokens_per_forward"] for r in records) / len(records)
                total = len(done_indices) + step
                print(
                    f"  {dataset} {total} acc(new)={acc:.3f} "
                    f"tpf={tpf:.2f} last={result.elapsed_s:.2f}s",
                    flush=True,
                )

    # Aggregate every record in the cell, including resumed ones.
    records = []
    for line in samples_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    n = len(records)
    correct = sum(1 for r in records if r["correct"])
    tpf = [r["tokens_per_forward"] for r in records]
    steps = [r["forwards"] for r in records if r.get("forwards")]
    e2e = [r["e2e_seconds"] for r in records]
    gen = [r["gen_seconds"] for r in records]
    total_emit = sum(r["emitted_tokens"] for r in records)
    total_gen = sum(gen)
    metrics = {
        "model": args.model,
        "alg": decoder.cfg.alg,
        "dataset": dataset,
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "tokens_per_forward": sum(tpf) / len(tpf) if tpf else None,
        "tokens_per_second": total_emit / total_gen if total_gen else None,
        "steps": sum(steps) / len(steps) if steps else None,
        "mean_gen_seconds": sum(gen) / len(gen) if gen else None,
        "mean_e2e_seconds": sum(e2e) / len(e2e) if e2e else None,
        "p50_e2e_seconds": rb.percentile(e2e, 50),
        "p95_e2e_seconds": rb.percentile(e2e, 95),
        "total_generation_seconds": sum(gen),
        "config": {
            k: v for k, v in decoder.cfg.__dict__.items()
            if k != "progress"
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2)
    )
    print(
        f"[{args.model}/{decoder.cfg.alg}/{dataset}] acc={correct}/{n} "
        f"tpf={metrics['tokens_per_forward']:.2f} "
        f"tps={metrics['tokens_per_second']:.1f} "
        f"e2e={metrics['mean_e2e_seconds']:.2f}s",
        flush=True,
    )
    return metrics


def main() -> None:
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream", "dream_base"], required=True)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--algs",
                    default="native,self_spec,traj_spec,chunk_spec")
    ap.add_argument("--datasets", default="humaneval,gsm8k,mbpp,math")
    ap.add_argument("--config-dir", default="benchmarks/configs")
    ap.add_argument("--output-root", default="benchmarks/results")
    ap.add_argument("--limit", type=int, default=0,
                    help="per-dataset cap (0 = full split)")
    ap.add_argument("--offset", type=int, default=0,
                    help="skip the first N examples (stratified subsets)")
    ap.add_argument("--code-timeout", type=float, default=10.0)
    ap.add_argument("--max-batch-size", type=int, default=None,
                    help="chunk-spec verification-row cap (default: config)")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument("--gsm8k-format", choices=["lmeval", "cot"],
                    default="lmeval")
    ap.add_argument(
        "--resume", action="store_true",
        help="append to samples.jsonl and skip already generated indices",
    )
    ap.add_argument(
        "--skip-done", action="store_true",
        help="skip a cell when metrics.json already covers the requested range",
    )
    global GSM8K_FORMAT
    args = ap.parse_args()
    GSM8K_FORMAT = args.gsm8k_format

    # `lmeval` uses lm-eval's 5-shot `Question:/Answer:` prompt with `####`
    # targets, exactly what the official Fast-dLLM eval scripts run.
    gsm8k_fewshot = True

    model_path = args.model_path or rb.MODEL_PATHS[args.model]
    model, tokenizer = load_model(args.model, model_path, args.device)

    for alg in args.algs.split(","):
        # ``dream_base`` shares the Dream decoder configs; only the checkpoint
        # differs.  ``vanilla`` configs live under configs/legacy/.
        cfg_model = "dream" if args.model.startswith("dream") else args.model
        cfg_path = Path(args.config_dir) / f"{cfg_model}_{alg}.yaml"
        if not cfg_path.exists():
            cfg_path = Path(args.config_dir) / "legacy" / f"{cfg_model}_{alg}.yaml"
        for dataset in args.datasets.split(","):
            # Rebuild the config/decoder per cell so the dataset protocol
            # (BOS / EOS policy / suppression) does not leak across datasets.
            cfg = rb.load_config(
                str(cfg_path),
                SimpleNamespace(model=args.model, alg=alg,
                                gen_length=0, block_length=0),
            )
            cfg.progress = args.progress
            if args.max_batch_size is not None:
                cfg.max_batch_size = args.max_batch_size
            add_bos = apply_dataset_protocol(
                cfg, args.model, alg, dataset
            )
            decoder = SpecDecoder(
                model, cfg, logit_shift=rb.LOGIT_SHIFT[args.model]
            )
            out = Path(args.output_root) / args.model / alg / dataset
            if args.skip_done and (out / "metrics.json").exists():
                try:
                    done = json.loads((out / "metrics.json").read_text())
                except json.JSONDecodeError:
                    done = {}
                expected = len(rb.load_dataset(dataset))
                if args.offset:
                    expected = max(0, expected - args.offset)
                if args.limit > 0:
                    expected = min(expected, args.limit)
                if done.get("n") == expected:
                    print(
                        f"[{args.model}/{alg}/{dataset}] complete, skipping",
                        flush=True,
                    )
                    continue
            run_cell(model, tokenizer, decoder, cfg, dataset,
                     args.limit, out, gsm8k_fewshot, args.progress,
                     offset=args.offset, resume=args.resume,
                     add_bos=add_bos)


if __name__ == "__main__":
    main()
