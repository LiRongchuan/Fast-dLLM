"""Run one (model, decoder, dataset) benchmark cell with Fast-dLLM v1.

Example
-------
    python benchmarks/run_bench.py \
        --model llada --alg native --dataset humaneval \
        --config benchmarks/configs/llada_native.yaml \
        --output-dir benchmarks/results/llada/native/humaneval

The output is ``samples.jsonl`` (one record per problem) plus ``metrics.json``
with accuracy, TPF (tokens per model forward), TPS (tokens per generation
second) and end-to-end latency.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

import torch
import yaml

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
sys.path.insert(0, str(REPO_DIR / "v1"))

from dllm_spec import SpecConfig, SpecDecoder  # noqa: E402
from dllm_spec.adapters import load_model  # noqa: E402

import eval_utils as ev  # noqa: E402

MODEL_PATHS = {
    "llada": "GSAI-ML/LLaDA-8B-Instruct",
    "dream": "Dream-org/Dream-v0-Instruct-7B",
    # The Fast-dLLM reference tables (paper Table 2 and the trajectory-spec
    # paper's Table 3) are Dream-v0-Base-7B: the Base model keeps generating
    # to the full 512-token canvas instead of emitting EOS filler, which is
    # what makes their "valid tokens" / TPS comparable.  Same tokenizer and
    # mask id as Instruct.
    "dream_base": "Dream-org/Dream-v0-Base-7B",
}
# Dream uses a different mask token from LLaDA (151666 vs 126336); getting
# this wrong leaves the canvas un-masked and silently produces empty outputs.
MASK_IDS = {"llada": 126336, "dream": 151666, "dream_base": 151666}
# Fast-dLLM's accelerated decoders use confidence_threshold for both models
# (see the official ``eval.py`` / ``eval_llada.py`` commands).
RANKING = {"llada": "confidence", "dream": "confidence", "dream_base": "confidence"}
# The unaccelerated baselines use each model's own sampler: LLaDA
# low-confidence remasking, Dream entropy (``alg=entropy``).
VANILLA_RANKING = {
    "llada": "confidence",
    "dream": "entropy",
    "dream_base": "entropy",
}
LOGIT_SHIFT = {"llada": 0, "dream": 1, "dream_base": 1}
EOS_IDS = {"llada": 126081, "dream": 151643, "dream_base": 151643}

SPLITS = {
    "humaneval": ("openai/openai_humaneval", None, "test"),
    "gsm8k": ("openai/gsm8k", "main", "test"),
    "mbpp": ("mbpp", None, "test"),
    "math": ("HuggingFaceH4/MATH-500", None, "test"),
}


def load_dataset(dataset: str):
    from datasets import load_dataset as hf_load

    name, config, split = SPLITS[dataset]
    return hf_load(name, config, split=split)


def load_config(path: Optional[str], args) -> SpecConfig:
    raw: Dict = {}
    if path:
        raw = yaml.safe_load(Path(path).read_text()) or {}
    default_ranking = (
        VANILLA_RANKING[args.model]
        if args.alg == "vanilla"
        else RANKING[args.model]
    )
    raw.setdefault("ranking", default_ranking)
    raw.setdefault("mask_id", MASK_IDS[args.model])
    raw.setdefault("eos_id", EOS_IDS[args.model])
    raw["alg"] = args.alg if args.alg else raw.get("alg", "native")
    raw["gen_length"] = args.gen_length or raw.get("gen_length", 512)
    raw["block_length"] = args.block_length or raw.get("block_length", 32)
    # ``alg`` in the YAML is informational; the CLI selects the decoder.
    unknown = set(raw) - set(SpecConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    return SpecConfig(**raw)


def mask_generated(tokenizer, sequence: torch.Tensor, prompt_len: int,
                   eos_id: int) -> str:
    ids = sequence[0, prompt_len:].tolist()
    if eos_id in ids:
        ids = ids[: ids.index(eos_id)]
    return tokenizer.decode(ids, skip_special_tokens=True)


def percentile(values: List[float], p: float) -> Optional[float]:
    if not values:
        return None
    values = sorted(values)
    k = (len(values) - 1) * p / 100
    f = int(k)
    c = min(f + 1, len(values) - 1)
    return values[f] if f == c else values[f] + (values[c] - values[f]) * (k - f)


def task_id(dataset: str, example: Dict, index: int) -> str:
    if dataset == "humaneval":
        return example["task_id"]
    if dataset == "mbpp":
        return f"mbpp_{example['task_id']}"
    if dataset == "math":
        return str(example.get("unique_id", index))
    return str(index)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream", "dream_base"], required=True)
    ap.add_argument(
        "--alg",
        choices=["vanilla", "native", "self_spec", "traj_spec", "chunk_spec"],
        required=True,
    )
    ap.add_argument("--dataset", choices=sorted(SPLITS), required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gen-length", type=int, default=0)
    ap.add_argument("--block-length", type=int, default=0)
    ap.add_argument("--threshold", type=float, default=None,
                    help="override the config confidence threshold")
    ap.add_argument("--add-bos", action="store_true",
                    help="prepend BOS to Dream prompts (official eval does not)")
    ap.add_argument("--eos-policy", choices=["full", "after_block"],
                    default=None, help="override the EOS suppression policy")
    ap.add_argument("--no-suppress-eos", action="store_true",
                    help="disable EOS suppression (matches the legacy "
                         "MBPP/MATH protocol)")
    ap.add_argument("--traj-tau", type=float, default=None,
                    help="override the trajectory root-split threshold")
    ap.add_argument("--max-spec-tokens", type=int, default=None,
                    help="override the self-spec (SSD) draft length")
    ap.add_argument("--refresh-interval", type=int, default=None,
                    help="self-spec cache refresh interval; SSD always warms "
                         "the dual cache once per block (= block_length)")
    ap.add_argument("--tau", type=float, default=None,
                    help="override chunk-spec's high/low confidence split")
    ap.add_argument("--high-chunk-size", type=int, default=None,
                    help="override chunk-spec's decisions per verification level")
    ap.add_argument("--cp-penalty", type=float, default=None,
                    help="override chunk-spec's changepoint penalty")
    ap.add_argument("--min-conf-ratio", type=float, default=None,
                    help="override chunk-spec's low-chain confidence floor")
    ap.add_argument("--promote-tau", type=float, default=None,
                    help="override chunk-spec's pooled-draft promotion gate")
    ap.add_argument("--low-commit-threshold", type=float, default=None,
                    help="override chunk-spec's absolute confidence floor for "
                         "committing a low (conf <= tau) decision (0 = off)")
    ap.add_argument("--max-batch-size", type=int, default=None,
                    help="override chunk-spec's verification row cap (0 = off)")
    ap.add_argument("--max-commits-per-round", type=int, default=None,
                    help="override chunk-spec's per-round commit budget "
                         "(diagnostic; 0 = uncapped)")
    ap.add_argument("--code-timeout", type=float, default=10.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--progress", action="store_true")
    ap.add_argument(
        "--gsm8k-fewshot",
        choices=["auto", "0", "5"],
        default="auto",
        help="cot format only: auto/5 = 5-shot Q/A, 0 = 0-shot",
    )
    ap.add_argument(
        "--gsm8k-format",
        choices=["lmeval", "cot"],
        default="lmeval",
        help="lmeval: lm-eval `gsm8k` task (Question:/Answer:, #### N; this is "
             "what the Fast-dLLM eval scripts and the reference tables use); "
             "cot: earlier Q/A + 'The answer is X' template",
    )
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    samples_path = out_dir / "samples.jsonl"

    done = 0
    if args.resume and samples_path.exists():
        with open(samples_path) as fin:
            done = sum(1 for line in fin if line.strip())
        print(f"resume: {done} samples already present", flush=True)

    cfg = load_config(args.config, args)
    if args.eos_policy is not None:
        cfg.eos_policy = args.eos_policy
    if args.no_suppress_eos:
        cfg.suppress_eos = False
    if args.threshold is not None:
        cfg.threshold = args.threshold
    if args.traj_tau is not None:
        cfg.traj_tau = args.traj_tau
    if args.max_spec_tokens is not None:
        cfg.max_spec_tokens = args.max_spec_tokens
    if args.tau is not None:
        cfg.tau = args.tau
    if args.high_chunk_size is not None:
        cfg.high_chunk_size = args.high_chunk_size
    if args.cp_penalty is not None:
        cfg.cp_penalty = args.cp_penalty
    if args.min_conf_ratio is not None:
        cfg.min_conf_ratio = args.min_conf_ratio
    if args.promote_tau is not None:
        cfg.promote_tau = args.promote_tau
    if args.low_commit_threshold is not None:
        cfg.low_commit_threshold = args.low_commit_threshold
    if args.max_batch_size is not None:
        cfg.max_batch_size = args.max_batch_size
    if args.max_commits_per_round is not None:
        cfg.max_commits_per_round = args.max_commits_per_round
    if args.refresh_interval is not None:
        cfg.refresh_interval = args.refresh_interval
    cfg.progress = args.progress
    if args.gsm8k_fewshot == "auto":
        gsm8k_fewshot = True
    else:
        gsm8k_fewshot = args.gsm8k_fewshot == "5"
    model_path = args.model_path or MODEL_PATHS[args.model]
    model, tokenizer = load_model(args.model, model_path, args.device)
    decoder = SpecDecoder(model, cfg, logit_shift=LOGIT_SHIFT[args.model])
    cfg = decoder.cfg  # normalized: resolved steps / traj_tau / max_rounds

    dataset = load_dataset(args.dataset)
    indices = list(range(len(dataset)))
    if args.offset:
        indices = indices[args.offset:]
    if args.limit > 0:
        indices = indices[: args.limit]
    if done:
        indices = indices[done:]

    print(
        f"[{args.model}/{args.alg}/{args.dataset}] {len(indices)} samples "
        f"gen={cfg.gen_length} block={cfg.block_length} steps={cfg.steps} "
        f"threshold={cfg.threshold} tau={cfg.traj_tau} "
        f"K={cfg.max_spec_tokens} tree={cfg.tree_width}x{cfg.tree_depth} "
        f"cp_tau={cfg.tau} cp_chunk={cfg.high_chunk_size}",
        flush=True,
    )

    records: List[Dict] = []
    mode = "a" if done else "w"
    with open(samples_path, mode, encoding="utf-8") as fout:
        for step, index in enumerate(indices, 1):
            example = dataset[index]
            prompt = ev.build_prompt(
                args.dataset,
                example,
                gsm8k_fewshot=gsm8k_fewshot,
                dream_style=args.model.startswith("dream"),
                gsm8k_format=args.gsm8k_format,
                index=index,
            )
            prompt_text = ev.encode_prompt(tokenizer, prompt, args.model, add_bos=args.add_bos)
            input_ids = tokenizer(prompt_text)["input_ids"]
            ids = torch.tensor(input_ids, dtype=torch.long, device=args.device).unsqueeze(0)

            e2e_start = time.perf_counter()
            result = decoder.generate(ids)
            e2e_s = time.perf_counter() - e2e_start

            text = mask_generated(
                tokenizer, result.sequences, ids.shape[1], EOS_IDS[args.model]
            )

            if args.dataset in ("humaneval", "mbpp"):
                correct, err, scored = ev.score_code(
                    args.dataset, example, text, args.code_timeout
                )
                pred = gold = None
            else:
                correct, pred, gold = ev.score_answer(
                    args.dataset,
                    example,
                    text,
                    strict_match=(
                        args.dataset == "gsm8k"
                        and args.gsm8k_format == "lmeval"
                    ),
                )
                err = None

            record = {
                "model": args.model,
                "alg": args.alg,
                "dataset": args.dataset,
                "task_id": task_id(args.dataset, example, index),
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
                    if result.elapsed_s
                    else None
                ),
                "e2e_seconds": e2e_s,
                "rounds": result.rounds,
                "mean_accepted": result.mean_accepted,
                "per_block_rounds": result.per_block_rounds,
                # Chunk-spec commit-source counters (empty for other algs).
                "chunk_stats": dict(getattr(decoder, "cs_stats", {}) or {}),
                # Answer-phase cost: forwards/seconds until every position
                # before the first EOS is committed (excludes the EOS tail).
                "answer_forwards": result.answer_forwards,
                "answer_seconds": result.answer_seconds,
                "answer_tokens": result.answer_tokens,
                "answer_tokens_per_forward": result.answer_tokens_per_forward,
                "answer_tokens_per_second": result.answer_tokens_per_second,
                # EOS-inclusive throughput: every committed canvas position
                # (including EOS padding) counts as a generated token.
                "committed_tokens": result.committed_tokens,
                "tokens_per_forward_incl_eos": (
                    result.tokens_per_forward_incl_eos
                ),
                "tokens_per_second_incl_eos": (
                    result.tokens_per_second_incl_eos
                ),
            }
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            fout.flush()
            records.append(record)
            if step % 10 == 0 or step == len(indices):
                acc = sum(r["correct"] for r in records) / len(records)
                tpf = [r["tokens_per_forward"] for r in records]
                print(
                    f"  [{step}/{len(indices)}] acc={acc:.3f} "
                    f"tpf={sum(tpf) / len(tpf):.2f} "
                    f"last={result.elapsed_s:.2f}s",
                    flush=True,
                )

    # Include previously completed records when resuming.
    all_records = []
    with open(samples_path, encoding="utf-8") as fin:
        for line in fin:
            if line.strip():
                all_records.append(json.loads(line))

    n = len(all_records)
    correct = sum(1 for r in all_records if r["correct"])
    tpf = [r["tokens_per_forward"] for r in all_records if r.get("tokens_per_forward")]
    steps = [r["forwards"] for r in all_records if r.get("forwards")]
    e2e = [r["e2e_seconds"] for r in all_records if r.get("e2e_seconds")]
    gen = [r["gen_seconds"] for r in all_records if r.get("gen_seconds")]
    # Aggregate throughput: total valid tokens / total generation time.  This
    # is the reference tables' convention (and the official ``show_speed``
    # counter); the per-sample mean over-weights the short, fast problems.
    total_emit = sum(r["emitted_tokens"] for r in all_records
                     if r.get("emitted_tokens") is not None)
    total_gen = sum(gen)
    # Answer-phase aggregates: stop at the first EOS instead of the padded
    # canvas. Equal to the totals when EOS is suppressed.
    ans_tpf = [r["answer_tokens_per_forward"] for r in all_records
               if r.get("answer_tokens_per_forward") is not None]
    ans_steps = [r["answer_forwards"] for r in all_records
                 if r.get("answer_forwards") is not None]
    total_ans_emit = sum(r.get("answer_tokens") or 0 for r in all_records)
    total_ans_gen = sum(r.get("answer_seconds") or 0.0 for r in all_records)
    incl_tpf = [r["tokens_per_forward_incl_eos"] for r in all_records
                if r.get("tokens_per_forward_incl_eos") is not None]
    total_committed = sum(r.get("committed_tokens") or 0
                          for r in all_records)
    chunk_stats_total: Dict[str, int] = {}
    for r in all_records:
        for key, value in (r.get("chunk_stats") or {}).items():
            chunk_stats_total[key] = chunk_stats_total.get(key, 0) + value
    metrics = {
        "model": args.model,
        "alg": args.alg,
        "dataset": args.dataset,
        "chunk_stats": chunk_stats_total,
        "n": n,
        "correct": correct,
        "accuracy": correct / n if n else None,
        "tokens_per_forward": sum(tpf) / len(tpf) if tpf else None,
        "tokens_per_second": total_emit / total_gen if total_gen else None,
        # "Steps" in the paper table: model forwards per problem (NFE).
        "steps": sum(steps) / len(steps) if steps else None,
        "answer_steps": sum(ans_steps) / len(ans_steps) if ans_steps else None,
        "answer_tokens_per_forward": (
            sum(ans_tpf) / len(ans_tpf) if ans_tpf else None
        ),
        "answer_tokens_per_second": (
            total_ans_emit / total_ans_gen if total_ans_gen else None
        ),
        "tokens_per_forward_incl_eos": (
            sum(incl_tpf) / len(incl_tpf) if incl_tpf else None
        ),
        "tokens_per_second_incl_eos": (
            total_committed / total_gen if total_gen else None
        ),
        "mean_gen_seconds": sum(gen) / len(gen) if gen else None,
        "mean_e2e_seconds": sum(e2e) / len(e2e) if e2e else None,
        "p50_e2e_seconds": percentile(e2e, 50),
        "p95_e2e_seconds": percentile(e2e, 95),
        "total_generation_seconds": sum(gen),
        "config": {
            k: v for k, v in cfg.__dict__.items() if k != "progress"
        },
    }
    (out_dir / "metrics.json").write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2)
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
