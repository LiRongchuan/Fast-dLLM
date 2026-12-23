"""Check that ``self_spec`` reproduces ``native`` top-1 decoding exactly.

SSD is lossless with respect to step-wise greedy decoding.  In this repo the
step-wise greedy reference is ``native`` with ``threshold: null`` (one
confidence-ranked commit per forward, ``dream_native_top1.yaml``).  This script
runs both decoders on the same prompts and compares the generated token ids.

The batched verification forward can differ from the reference's single-row
forward in the last bits; on Dream this occasionally flips a near-tie inside a
block even though the algorithm is exact.  Re-run with ``--serial`` (one row
per forward) to separate such kernel numerics from algorithmic divergence.

Usage
-----
    python benchmarks/check_self_spec_top1.py --model llada --dataset gsm8k \
        --limit 5 --device cuda:1

    python benchmarks/check_self_spec_top1.py --model dream --dataset humaneval \
        --limit 5 --device cuda:1 --add-bos --eos-policy after_block

    python benchmarks/check_self_spec_top1.py --model dream --dataset mbpp \
        --limit 5 --device cuda:1 --no-suppress-eos
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict

import torch
import yaml

BENCH_DIR = Path(__file__).resolve().parent
REPO_DIR = BENCH_DIR.parent
sys.path.insert(0, str(REPO_DIR / "v1"))

from dllm_spec import SpecConfig, SpecDecoder  # noqa: E402
from dllm_spec.adapters import load_model  # noqa: E402

import eval_utils as ev  # noqa: E402
import run_bench as rb  # noqa: E402


def build_config(path: Path, args) -> SpecConfig:
    raw: Dict = yaml.safe_load(path.read_text()) or {}
    raw.setdefault("ranking", rb.RANKING[args.model])
    raw.setdefault("mask_id", rb.MASK_IDS[args.model])
    raw.setdefault("eos_id", rb.EOS_IDS[args.model])
    raw["gen_length"] = args.gen_length or raw.get("gen_length", 512)
    raw["block_length"] = args.block_length or raw.get("block_length", 32)
    if args.eos_policy is not None:
        raw["eos_policy"] = args.eos_policy
    if args.no_suppress_eos:
        raw["suppress_eos"] = False
    if args.max_spec_tokens is not None:
        raw["max_spec_tokens"] = args.max_spec_tokens
    raw.pop("alg", None)
    return SpecConfig(**raw)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["llada", "dream", "dream_base"], required=True)
    ap.add_argument("--dataset", choices=sorted(rb.SPLITS), required=True)
    ap.add_argument("--config", default=None,
                    help="base config (default: <model>_self_spec.yaml)")
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=5)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--gen-length", type=int, default=0)
    ap.add_argument("--block-length", type=int, default=0)
    ap.add_argument("--max-spec-tokens", type=int, default=None)
    ap.add_argument("--add-bos", action="store_true")
    ap.add_argument("--eos-policy", choices=["full", "after_block"], default=None)
    ap.add_argument("--no-suppress-eos", action="store_true")
    ap.add_argument("--gsm8k-format", choices=["lmeval", "cot"],
                    default="lmeval")
    ap.add_argument("--gsm8k-fewshot", choices=["auto", "0", "5"],
                    default="auto")
    ap.add_argument("--serial", action="store_true",
                    help="diagnostic: forward verification rows one at a time "
                         "(separates algorithm from batched-kernel numerics)")
    args = ap.parse_args()

    if args.serial:
        orig = SpecDecoder._forward_dual_rows

        def serial_rows(self, states, past_key_values, replace_position,
                        shift_carry=None):
            outs = [
                orig(self, [s], past_key_values, replace_position, shift_carry)
                for s in states
            ]
            return torch.cat(outs, dim=0)

        SpecDecoder._forward_dual_rows = serial_rows

    cfg_path = Path(args.config) if args.config else (
        BENCH_DIR / "configs" / f"{args.model}_self_spec.yaml"
    )
    base = build_config(cfg_path, args)

    # Same protocol; the reference differs only in the commit rule.
    self_cfg = SpecConfig(**{**base.__dict__, "alg": "self_spec"})
    top1_cfg = SpecConfig(**{**base.__dict__, "alg": "native",
                             "threshold": None})

    model_path = args.model_path or rb.MODEL_PATHS[args.model]
    model, tokenizer = load_model(args.model, model_path, args.device)
    self_dec = SpecDecoder(model, self_cfg, logit_shift=rb.LOGIT_SHIFT[args.model])
    top1_dec = SpecDecoder(model, top1_cfg, logit_shift=rb.LOGIT_SHIFT[args.model])
    self_cfg, top1_cfg = self_dec.cfg, top1_dec.cfg

    gsm8k_fewshot = args.gsm8k_fewshot != "0"
    dataset = rb.load_dataset(args.dataset)
    indices = list(range(len(dataset)))[args.offset:args.offset + args.limit]

    print(
        f"[{args.model}/{args.dataset}] n={len(indices)} "
        f"gen={self_cfg.gen_length} block={self_cfg.block_length} "
        f"K={self_cfg.max_spec_tokens} "
        f"top1_threshold={top1_cfg.threshold} "
        f"suppress_eos={self_cfg.suppress_eos}/{top1_cfg.suppress_eos} "
        f"eos_policy={self_cfg.eos_policy}",
        flush=True,
    )

    exact = 0
    prefix_equal = 0
    agreement = both_correct = self_only = top1_only = 0
    self_forwards = top1_forwards = 0
    for n, index in enumerate(indices, 1):
        example = dataset[index]
        prompt = ev.build_prompt(
            args.dataset,
            example,
            gsm8k_fewshot=gsm8k_fewshot,
            dream_style=args.model.startswith("dream"),
            gsm8k_format=args.gsm8k_format,
            index=index,
        )
        prompt_text = ev.encode_prompt(
            tokenizer, prompt, args.model, add_bos=args.add_bos
        )
        ids = torch.tensor(
            tokenizer(prompt_text)["input_ids"], dtype=torch.long,
            device=args.device,
        ).unsqueeze(0)
        prompt_len = ids.shape[1]

        r_self = self_dec.generate(ids)
        r_top1 = top1_dec.generate(ids)
        a = r_self.sequences[0, prompt_len:].tolist()
        b = r_top1.sequences[0, prompt_len:].tolist()

        # Compare up to the first EOS in either sequence (padding after it is
        # still part of the decode, so also report the full-canvas match).
        full_match = a == b
        first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        if first_diff is None and len(a) != len(b):
            first_diff = min(len(a), len(b))
        eos = rb.EOS_IDS[args.model]
        cut = min(
            a.index(eos) if eos in a else len(a),
            b.index(eos) if eos in b else len(b),
        )
        answer_match = a[:cut] == b[:cut]
        exact += int(full_match)
        prefix_equal += int(answer_match)
        self_forwards += r_self.forwards
        top1_forwards += r_top1.forwards

        # Correctness of both decoders on the same task (the practical
        # question: do near-tie flips change the scored answer?).
        self_text = rb.mask_generated(
            tokenizer, r_self.sequences, prompt_len, eos
        )
        top_text = rb.mask_generated(
            tokenizer, r_top1.sequences, prompt_len, eos
        )
        if args.dataset in ("humaneval", "mbpp"):
            c_self, _, _ = ev.score_code(
                args.dataset, example, self_text, 10.0
            )
            c_top, _, _ = ev.score_code(
                args.dataset, example, top_text, 10.0
            )
        else:
            strict = (
                args.dataset == "gsm8k" and args.gsm8k_format == "lmeval"
            )
            c_self, _, _ = ev.score_answer(
                args.dataset, example, self_text, strict_match=strict
            )
            c_top, _, _ = ev.score_answer(
                args.dataset, example, top_text, strict_match=strict
            )
        agreement += int(bool(c_self) == bool(c_top))
        both_correct += int(bool(c_self) and bool(c_top))
        self_only += int(bool(c_self) and not bool(c_top))
        top1_only += int(bool(c_top) and not bool(c_self))

        print(
            f"  [{n}/{len(indices)}] idx={index} "
            f"exact={'yes' if full_match else 'NO'} "
            f"answer_prefix={'yes' if answer_match else 'NO'} "
            f"first_diff={first_diff} "
            f"correct={int(bool(c_self))}/{int(bool(c_top))} "
            f"forwards={r_self.forwards}/{r_top1.forwards} "
            f"tpf={r_self.tokens_per_forward:.2f}/{r_top1.tokens_per_forward:.2f}",
            flush=True,
        )
        if not full_match:
            lo = max(0, (first_diff or 0) - 5)
            hi = (first_diff or 0) + 15
            print(f"      top1 : {b[lo:hi]}", flush=True)
            print(f"      self : {a[lo:hi]}", flush=True)

    n = len(indices)
    print(
        f"\nexact sequences: {exact}/{n}  answer prefixes: {prefix_equal}/{n}  "
        f"correctness agreement: {agreement}/{n} "
        f"(both {both_correct}, self-only {self_only}, top1-only {top1_only})  "
        f"forwards (self/top1): {self_forwards}/{top1_forwards} "
        f"(x{top1_forwards / max(1, self_forwards):.2f} fewer)",
        flush=True,
    )


if __name__ == "__main__":
    main()
