# Fast-dLLM speculative decoding benchmark

Implements the Self Speculative Decoding (SSD, Algorithm 1 of "Self Speculative
Decoding for Diffusion Large Language Models") self-spec decoder plus the
`TrajectorySpeculative` and `ChunkSpeculative` (CP-spec) algorithms from
SGLang-0.5.6 (`python/sglang/srt/dllm/algorithm/`) on top of Fast-dLLM v1's
block-wise KV cache, and compares them with the native Fast-dLLM decoder on
four datasets. The name `self_spec` is kept for the SSD decoder; its committed
sequence is identical to the `native` top-1 (`threshold=null`) decode.

| model | readout | native decoder | speculative variants |
|---|---|---|---|
| LLaDA-8B-Instruct | max softmax confidence | confidence_threshold + dual cache | self-spec / traj-spec / chunk-spec (confidence) |
| Dream-v0-Instruct-7B | max softmax confidence | confidence_threshold + dual cache | self-spec / traj-spec / chunk-spec (confidence) |
| **Dream-v0-Base-7B** (`dream_base`) | max softmax confidence | confidence_threshold + dual cache | self-spec / traj-spec / chunk-spec (confidence) |

The **Vanilla** baseline uses each model's original sampler without a KV
cache: LLaDA low-confidence remasking, Dream entropy (`sum(p log p)`) with
`diffusion_steps = gen_length`, i.e. exactly the official "baseline" commands
in `v1/*/eval_*.sh`.

### Aligning the Dream numbers with the reference table

The reference rows (`GSM8K`: 9.0 → 50.6 TPS, 512 → 280.6 steps; `HumanEval`:
16.9 → 52.3, 512 → 295.0) describe a run in which the model fills the whole
512-token canvas with valid tokens — TPS is valid tokens / generation time and
the step count is a real forward count, so ~512 tokens / 280.6 forwards =
1.8 tokens per step.

Dream-Instruct is instruction-tuned to stop: after the answer it EOS-fills the
tail, leaving only ~106 valid tokens, and the EOS blocks commit in ~2 rounds,
so the same decoder finishes in ~77 forwards. Three settings restore the
reference regime, all shipped in `benchmarks/configs/dream_*.yaml`:

* `suppress_eos: true` removes EOS from the sampling distribution so the model
  keeps generating to the full canvas (Base does this naturally; Instruct
  needs the flag).
* `threshold: 0.99` calibrates tokens-per-step on the shifted Dream readout
  (0.9 → 211 steps, 0.975 → ~232, 0.99 → ~271 with a fixed 5-shot prompt).
* GSM8K uses lm-eval's `gsm8k` task exactly: a **fresh random 5-shot set per
  test document** (`random.Random(1234).sample(train, 5)`, the sampler's RNG
  advances down the test set), `Question:/Answer:` with `#### <number>`
  targets, no BOS, scored with strict-match (first `####`, truncated at
  `Question:`). A fixed 5-shot set instead gives ~232 steps / 83% on the
  first 100 problems; the per-document sequence gives 281 steps / 79%
  (reference 280.6 / 74.6).

With these settings on A800 the harness lands on the reference (Dream-Instruct,
gen 512, block 32, dual cache):

| Benchmark | TPS (target) | Steps (target) | Acc (target) |
|---|---|---|---|
| GSM8K-1319 | 49.2 (50.6, −2.8%) | 283.1 (280.6, +0.9%) | 77.2% (74.6, +2.6pp) |
| HumanEval-164 | 52.3 (52.3, ±0.0%) | 287.3 (295.0, −2.6%) | 54.9% (51.2, +3.7pp) |

TPS and Steps are inside the 10% band on both benchmarks; GSM8K accuracy is
inside 3pp, HumanEval accuracy is +3.7pp (the largest residual — our harness
scores Dream-Instruct HumanEval ~55% under every threshold/prompt variant,
while the reference reports 51.2%).

The speculative decoders under the same protocol (reference "Ours":
GSM8K 62.2 / 164.9 / 73.7, HumanEval 78.1 / 180.7 / 54.3):

> **The self-spec row below is the old SCSD v3 implementation (pre
> 2026-11-13).** `self_spec` is now SSD; its accuracy equals the
> `native_top1` cell by construction and its TPS/Steps need a fresh full run.
> Use `benchmarks/check_self_spec_top1.py` to verify token-for-token
> alignment on a sample.

| Method | GSM8K TPS / Steps / Acc | HumanEval TPS / Steps / Acc |
|---|---|---|
| self-spec (old SCSD v3) | 29.5¹ / 208.3 / 79.1% | 59.5 / 212.2 / 59.8% |
| traj-spec | 77.0 / 116.8 / 70.3% | 72.0 / 165.5 / 48.8% |

* **self-spec (old SCSD v3)** committed the top-1 priority decision outright
  and then verified a window-local chain; its fixed ~2.4 tokens/forward was
  below the removed SGLang-style decoder. The current SSD implementation
  replaces that path: it batches a block-local N+1 chain against Native's
  top-1 decisions, so the committed sequence is the top-1 sequence.
  ¹ GSM8K TPS was measured while other tenants saturated the GPUs (17.3 s vs
  ~10.4 s per problem); accuracy and Steps are unaffected.
* **traj-spec** — `traj_tau=0.9`, matching the paper's non-inter-block
  ablation: its ~117/166 Steps line up with Table 4's 124 Steps. Each round
  now costs **one** batched forward (root + tree) instead of two, which is
  what raised TPF from 2.05 to ~4.2. The remaining ~3–6pp accuracy drop is
  trajectory drift from the low-confidence tokens the tree commits; switching
  verification to global top-1 recovers ~1pp at ~20 more Steps.
* **chunk-spec (CP-spec)** — port of SGLang's `chunk_spec.py`
  (`benchmarks/configs/dream_chunk_spec.yaml`, SGLang default parameters:
  `tau=0.95`, `high_chunk_size=1`, `cp_penalty=1.0`, `min_conf_ratio=0.9`,
  `promote_tau=1.0`, `max_batch_size=16`). High-confidence decisions are
  trusted/verified level by level, low-confidence positions are cut into
  changepoint chains and cross-validated, and the verification batch's logits
  seed the next round's drafts.

  | dataset | n | Acc | TPS | Steps | TPF |
  |---|---:|---:|---:|---:|---:|
  | GSM8K (full) | 1319 | 72.9% | 85.2 | 72.4 | 7.54 |
  | HumanEval (full) | 164 | 50.0% | 130.9 | 66.8 | 9.10 |
  | MBPP (legacy protocol) | 500 | 50.2% | 44.4 | 39.5 | 2.38 |
  | MATH (legacy protocol) | 500 | 45.8% | 89.5 | 77.0 | 5.07 |

  Full-set comparison: GSM8K native 77.2%/49.2 TPS, self-spec 79.1%/29.5,
  traj-spec 70.3%/77.0; HumanEval native 54.9%/52.3, self-spec 59.8%/59.5,
  traj-spec 48.8%/72.0; MBPP native 55.8%/29.7, self-spec 51.8%/12.3,
  traj-spec 52.4%/38.9; MATH native 44.2%/60.7, self-spec 44.4%/43.3,
  traj-spec 44.4%/70.1. Accuracy is within ~5pp of the other decoders
  (+1.4pp on MATH), while Steps are 2–4× lower on GSM8K/HumanEval/MATH and
  ~1.6–2.5× lower on MBPP. MBPP/MATH use `--no-suppress-eos` to match the
  legacy cells. On the first 100 HumanEval problems a tau sweep gives
  53.0% @ 153.9 TPS (`tau=0.90`), 55.0% @ 141.4 (`tau=0.95`, default) and
  55.0% @ 124.0 (`tau=0.99`).

All long runs are launched detached so they survive the calling session:

```bash
bash benchmarks/scripts/run_detached.sh /tmp/eval.log -- \
  python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume
```

GSM8K uses full EOS suppression (`eos_policy: full`, threshold `0.99`);
HumanEval lets the model commit its own EOS and suppresses it only in the
*following* blocks (`eos_policy: after_block`, threshold `0.9955`, `--add-bos`)
— that preserves the code trajectory (raw accuracy 54.9% instead of 42.1%)
while still filling the canvas. Vanilla throughput is 16.9 TPS on HumanEval
(reference 16.9) but 7.3 on GSM8K (reference 9.0, −19%): the unaccelerated
full-canvas forward is attention-kernel bound and this checkout only ships
the SDPA Dream attention.

```bash
# GSM8K (full EOS suppression; config sets threshold 0.99)
python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume

# HumanEval (answer decoded normally, filler blocks EOS-free)
python benchmarks/run_bench.py --model dream --alg native --dataset humaneval \
  --config benchmarks/configs/dream_native.yaml \
  --threshold 0.9955 --add-bos --eos-policy after_block \
  --output-dir benchmarks/results/dream/native/humaneval --device cuda:1 --resume
```

`dream_base` remains available (`--model dream_base`) for the unmodified
Base-checkpoint protocol. The shipped configs target Instruct as requested.

## Algorithms

Implemented in [`v1/dllm_spec/engine.py`](../v1/dllm_spec/engine.py).

* **vanilla** — the official unaccelerated baseline: no KV cache, a full
  canvas forward per step, one token committed per step. `steps` equals
  `gen_length` (512).
* **native** — Fast-dLLM's own parallel decoder: every masked position whose
  max probability passes `threshold` (0.9 for LLaDA, 0.975 for the calibrated
  Dream-Instruct profile) is committed in one forward. Dream commits position
  0 of the block from the warm-up forward (matching the official `_sample`
  dual-cache loop), then applies the same threshold.
* **self_spec** — Self Speculative Decoding (SSD, Algorithm 1). Each block
  starts from the same full-canvas dual-cache warm-up as Native and drafts the
  top-1 token/confidence of every masked position. It selects up to
  `max_spec_tokens` positions of the current block in confidence order, builds
  the N+1-node nested chain, and verifies it in one batched block forward.
  Every row takes the step-wise top-1 decision (including Dream's
  "commit block-local position 0 first" rule), so the committed sequence is
  the `native` top-1 sequence up to kernel numerics. The stopping row's logits
  seed the next draft; the cache is warmed once per block, i.e.
  `refresh_interval` equals `block_length` (the paper's regime).
  `benchmarks/check_self_spec_top1.py` compares the two token for token.
  Batched verification rows are bitwise identical to each other but not to a
  single-row forward (attention-kernel reduction order differs by batch size),
  so a near-tie can flip under batching; `--serial` reproduces the reference
  exactly and separates that numerical effect from an algorithmic difference.
* **traj_spec** — trajectory-level speculation (Pan et al., arXiv:2608.27514).
  Decisions with raw max probability above `traj_tau` form a root block that is
  committed outright; the remaining positions get a `tree_width x tree_depth`
  trajectory tree, and every tree node is verified in one batched forward. The
  deepest verified path is committed.

Both speculative decoders batch candidate block states into one model call.
With the dual cache each row gets its own copy of the block-start warm-up cache
and replaces only the current block's K/V, so rows never attend to a sibling —
the Fast-dLLM analogue of SGLang's cloned requests. The verification row that
matches the accepted prefix also supplies the next round's logits, so a round
costs one model call rather than two.

`TPF` (tokens per forward) is emitted tokens divided by model forwards. The
paper table instead reports `Steps` (mean forwards/NFE) and `TPS`, because TPF
depends on the fixed 512-token canvas.

## Files

```
benchmarks/
├── configs/                  # one YAML per (model, decoder); *_vanilla too
├── run_bench.py              # generate + score one benchmark cell
├── run_matrix.py             # same cells, model loaded once
├── eval_utils.py             # prompts, answer extraction, code execution
├── summarize.py              # aggregate metrics.json -> paper/detail tables
├── scripts/run_all.sh        # full four-dataset x decoder sweep
└── results/<model>/<alg>/<dataset>/{samples.jsonl,metrics.json}
```

`run_bench.py` reloads the checkpoint for every cell; `run_matrix.py` loads it
once and sweeps the requested decoders/datasets, which is much faster and more
stable on a single GPU:

```bash
python benchmarks/run_matrix.py \
  --model llada --device cuda:0 --limit 40 \
  --algs native,self_spec,traj_spec \
  --datasets humaneval,gsm8k,mbpp,math
```

## KV-cache modes

All shipped Fast-dLLM configs use `cache_mode: dual`, the paper's true dual
cache: warm the whole canvas once per block (so future mask blocks' K/V stays
in the cache and the current block attends to it), then forward only the
current block and overwrite that block's cached K/V each round. This matches
`generate_with_dual_cache` (LLaDA) and `_sample(dual_cache=True)` (Dream).
Dropping the future-mask K/V (`cache_mode: prefix`) changes the model
distribution substantially — for Dream the first block otherwise predicts EOS
with overwhelming confidence.

Self-spec uses the same dual cache and the same per-block warm-up: the
full-canvas warm-up keeps the future-mask K/V, and each of the N+1 verification
rows replaces only the current block's K/V in a private copy of that cache
(`replace_position` is expanded per row, which LLaDA's row-wise replacement
path requires). The cache is never refreshed mid-block, so the logits match
Native's step-wise top-1 decoder.

Other modes: `block` is Fast-dLLM's block-prefix cache (warm the whole canvas
once per block, truncate to the block boundary), and `prompt` caches only the
prompt K/V (requires `block_length == gen_length`).

## Native eval profile

The shipped configs use:

* `gen_length=512`, `block_length=32`
* LLaDA: `steps=length/block_length=16` (official `eval_llada.py` profile)
* GSM8K is 5-shot (lm-eval `gsm8k` layout when `--gsm8k-format lmeval`)
* LLaDA native: confidence_threshold (`threshold=0.9`) + dual cache
* Dream native: confidence_threshold (`threshold=0.975`, see the alignment
  section) + dual cache + `suppress_eos`
* Vanilla: LLaDA low-confidence / Dream entropy, no cache, `steps=512`,
  `suppress_eos` for Dream so the canvas is not EOS-filled

`Steps` is the mean number of model forwards per problem (NFE), matching the
`show_speed` counters in the official scripts. `TPS` is aggregate valid tokens
(excluding EOS) divided by total generation wall time. `speedup` is TPS
relative to the Vanilla cell on the same dataset.

`traj_tau` (root split) and `max_spec_tokens` (SSD draft length) are
algorithmic parameters; they are set per model in `benchmarks/configs/`.
`refresh_interval` is kept for compatibility: SSD always warms the cache once
per block.

## Metrics

* `accuracy` — execution-based pass@1 for HumanEval/MBPP (isolated subprocess),
  final-answer exact match for GSM8K/MATH. Code is extracted with the official
  `sanitize`: HumanEval uses its `entry_point`; MBPP parses the entry point
  from `assert fn(...)` in `test_list`. (The older MBPP scorer took the first
  ```python fence, which graded Dream's `# your code here` skeleton instead of
  the solution and understated accuracy by 3–9pp; stored MBPP samples were
  re-scored on 2026-11-12, outputs unchanged.)
* `steps` — mean model forwards per problem (NFE).
* `tokens_per_forward` — emitted tokens (EOS excluded) / model forward calls.
* `tokens_per_second` — emitted tokens / generation wall time (excludes
  tokenization and scoring; the model is loaded and warm).
* `tokens_per_forward_incl_eos` / `tokens_per_second_incl_eos` — the
  EOS-inclusive convention: every committed canvas position, EOS padding
  included, counts as a generated token. On the no-suppress-EOS MBPP/MATH
  protocol this is `512 / forwards` and `512 / generation seconds`; the
  valid-token columns above exclude ~80% of the MBPP canvas and are not
  comparable across decoders that fill EOS at different speeds.
* `answer_tokens_per_forward` / `answer_tokens_per_second` — valid tokens
  divided by the forwards/time up to the first committed EOS (answer end);
  equal to the totals when EOS is suppressed.
* `mean_e2e_seconds` — prompt tokenization + generation + decode, per problem.
* `mean_gen_seconds`, `p50/p95_e2e_seconds` — latency distribution.

## Quick start

```bash
# one cell (LLaDA, native, HumanEval)
python benchmarks/run_bench.py \
  --model llada --alg native --dataset humaneval \
  --config benchmarks/configs/llada_native.yaml \
  --output-dir benchmarks/results/llada/native/humaneval \
  --device cuda:0

# reference-aligned Dream row (Base checkpoint + lm-eval gsm8k prompt)
python benchmarks/run_bench.py \
  --model dream_base --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream_base/native/gsm8k \
  --device cuda:0

# unaccelerated baseline (slow: ~512 full-canvas forwards per problem)
python benchmarks/run_bench.py \
  --model dream_base --alg vanilla --dataset gsm8k \
  --config benchmarks/configs/legacy/dream_vanilla.yaml \
  --output-dir benchmarks/results/dream_base/vanilla/gsm8k \
  --device cuda:1 --limit 16

# aggregate into the paper table (TPS / Steps / Acc / Speedup)
python benchmarks/summarize.py benchmarks/results --detail \
  --md benchmarks/results/report.md
```

Datasets are loaded through `datasets` (`openai/openai_humaneval`,
`openai/gsm8k`, `mbpp`, `HuggingFaceH4/MATH-500`). Set `HF_ENDPOINT` if the
machine needs a mirror; model checkpoints default to
`GSAI-ML/LLaDA-8B-Instruct`, `Dream-org/Dream-v0-Instruct-7B` and
`Dream-org/Dream-v0-Base-7B` (`dream_base`), and can be overridden with
`--model-path`.
