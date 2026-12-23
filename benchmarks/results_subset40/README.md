# Benchmark results

> Archived snapshot. The old SGLang-style `self_spec` results referenced by
> this directory were removed on 2026-11-09; `self_spec` now means SCSD v3
> (see `benchmarks/results/data.md`).

Generated on 2 x A800-80GB. Each dataset directory contains
`samples.jsonl` (per-problem outputs, correctness, `forwards`, timings) and
`metrics.json` (aggregates). `report.md` is produced by

```bash
python benchmarks/summarize.py benchmarks/results --detail \
  --md benchmarks/results/report.md
```

## Run configuration (official Fast-dLLM eval profile)

| item | value |
|---|---|
| generation | `gen_length=512`, `block_length=32` |
| few-shot | GSM8K 5-shot (lm-eval `gsm8k_cot` layout) |
| LLaDA native | `confidence_threshold`, `threshold=0.9`, dual cache |
| Dream native | `confidence_threshold`, `threshold=0.9`, dual cache |
| speculative | self-spec (K=4, `spec_chunk=1`) / traj-spec (τ=0.5, 2×2 tree) on the same readout |
| Vanilla | LLaDA low-confidence / Dream entropy, no KV cache, `steps=512` |
| metrics | accuracy, `Steps` (mean forwards/NFE), TPS (non-EOS tokens / generation time), Speedup vs Vanilla |

## Caveats

1. **Subsampled accuracy.** The checked-in cells use the first 40 problems of
   each split. HumanEval is ordered roughly easy-to-hard, so its first 40 are
   easier than the full 164; run without `--limit` for accuracy claims.
2. **Dual cache semantics.** `cache_mode: dual` is the official dual cache:
   a full-canvas warmup per block keeps future-mask K/V in the cache, and each
   refinement round replaces only the current block's K/V. The earlier
   `prefix`-style approximation is *not* equivalent: for Dream it makes the
   first block predict EOS with high confidence and yields empty outputs.
3. **Dream mask id.** Dream uses mask token `151666` (LLaDA uses `126336`).
   Hard-coding LLaDA's id leaves Dream's canvas un-masked; the harness now
   sets it per model.
4. **Environment.** `transformers==4.57.1` is installed while
   `v1/requirements.txt` pins `4.49.0`. Both official generators work under
   4.57.1; the earlier "Dream emits only EOS" failure was caused by the mask-id
   and cache bugs above, not by the transformers version.
