# Fast-dLLM speculative decoding benchmark

> Archived snapshot. Old SGLang-style `self_spec` results were removed on
> 2026-11-09; `self_spec` now means SCSD v3 (`benchmarks/results/data.md`).

# LLaDA-8B-Instruct

| decoder | dataset | acc | correct/n | TPF | tok/s | gen s | e2e mean s |
|---|---|---:|---:|---:|---:|---:|---:|
| native | HumanEval-164 | 12.50% | 5/40 | 9.92 | 246.16 | 1.11 | 1.11 |
| native | GSM8K-1319 | 15.00% | 6/40 | 6.86 | 151.92 | 1.71 | 1.71 |
| native | MBPP-500 | 5.00% | 2/40 | 7.35 | 188.31 | 1.39 | 1.39 |
| native | MATH-500 | 20.00% | 8/40 | 6.75 | 178.18 | 1.47 | 1.47 |

| decoder | micro acc | macro acc | mean TPF | mean tok/s |
|---|---:|---:|---:|---:|
| native | 13.12% | 13.12% | 7.72 | 191.14 |

# Dream-v0-Instruct-7B

| decoder | dataset | acc | correct/n | TPF | tok/s | gen s | e2e mean s |
|---|---|---:|---:|---:|---:|---:|---:|
| native | HumanEval-164 | 0.00% | 0/40 | 2.63 | 105.59 | 2.58 | 2.58 |
| native | GSM8K-1319 | 0.00% | 0/40 | 2.95 | 117.77 | 2.30 | 2.30 |
| native | MBPP-500 | 0.00% | 0/40 | 2.16 | 86.98 | 3.23 | 3.24 |
| native | MATH-500 | 0.00% | 0/40 | 2.68 | 107.76 | 2.53 | 2.53 |

| decoder | micro acc | macro acc | mean TPF | mean tok/s |
|---|---:|---:|---:|---:|
| native | 0.00% | 0.00% | 2.61 | 104.53 |
