# Fast-dLLM speculative decoding benchmark

> Archived snapshot. Old SGLang-style `self_spec` results were removed on
> 2026-11-09; `self_spec` now means SCSD v3 (`benchmarks/results/data.md`).

## Dream-v0-Instruct-7B

| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |
|---|---|---:|---:|---:|---:|
| GSM8K | Vanilla | 1.5 | 512.0 | 100.0% | 1.0× |
| GSM8K | Fast-dLLM (DC) | 28.4 | 69.2 | 75.0% | 19.4× |
| GSM8K | Ours (self-spec) | 26.9 | 39.5 | 75.0% | 18.3× |
| GSM8K | Ours (traj-spec) | 31.1 | 34.5 | 75.0% | 21.2× |
| HumanEval | Fast-dLLM (DC) | 21.6 | 68.8 | 62.5% | — |

## Dream-v0-Instruct-7B — detail

| decoder | dataset | acc | correct/n | TPF | Steps | tok/s | gen s | e2e mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | GSM8K-1319 | 100.00% | 2/2 | 0.13 | 512.0 | 1.47 | 46.61 | 46.62 |
| Fast-dLLM (DC) | GSM8K-1319 | 75.00% | 30/40 | 1.32 | 69.2 | 28.42 | 3.17 | 3.17 |
| Fast-dLLM (DC) | HumanEval-164 | 62.50% | 25/40 | 0.81 | 68.8 | 21.64 | 2.62 | 2.62 |
| Ours (self-spec) | GSM8K-1319 | 75.00% | 3/4 | 1.74 | 39.5 | 26.89 | 2.64 | 2.65 |
| Ours (traj-spec) | GSM8K-1319 | 75.00% | 3/4 | 1.85 | 34.5 | 31.10 | 2.06 | 2.06 |

| decoder | micro acc | macro acc | mean TPF | mean Steps | mean tok/s |
|---|---:|---:|---:|---:|---:|
| Vanilla | 100.00% | 100.00% | 0.13 | 512.0 | 1.47 |
| Fast-dLLM (DC) | 68.75% | 68.75% | 1.07 | 69.0 | 25.03 |
| Ours (self-spec) | 75.00% | 75.00% | 1.74 | 39.5 | 26.89 |
| Ours (traj-spec) | 75.00% | 75.00% | 1.85 | 34.5 | 31.10 |

## LLaDA-8B-Instruct

| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |
|---|---|---:|---:|---:|---:|
| GSM8K | Vanilla | 2.0 | 512.0 | 100.0% | 1.0× |
| GSM8K | Fast-dLLM (DC) | 43.5 | 103.5 | 80.0% | 21.8× |
| GSM8K | Ours (self-spec) | 29.3 | 51.0 | 75.0% | 14.7× |
| GSM8K | Ours (traj-spec) | 34.9 | 48.0 | 75.0% | 17.5× |
| HumanEval | Fast-dLLM (DC) | 53.9 | 162.4 | 56.8% | — |

## LLaDA-8B-Instruct — detail

| decoder | dataset | acc | correct/n | TPF | Steps | tok/s | gen s | e2e mean s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Vanilla | GSM8K-1319 | 100.00% | 1/1 | 0.22 | 512.0 | 1.99 | 56.64 | 57.11 |
| Fast-dLLM (DC) | GSM8K-1319 | 80.00% | 32/40 | 2.47 | 103.5 | 43.49 | 5.79 | 5.79 |
| Fast-dLLM (DC) | HumanEval-164 | 56.76% | 21/37 | 2.58 | 162.4 | 53.95 | 7.70 | 7.70 |
| Ours (self-spec) | GSM8K-1319 | 75.00% | 3/4 | 2.67 | 51.0 | 29.28 | 4.68 | 4.68 |
| Ours (traj-spec) | GSM8K-1319 | 75.00% | 3/4 | 2.57 | 48.0 | 34.91 | 3.51 | 3.51 |

| decoder | micro acc | macro acc | mean TPF | mean Steps | mean tok/s |
|---|---:|---:|---:|---:|---:|
| Vanilla | 100.00% | 100.00% | 0.22 | 512.0 | 1.99 |
| Fast-dLLM (DC) | 68.83% | 68.38% | 2.53 | 133.0 | 48.72 |
| Ours (self-spec) | 75.00% | 75.00% | 2.67 | 51.0 | 29.28 |
| Ours (traj-spec) | 75.00% | 75.00% | 2.57 | 48.0 | 34.91 |
