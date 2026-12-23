# Fast-dLLM speculative decoding benchmark

## Dream-v0-Base-7B

| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |
|---|---|---:|---:|---:|---:|
| GSM8K | Vanilla | 9.0 | 512.0 | 62.5% | 1.0× |
| HumanEval | Vanilla | 16.8 | 512.0 | 62.5% | 1.0× |
| HumanEval | Fast-dLLM (DC) | 52.4 | 297.2 | 51.8% | 3.1× |

## Dream-v0-Instruct-7B

| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |
|---|---|---:|---:|---:|---:|
| GSM8K | Vanilla | 7.3 | 512.0 | 68.8% | 1.0× |
| GSM8K | Fast-dLLM (DC) | 49.2 | 283.1 | 77.2% | 6.7× |
| GSM8K | Ours (self-spec) | 24.1 | 208.3 | 79.1% | 3.3× |
| GSM8K | Ours (traj-spec) | 77.0 | 116.8 | 70.3% | 10.5× |
| GSM8K | Ours (chunk-spec, τ=0.95) | 85.2 | 72.4 | 72.9% | 11.7× |
| GSM8K | Ours (chunk-spec, τ=0.99) | 78.1 | 77.5 | 73.9% | 10.7× |
| GSM8K | Ours (chunk-spec, τ=0.95, floor=0.6) | 72.6 | 146.6 | 75.8% | 9.9× |
| GSM8K | Fast-dLLM (DC, thr=0.95) | 60.5 | 217.5 | 77.3% | 8.3× |
| GSM8K | Fast-dLLM (DC, top-1) | 28.9 | 512.0 | 77.0% | 4.0× |
| HumanEval | Vanilla | 16.9 | 512.0 | 62.5% | 1.0× |
| HumanEval | Fast-dLLM (DC) | 52.3 | 287.3 | 54.9% | 3.1× |
| HumanEval | Ours (self-spec) | 59.5 | 212.2 | 59.8% | 3.5× |
| HumanEval | Ours (traj-spec) | 72.0 | 165.5 | 48.8% | 4.3× |
| HumanEval | Ours (chunk-spec, τ=0.95) | 130.9 | 66.8 | 50.0% | 7.7× |
| HumanEval | Ours (chunk-spec, τ=0.99) | 116.3 | 73.6 | 48.8% | 6.9× |
| HumanEval | Ours (chunk-spec, τ=0.95, floor=0.6) | 100.5 | 127.2 | 54.9% | 5.9× |
| HumanEval | Fast-dLLM (DC, thr=0.95) | 86.1 | 168.1 | 54.9% | 5.1× |
| HumanEval | Fast-dLLM (DC, top-1) | 29.8 | 512.0 | 54.9% | 1.8× |
| MBPP | Fast-dLLM (DC) | 29.7 | 100.8 | 55.8% | — |
| MBPP | Ours (self-spec) | 12.3 | 209.5 | 51.8% | — |
| MBPP | Ours (traj-spec) | 38.9 | 77.2 | 52.4% | — |
| MBPP | Ours (chunk-spec, τ=0.95) | 44.4 | 39.5 | 50.2% | — |
| MBPP | Ours (chunk-spec, τ=0.99) | 44.2 | 40.1 | 51.0% | — |
| MBPP | Ours (chunk-spec, τ=0.95, floor=0.6) | 36.9 | 74.1 | 51.8% | — |
| MBPP | Fast-dLLM (DC, thr=0.95) | 25.5 | 97.7 | 53.6% | — |
| MBPP | Fast-dLLM (DC, top-1) | 5.5 | 512.0 | 53.4% | — |
| MATH | Fast-dLLM (DC) | 60.7 | 194.3 | 44.2% | — |
| MATH | Ours (self-spec) | 43.3 | 235.7 | 44.4% | — |
| MATH | Ours (traj-spec) | 70.1 | 156.7 | 44.4% | — |
| MATH | Ours (chunk-spec, τ=0.95) | 89.5 | 77.0 | 45.8% | — |
| MATH | Ours (chunk-spec, τ=0.99) | 86.5 | 79.0 | 46.0% | — |
| MATH | Ours (chunk-spec, τ=0.95, floor=0.6) | 75.4 | 139.3 | 46.4% | — |
| MATH | Fast-dLLM (DC, thr=0.95) | 55.2 | 215.7 | 45.4% | — |
| MATH | Fast-dLLM (DC, top-1) | 24.0 | 512.0 | 46.0% | — |

## Dream-v0-Instruct-7B — chunk-spec τ sweep

| Benchmark | τ | TPS↑ | Steps↓ | Acc.↑ | TPF |
|---|---|---:|---:|---:|---:|
| GSM8K | 0.95 | 85.2 | 72.4 | 72.9% | 7.54 |
| GSM8K | 0.99 | 78.1 | 77.5 | 73.9% | 6.93 |
| GSM8K | Δ (0.99−0.95) | -7.1 | +5.1 | +1.1pp | -0.61 |
| HumanEval | 0.95 | 130.9 | 66.8 | 50.0% | 9.10 |
| HumanEval | 0.99 | 116.3 | 73.6 | 48.8% | 7.71 |
| HumanEval | Δ (0.99−0.95) | -14.6 | +6.8 | -1.2pp | -1.38 |
| MBPP | 0.95 | 44.4 | 39.5 | 50.2% | 2.38 |
| MBPP | 0.99 | 44.2 | 40.1 | 51.0% | 2.36 |
| MBPP | Δ (0.99−0.95) | -0.2 | +0.6 | +0.8pp | -0.02 |
| MATH | 0.95 | 89.5 | 77.0 | 45.8% | 5.07 |
| MATH | 0.99 | 86.5 | 79.0 | 46.0% | 4.92 |
| MATH | Δ (0.99−0.95) | -3.1 | +2.0 | +0.2pp | -0.15 |

## Dream-v0-Instruct-7B — EOS-inclusive TPF/TPS (MBPP/MATH)

Every committed canvas position counts as a generated token, including EOS padding: `TPF = 512 / forwards`, `TPS = 512 / generation seconds`. Accuracy/Steps are unchanged; the old valid-token columns are kept for comparison.

| Dataset | Method | Acc.↑ | Steps↓ | TPF (valid) | TPF (EOS-incl.) | TPS (valid) | TPS (EOS-incl.) |
|---|---|---:|---:|---:|---:|---:|---:|
| MBPP | Ours (self-spec) | 51.8% | 209.5 | 0.49 | **2.47** | 12.3 | **61.0** |
| MBPP | Ours (traj-spec) | 52.4% | 77.2 | 1.47 | **8.00** | 38.9 | **162.3** |
| MBPP | Ours (chunk-spec, τ=0.95) | 50.2% | 39.5 | 2.38 | **14.45** | 44.4 | **220.0** |
| MBPP | Ours (chunk-spec, τ=0.95, floor=0.6) | 51.8% | 74.1 | 1.36 | **8.73** | 36.9 | **171.7** |
| MBPP | Fast-dLLM (DC, thr=0.95) | 53.6% | 97.7 | 0.81 | **6.42** | 25.5 | **144.2** |
| MBPP | Fast-dLLM (DC, top-1) | 53.4% | 512.0 | 0.18 | **1.00** | 5.5 | **31.1** |
| MATH | Ours (self-spec) | 44.4% | 235.7 | 1.81 | **2.22** | 43.3 | **55.1** |
| MATH | Ours (traj-spec) | 44.4% | 156.7 | 2.59 | **3.59** | 70.1 | **88.8** |
| MATH | Ours (chunk-spec, τ=0.95) | 45.8% | 77.0 | 5.07 | **7.16** | 89.5 | **117.2** |
| MATH | Ours (chunk-spec, τ=0.95, floor=0.6) | 46.4% | 139.3 | 2.92 | **4.13** | 75.4 | **97.0** |
| MATH | Fast-dLLM (DC, thr=0.95) | 45.4% | 215.7 | 1.85 | **2.60** | 55.2 | **71.3** |
| MATH | Fast-dLLM (DC, top-1) | 46.0% | 512.0 | 0.77 | **1.00** | 24.0 | **31.0** |

## LLaDA-8B-Instruct

| Benchmark | Method | TPS↑ | Steps↓ | Acc.↑ | Speedup |
|---|---|---:|---:|---:|---:|
| GSM8K | Fast-dLLM (DC) | 45.4 | 95.5 | 81.9% | — |
| HumanEval | Fast-dLLM (DC) | 56.0 | 177.7 | 45.7% | — |
| MBPP | Fast-dLLM (DC) | 49.1 | 135.6 | 38.0% | — |
| MATH | Fast-dLLM (DC) | 55.9 | 169.8 | 39.6% | — |
