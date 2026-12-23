# MBPP/MATH — EOS-inclusive TPF/TPS

> Dream-v0-Instruct-7B, full sets (MBPP-500, MATH-500), legacy no-suppress-EOS protocol.

Definition: every committed canvas position counts as a token, **including EOS padding**.
All runs fill the 512-token canvas, so tokens = 512 per problem.
`TPF = mean over problems of (512 / forwards)` and `TPS = Σ512 / Σgen_seconds`;
accuracy and Steps are unchanged (the generated sequences are identical).
These numbers were recomputed from the stored full-sample runs; no model re-run was needed.

| Dataset | Method | Acc | Steps | TPF (valid) | **TPF (EOS-incl.)** | TPS (valid) | **TPS (EOS-incl.)** |
|---|---|---:|---:|---:|---:|---:|---:|
| MBPP | Ours (self-spec) | 51.8% | 209.5 | 0.49 | **2.47** | 12.3 | **61.0** |
| MBPP | Ours (traj-spec) | 52.4% | 77.2 | 1.47 | **8.00** | 38.9 | **162.3** |
| MBPP | Fast-dLLM (DC, thr=0.95) | 53.6% | 97.7 | 0.81 | **6.42** | 25.5 | **144.2** |
| MBPP | Fast-dLLM (DC, top-1) | 53.4% | 512.0 | 0.18 | **1.00** | 5.5 | **31.1** |
| MBPP | Ours (chunk-spec, τ=0.95) | 50.2% | 39.5 | 2.38 | **14.45** | 44.4 | **220.0** |
| MBPP | Ours (chunk-spec, τ=0.95, floor=0.6) | 51.8% | 74.1 | 1.36 | **8.73** | 36.9 | **171.7** |
| MATH | Ours (self-spec) | 44.4% | 235.7 | 1.81 | **2.22** | 43.3 | **55.1** |
| MATH | Ours (traj-spec) | 44.4% | 156.7 | 2.59 | **3.59** | 70.3 | **88.8** |
| MATH | Fast-dLLM (DC, thr=0.95) | 45.4% | 215.7 | 1.85 | **2.60** | 55.2 | **71.3** |
| MATH | Fast-dLLM (DC, top-1) | 46.0% | 512.0 | 0.77 | **1.00** | 24.0 | **31.0** |
| MATH | Ours (chunk-spec, τ=0.95) | 45.8% | 77.0 | 5.07 | **7.16** | 89.5 | **117.2** |
| MATH | Ours (chunk-spec, τ=0.95, floor=0.6) | 46.4% | 139.3 | 2.92 | **4.13** | 75.4 | **97.0** |
