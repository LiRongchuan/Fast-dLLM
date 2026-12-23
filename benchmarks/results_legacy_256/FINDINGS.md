# 评测结果（官方配置，2026-11-04）

> Archived snapshot. Old SGLang-style `self_spec` results were removed on
> 2026-11-09; `self_spec` now means SCSD v3 (`benchmarks/results/data.md`).

所有配置统一为 Fast-dLLM 官方评测 profile：

* `gen_length/max_new_tokens=256`、`block_length=32`、`steps=8`
* GSM8K 5-shot（lm-eval `gsm8k_cot` 格式）
* LLaDA 原生：`threshold=0.9` + KV cache（`eval_llada.py` 配置）
* Dream 原生：`alg=confidence_threshold, threshold=0.9` + KV cache（`eval.py` 配置）

每个数据集取前 40 题。完整明细见 `report.md` 与各 cell 的
`samples.jsonl` / `metrics.json`。

## 已完成结果

### LLaDA-8B-Instruct（native）

| dataset | correct/n | acc | TPF | tok/s | e2e mean |
|---|---:|---:|---:|---:|---:|
| HumanEval | 5/40 | 12.50% | 9.92 | 246 | 1.11 s |
| GSM8K | 6/40 | 15.00% | 6.86 | 152 | 1.71 s |
| MBPP | 2/40 | 5.00% | 7.35 | 188 | 1.39 s |
| MATH | 8/40 | 20.00% | 6.75 | 178 | 1.47 s |
| **micro** | **21/160** | **13.12%** | **7.72** | **191** | — |

### Dream-v0-Instruct-7B（native）

| dataset | correct/n | acc | TPF | tok/s | e2e mean |
|---|---:|---:|---:|---:|---:|
| HumanEval | 0/40 | 0.00% | 2.63 | 106 | 2.58 s |
| GSM8K | 0/40 | 0.00% | 2.95 | 118 | 2.30 s |
| MBPP | 0/40 | 0.00% | 2.16 | 87 | 3.24 s |
| MATH | 0/40 | 0.00% | 2.68 | 108 | 2.53 s |
| **micro** | **0/160** | **0.00%** | **2.61** | **105** | — |

## 说明

1. **运行被停止**：本次只完成了两个模型的 `native` cell；
   `self-spec` / `traj-spec` 的官方配置 cell 尚未跑完，因此 `results/` 中
   只保留 native 结果。配置文件已全部改为官方 profile，重新运行即可：

   ```bash
   BENCH_LIMIT=40 bash benchmarks/scripts/run_all.sh both
   ```

2. **Dream 精度为 0 是环境问题**：本机 `transformers==4.57.1`（仓库要求
   4.49.0）。使用未修改的 HF `AutoModel.diffusion_generate` +
   `alg=confidence_threshold, threshold=0.9` 在本机同样只输出
   EOS/短垃圾；LLaDA 不受影响。Dream 的 TPF/TPS 数据仍然有效。

3. **40 题子集**：精度置信区间较宽；全量运行去掉 `BENCH_LIMIT` 即可。

4. **KV cache**：LLaDA 使用 Fast-dLLM 原生 block-prefix cache；Dream 使用
   `cache_mode: prefix`（缓存 prompt + 已提交 block，避免冻结含未来 mask 的
   prefix 破坏双向注意力）。

## 复现

```bash
# 本表（每数据集 40 题）
BENCH_LIMIT=40 bash benchmarks/scripts/run_all.sh both

# 全量
bash benchmarks/scripts/run_all.sh both

python benchmarks/summarize.py benchmarks/results --md benchmarks/results/report.md
```
