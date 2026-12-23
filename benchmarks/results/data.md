# Fast-dLLM 评测结果汇总

> 数据来源：`benchmarks/results/<model>/<alg>/<dataset>/metrics.json`（`legacy/` 与
> `*_legacy/` 归档目录不计入）；chunk-spec 的 HumanEval 子集/tau 扫描见
> `benchmarks/results/dream/chunk_spec/humaneval_subset100_tau{0.90,0.95,0.99}/`。
> 指标口径：
>
> * **Acc**：准确率。GSM8K 用 lm-eval strict-match；HumanEval 用官方
>   `postprocess_code.py` + sanitize；MBPP 用同一 `sanitize`（entry point 从
>   `test_list` 的 `assert fn(...)` 解析）；MATH 用答案严格匹配。
> * **TPS**：聚合口径 `Σ有效 token / Σ生成时间`（排除 EOS），单位 token/s。
> * **Steps**：每题平均 forward 次数（NFE）。
> * **TPF**：tokens per forward；**n** 为样本数。
> * 主表每格为 **Acc / TPS / Steps**。

## 1. Dream-v0-Instruct-7B

### 1.1 主表（Acc / TPS / Steps）

| Dataset | Vanilla | Fast-dLLM (DC) | self-spec | traj-spec | chunk-spec |
|---|---:|---:|---:|---:|---:|
| GSM8K | 68.8% / 7.3 / 512.0 ¹ | 77.2% / 49.2 / 283.1 | 79.1% / 29.5 ⁴ / 208.3 | 70.3% / 77.0 / 116.8 | 72.9% / 85.2 / 72.4 |
| HumanEval | 62.5% / 16.9 / 512.0 ¹ | 54.9% / 52.3 / 287.3 | 59.8% / 59.5 / 212.2 | 48.8% / 72.0 / 165.5 | 50.0% / 130.9 / 66.8 |
| MBPP | — | 55.8% / 29.7 / 100.8 ³ ⁵ | 51.8% / 12.3 / 209.5 ³ ⁵ | 52.4% / 38.9 / 77.2 ³ ⁵ | 50.2% / 44.4 / 39.5 ³ ⁵ |
| MATH | — | 44.2% / 60.7 / 194.3 ³ | 44.4% / 43.3 / 235.7 ³ | 44.4% / 70.1 / 156.7 ³ | 45.8% / 89.5 / 77.0 ³ |

¹ Vanilla 仅跑 16 题（GSM8K/HumanEval），只用于 TPS/Steps 标定，不代表精度。  
³ MBPP/MATH 仍使用旧的 `gsm8k_cot` 自定义 prompt 协议，不能与 GSM8K/HumanEval 直接混比。  
⁴ self-spec 已替换为 SCSD v3；GSM8K 的 TPS 受评测期间同机其他租户占卡影响（单题 17.3s vs 正常 ~10.4s），Acc/Steps 不受影响。  
⁵ 2026-11-12 MBPP 重新评分：旧实现取第一个 ```python 块，而 Dream 经常先输出
`def f(...): # your code here` 骨架、再输出完整解，骨架无法编译直接判错
（native 80/500）。现改为官方 `sanitize`（entry point 从 `test_list` 解析）
对已存 samples 重打分，未重跑模型；Dream Acc 提升 3–9pp、LLaDA 37.2→38.0%，
TPS/Steps/TPF 不变。旧结果备份在 `benchmarks/results_backup_mbpp_rescore/`。

### 1.2 明细表

| Dataset | Method | n | correct/n | Acc | TPS | Steps | TPF | mean gen s |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | Vanilla | 16 | 11/16 | 68.8% | 7.3 | 512.0 | 1.00 | 70.13 |
| GSM8K | Fast-dLLM (DC) | 1319 | 1018/1319 | 77.2% | 49.2 | 283.1 | 1.91 | 10.41 |
| GSM8K | self-spec (SCSD) | 1319 | 1043/1319 | 79.1% | 29.5 | 208.3 | 2.47 | 17.33 |
| GSM8K | traj-spec | 1319 | 927/1319 | 70.3% | 77.0 | 116.8 | 4.68 | 6.65 |
| GSM8K | chunk-spec | 1319 | 961/1319 | 72.9% | 85.2 | 72.4 | 7.54 | 6.01 |
| HumanEval | Vanilla | 16 | 10/16 | 62.5% | 16.9 | 512.0 | 1.00 | 30.30 |
| HumanEval | Fast-dLLM (DC) | 164 | 90/164 | 54.9% | 52.3 | 287.3 | 1.99 | 9.50 |
| HumanEval | self-spec (SCSD) | 164 | 98/164 | 59.8% | 59.5 | 212.2 | 2.42 | 8.58 |
| HumanEval | traj-spec | 164 | 80/164 | 48.8% | 72.0 | 165.5 | 4.14 | 6.91 |
| HumanEval | chunk-spec | 164 | 82/164 | 50.0% | 130.9 | 66.8 | 9.10 | 3.79 |
| MBPP ³ ⁵ | Fast-dLLM (DC) | 500 | 279/500 | 55.8% | 29.7 | 100.8 | 0.97 | 3.68 |
| MBPP ³ ⁵ | self-spec (SCSD) | 500 | 259/500 | 51.8% | 12.3 | 209.5 | 0.49 | 8.40 |
| MBPP ³ ⁵ | traj-spec | 500 | 262/500 | 52.4% | 38.9 | 77.2 | 1.47 | 3.15 |
| MBPP ³ ⁵ | chunk-spec | 500 | 251/500 | 50.2% | 44.4 | 39.5 | 2.38 | 2.33 |
| MATH ³ | Fast-dLLM (DC) | 500 | 221/500 | 44.2% | 60.7 | 194.3 | 2.08 | 6.60 |
| MATH ³ | self-spec (SCSD) | 500 | 222/500 | 44.4% | 43.3 | 235.7 | 1.81 | 9.29 |
| MATH ³ | traj-spec | 500 | 222/500 | 44.4% | 70.1 | 156.7 | 2.59 | 5.77 |
| MATH ³ | chunk-spec | 500 | 229/500 | 45.8% | 89.5 | 77.0 | 5.07 | 4.37 |

### 1.3 chunk-spec 参数扫描（HumanEval 前 100 题）

| tau | n | Acc | TPS | Steps | TPF |
|---|---:|---:|---:|---:|---:|
| 0.90 | 100 | 53.0% | 153.9 | 58.3 | 10.73 |
| 0.95（默认） | 100 | 55.0% | 141.4 | 62.8 | 9.76 |
| 0.99 | 100 | 55.0% | 124.0 | 69.5 | 8.13 |

同口径对照（同一批题；每格 Acc / TPS / Steps）：

| 数据集 | n | chunk-spec | native | self-spec | traj-spec |
|---|---:|---|---|---|---|
| GSM8K | 1319 | 72.9% / 85.2 / 72.4 | 77.2% / 49.2 / 283.1 | 79.1% / 29.5 / 208.3 | 70.3% / 77.0 / 116.8 |
| HumanEval | 164 | 50.0% / 130.9 / 66.8 | 54.9% / 52.3 / 287.3 | 59.8% / 59.5 / 212.2 | 48.8% / 72.0 / 165.5 |

### 1.4 MBPP/MATH：EOS 计入 token 的 TPF/TPS

MBPP/MATH 的 legacy 协议（`--no-suppress-eos`）会把 512 画布填满 EOS；
上面 1.1/1.2 的 TPF/TPS 只统计非 EOS token（MBPP 只有约 20%），因此被
低估。下表把**包括 EOS 填充在内的所有已提交画布位置**都算作 token：
`TPF = mean(512 / forwards)`，`TPS = Σ512 / Σgen_seconds`。Acc/Steps 不变；
数据来自已存的全量 samples 重算（temperature=0，输出确定），未重跑模型。
旧口径列同时保留。

| Dataset | Method | Acc | Steps | TPF（旧） | **TPF（含 EOS）** | TPS（旧） | **TPS（含 EOS）** |
|---|---|---:|---:|---:|---:|---:|---:|
| MBPP | self-spec | 51.8% | 209.5 | 0.49 | **2.47** | 12.3 | **61.0** |
| MBPP | traj-spec | 52.4% | 77.2 | 1.47 | **8.00** | 38.9 | **162.3** |
| MBPP | native thr=0.95 | 53.6% | 97.7 | 0.81 | **6.42** | 25.5 | **144.2** |
| MBPP | native top-1 | 53.4% | 512.0 | 0.18 | **1.00** | 5.5 | **31.1** |
| MBPP | chunk-spec τ=0.95 | 50.2% | 39.5 | 2.38 | **14.45** | 44.4 | **220.0** |
| MBPP | chunk-spec τ=0.95 floor=0.6 | 51.8% | 74.1 | 1.36 | **8.73** | 36.9 | **171.7** |
| MATH | self-spec | 44.4% | 235.7 | 1.81 | **2.22** | 43.3 | **55.1** |
| MATH | traj-spec | 44.4% | 156.7 | 2.59 | **3.59** | 70.3 | **88.8** |
| MATH | native thr=0.95 | 45.4% | 215.7 | 1.85 | **2.60** | 55.2 | **71.3** |
| MATH | native top-1 | 46.0% | 512.0 | 0.77 | **1.00** | 24.0 | **31.0** |
| MATH | chunk-spec τ=0.95 | 45.8% | 77.0 | 5.07 | **7.16** | 89.5 | **117.2** |
| MATH | chunk-spec τ=0.95 floor=0.6 | 46.4% | 139.3 | 2.92 | **4.13** | 75.4 | **97.0** |

完整明细见 `benchmarks/results/eos_inclusive_mbpp_math.md`。

## 2. Dream-v0-Base-7B

| Dataset | Method | n | Acc | TPS | Steps | TPF |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Vanilla | 16 | 62.5% | 9.0 | 512.0 | 1.00 |
| HumanEval | Vanilla | 16 | 62.5% | 16.8 | 512.0 | 1.00 |
| HumanEval | Fast-dLLM (DC) | 164 | 51.8% | 52.4 | 297.2 | 1.83 |

仅跑过 Vanilla（GSM8K/HumanEval 各 16 题）与 native（HumanEval 全量）；self-spec / traj-spec / chunk-spec 尚无 Dream-Base 结果。

## 3. LLaDA-8B-Instruct ³

| Dataset | Method | n | Acc | TPS | Steps | TPF |
|---|---|---:|---:|---:|---:|---:|
| GSM8K | Fast-dLLM (DC) | 1319 | 81.9% | 45.4 | 95.5 | 2.51 |
| HumanEval | Fast-dLLM (DC) | 164 | 45.7% | 56.0 | 177.7 | 2.69 |
| MBPP ⁵ | Fast-dLLM (DC) | 500 | 38.0% | 49.1 | 135.6 | 2.39 |
| MATH | Fast-dLLM (DC) | 500 | 39.6% | 55.9 | 169.8 | 2.73 |

LLaDA 目前只有 native（Fast-dLLM confidence_threshold + dual cache）结果；self-spec / traj-spec / chunk-spec 尚未运行。

## 4. 说明

* Dream 的 GSM8K/HumanEval 行使用对齐后的 Instruct 协议（EOS 抑制、lmeval 逐文档 5-shot、HumanEval 加 BOS 且 `eos_policy=after_block`）。
* ³ Dream 的 MBPP/MATH 与 LLaDA 的全部行仍是旧的 `gsm8k_cot` 协议结果。
* chunk-spec 参数：`tau=0.95`、`high_chunk_size=1`、`cp_penalty=1.0`、`min_conf_ratio=0.9`、`promote_tau=1.0`、`max_batch_size=16`，`cache_mode=dual`；GSM8K/HumanEval 用 `suppress_eos`，MBPP/MATH 用 `--no-suppress-eos` 与旧协议对齐；要求 Dream 的 batch>1 dual-cache 修复。
* 复现命令见 `start.md` 与 `benchmarks/README.md`；`python benchmarks/summarize.py benchmarks/results` 可重新生成主表。
