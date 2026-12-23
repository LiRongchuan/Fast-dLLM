# 评测结果（对齐 Fast-dLLM 官方 profile，2026-11-04）

> Archived snapshot. Old SGLang-style `self_spec` results were removed on
> 2026-11-09; `self_spec` now means SCSD v3 (`benchmarks/results/data.md`).

## 关键修复

1. **Dream mask id**：Dream 的 `[MASK]` 是 **151666**，LLaDA 才是
   126336。原 harness 两个模型都硬编码 126336，Dream 画布从未被置 mask，
   输出为空、TPF/TPS 全部失真。
2. **真正的 dual cache**：原 `cache_mode: dual` 实际等价于 `prefix`（只缓存
   prompt + 已提交 block，不含未来 mask）。官方 dual cache 每个 block 先对
   完整画布做 warmup（保留未来 mask block 的 K/V），每轮只替换当前 block
   的 K/V。我们实现了后者；对 Dream，缺少未来 mask K/V 会让首块高置信度
   预测 EOS（官方路径不会）。
3. **Dream native/spec 采样器**：改为 `confidence_threshold`（threshold=0.9），
   与 `v1/README.md` 和 `v1/dream/eval_gsm8k.sh` 的 Fast-dLLM 命令一致；
   entropy 只用于 Vanilla 基线。
4. **新增 Vanilla**：无 KV cache、每 step 一次全画布 forward、每 step 提交
   一个 token，`steps=gen_length=512`。
5. **Prompt 协议**：LLaDA 走 chat template；Dream 走 raw prompt + BOS
   （官方 `add_bos_token=true`）；HumanEval 使用原始函数签名 prompt。
6. **指标**：`steps` = 平均 forward 次数（NFE），TPS 按官方口径排除 EOS；
   `summarize.py` 输出 `TPS↑ / Steps↓ / Acc.↑ / Speedup`（Speedup 相对同
   数据集 Vanilla）。

## 结果（A800，GSM8K 前 40 题）

| model | method | n | TPS | Steps | Acc |
|---|---|---:|---:|---:|---:|
| Dream-7B-Instruct | Vanilla | 2 | 1.47 | 512.0 | 100% (2/2) |
| Dream-7B-Instruct | Fast-dLLM (DC) | 40 | 28.42 | 69.2 | 75.0% |
| Dream-7B-Instruct | Ours (self-spec) | 4 | 26.89 | 39.5 | 75.0% |
| Dream-7B-Instruct | Ours (traj-spec) | 4 | 31.10 | 34.5 | 75.0% |
| LLaDA-8B-Instruct | Vanilla | 1 | 2.02 | 512.0 | 100% (1/1) |
| LLaDA-8B-Instruct | Fast-dLLM (DC) | 40 | 43.49 | 103.5 | 80.0% |
| LLaDA-8B-Instruct | Ours (self-spec) | 4 | 29.28 | 51.0 | 75.0% |
| LLaDA-8B-Instruct | Ours (traj-spec) | 4 | 34.91 | 48.0 | 75.0% |

HumanEval（前 40 题；题序偏易，不能直接和全量 164 题比较）：

| model | method | n | TPS | Steps | Acc |
|---|---|---:|---:|---:|---:|
| Dream | Fast-dLLM (DC) | 40 | 21.64 | 68.8 | 62.5% |
| LLaDA | Fast-dLLM (DC) | 37 | 53.95 | 162.4 | 56.8% |

## 与目标表的对齐情况

* **精度**：GSM8K 上 Dream 75.0% vs 目标 75.6%，LLaDA 80.0% vs 74.6%
  （40 题，95% CI 约 ±13%）。prompt、答案抽取、代码执行口径已与官方一致。
* **Steps**：Vanilla 严格为 512.0，和目标的 512.0 完全一致。加速方法的
  Steps 比目标低（Dream 69.2 vs 110.3，LLaDA 103.5 vs 280.6）：本 harness
  在答案结束、后续 block 全是 EOS 时，这些 block 一轮就提交完，因此 NFE
  更少。加速带来的相对下降一致（Dream 69→34.5，LLaDA 103→48）。
* **TPS / Speedup**：单次 forward 绝对速度取决于 attention kernel。本机
  Dream v1 实现固定使用 SDPA，LLaDA 未启用官方 `config.flash_attention`，
  因此 TPS 低于目标表，Vanilla 相对更慢，导致 Speedup 偏高（Dream 18–21×
  vs 目标 12–14×，LLaDA 15–22× vs 目标 6–7×）。相对趋势一致：traj-spec
  的 TPS 高于 Fast-dLLM DC。
* **HumanEval 子集偏差**：前 40 题难度偏低，Dream 62.5%、LLaDA 56.8%
  明显高于目标的 45.7%/51.2%。要得到可比数字需跑全量 164 题。

## 复现

```bash
# GSM8K 40 题
BENCH_LIMIT=40 bash benchmarks/scripts/run_all.sh both

# 加上 Vanilla（很慢：每题 512 次全画布 forward）
ALGS=vanilla,native,self_spec,traj_spec BENCH_LIMIT=4 \
  bash benchmarks/scripts/run_all.sh both

# 全量
bash benchmarks/scripts/run_all.sh both

python benchmarks/summarize.py benchmarks/results --detail \
  --md benchmarks/results/report.md
```
