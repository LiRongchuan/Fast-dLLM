# 四数据集全量结果（进行中）

> **2026-11-09 更新**：`self_spec` 已整体替换为 SCSD v3
> （`dllm-scsd_llada/utils/generate_ssd_cache.py` 的移植）。本文件中所有
> 旧 self-spec（SGLang `SelfSpeculative`）的数值与针对它的结论均已失效；
> 新的 Dream 四数据集结果见 `start.md` §6.5 与 `data.md` §1。

快照：2026-11-05 03:12。上一轮长任务在进程退出时被中断，已恢复：

* **Dream 三个解码器四数据集全部完成**（traj-spec 已用
  `traj_tau=0.9` 重跑并覆盖旧结果）。
* LLaDA 已在同一张卡（GPU1）续跑：native MATH 从 286/500 续起，
  self-spec / traj-spec 全量。
* GPU0 按用户要求保持空闲。

## 已完成结果

| model | method | GSM8K | HumanEval | MBPP | MATH | 平均（不加权） |
|---|---|---|---:|---:|---:|---:|
| Dream | Fast-dLLM (DC) | 75.2% | 54.9% | 46.8% | 44.2% | 55.3% |
| Dream | self-spec | —（旧算法结果已删除，见 §6.5） | — | — | — | — |
| Dream | traj-spec | 75.1% | 51.8% | 49.0% | 44.4% | 55.1% |
| LLaDA | Fast-dLLM (DC) | 81.9% | 45.7% | 37.2% | 39.5% ᵖ | 54.9% ᵃ |
| LLaDA | self-spec | 排队中 | 排队中 | 排队中 | 排队中 | — |
| LLaDA | traj-spec | 排队中 | 排队中 | 排队中 | 排队中 | — |

ᵖ n=286/500。ᵃ 仅 GSM8K+HumanEval+MBPP 三项平均。

TPS/Steps 明细：

| model | method | GSM8K TPS/Steps | HumanEval | MBPP | MATH |
|---|---|---|---|---|---|
| Dream | DC | 26.4 / 82.5 | 27.7 / 95.5 | 26.3 / 100.8 | 61.2 / 194.3 |
| Dream | self-spec | —（旧算法结果已删除） | — | — | — |
| Dream | traj-spec | 32.2 / 56.2 | 33.7 / 63.8 | 35.7 / 77.2 | 70.3 / 156.7 |
| LLaDA | DC | 44.5 / 95.5 | 57.1 / 177.7 | 49.4 / 135.6 | 59.1 / 167.0 ᵖ |

## 关键发现

1. **self-spec 已替换**：旧 SGLang SelfSpeculative 的数值与结论已清理；
   SCSD v3 在中性精度下降低 Steps，但固定链的 TPS 低于旧实现，详见
   `start.md` §6.5。
2. **traj_tau 不能低于 confidence threshold**：τ=0.5 时 raw max-prob
   0.5–0.9 的决策被直接提交且不验证，Dream GSM8K 64.9%、HumanEval 37.8%，
   精度塌陷。改为 **0.9** 后重跑，Dream traj 恢复为 75.1 / 51.8 / 49.0 /
   44.4（平均 55.1%）；TPS 43.0、Steps 88.5。
3. HumanEval 评分已切换为官方 `postprocess_code.py` + `sanitize`；旧的严格
   提取会把“解释文字 + 代码”整体判为 SyntaxError（Dream native 39.0% →
   54.9%；SCSD self-spec 为 59.8%）。
4. 与目标表的差异：GSM8K Dream 已对齐；LLaDA GSM8K 高约 7pp；HumanEval
   Dream 偏高、LLaDA 偏低；MBPP/MATH 因 prompt/评分协议不同差异最大，暂
   不能算对齐。

## 恢复方式

长跑统一用分离启动（setsid + nohup，会话退出不会被杀），命令模板见下面
「复现命令」；日志写到 `/tmp/eval_*.log`：

```bash
bash benchmarks/scripts/run_detached.sh /tmp/eval.log -- \
  python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume
```

Dream HumanEval 必须带 `--threshold 0.9955 --add-bos --eos-policy
after_block`（self-spec 用 `--add-bos --eos-policy after_block`、traj 加
`--traj-tau 0.9`），否则 EOS 填充会改变代码轨迹。

---

## Instruct 模型的 TPS/Steps 对齐（2026-11-06）

参考表（arXiv 2608.27514 Table 3，Dream-7B-Instruct，A800，gen 512，
block 32）：GSM8K Fast-dLLM (DC) 50.6 TPS / 280.6 Steps / 74.6%；HumanEval
52.3 / 295.0 / 51.2。全部使用 Instruct 复现，不走 Base。

### 为什么原结果只有 26/28 TPS

Instruct 在答案结束后把画布剩余位置全填 EOS：512 个位置里只有约 106 个
有效 token，EOS block 一两轮就填满，总共只有 ~77 次 forward。参考表是
“整张画布都是有效 token”的协议（512 / 280.6 ≈ 1.8 token/step），因此必须
抑制 EOS、让模型继续写满画布。

### 最终协议

* **GSM8K**：`eos_policy=full`（全程不采 EOS）、`threshold=0.99`、lm-eval
  `gsm8k` 逐文档随机 5-shot（seed 1234，RNG 沿测试集推进）、
  `Question:/Answer:` + `#### N`、无 BOS、strict-match 评分。
  * 固定 5-shot：232 Steps / 83%；逐文档采样：281 / 79%——差 10 个点，
    prompt 必须逐文档采样。
* **HumanEval**：`eos_policy=after_block`（答案 block 正常解码，只在后续
  填充 block 抑制 EOS）、`threshold=0.9955`、BOS。
  * 全程抑制 EOS 会改变代码轨迹，精度 42.1%；after_block 保留原轨迹，
    54.9% 且 Steps 从 95 拉到 287。

### 结果（Instruct，A800）

| Benchmark | TPS（目标） | Steps（目标） | Acc（目标） | 判定 |
|---|---|---|---|---|
| GSM8K-1319 | 49.2（50.6，−2.8%） | 283.1（280.6，+0.9%） | 77.2%（74.6，+2.6pp） | 全部达标 |
| HumanEval-164 | 52.3（52.3，±0.0%） | 287.3（295.0，−2.6%） | 54.9%（51.2，+3.7pp） | 精度超 0.7pp |

* 速度（TPS、Steps）两数据集均在 10% 内；GSM8K 精度在 3pp 内。
* HumanEval 精度 +3.7pp：在本 harness 下 Instruct 在 0.994/0.997/0.9955、
  含/不含 BOS 都稳定为 90/164，属于 harness/prompt 口径差。
* Vanilla：HumanEval 16.9 与目标一致；GSM8K 7.3 vs 9.0（−19%，SDPA 全画布
  forward 限制），Speedup 列因此偏高。
* **Ours 两行仍需用同一 Instruct 协议重跑**；旧 `*_cot_legacy/` 结果不可
  混用。

### 复现命令

```bash
# GSM8K（config 内 threshold=0.99，eos_policy 默认 full）
python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume

# HumanEval（答案 block 正常解，填充 block 抑制 EOS）
python benchmarks/run_bench.py --model dream --alg native --dataset humaneval \
  --config benchmarks/configs/dream_native.yaml \
  --threshold 0.9955 --add-bos --eos-policy after_block \
  --output-dir benchmarks/results/dream/native/humaneval --device cuda:1 --resume
```

---

## traj-spec TPF 低的原因（2026-11-06）

现象：traj-spec GSM8K 只有 **2.05 tokens/forward**（Steps 250），而论文
Table 4 的 non-inter-block W2D2(3) 是 3.83 tokens/step（124 Steps）。

诊断（`traj_diag.py`，GSM8K 子集）：

| traj_tau | Steps | TPF | TPS | high/round | tree accepted/round |
|---|---:|---:|---:|---:|---:|
| 0.99 | 249.7 | 2.05 | 47.2 | 1.06 | 1.88 |
| 0.95 | 223.5 | 2.29 | 53.0 | 1.94 | 1.85 |
| 0.90 | 193.2 | 2.65 | 60.2 | 2.78 | 1.80 |

两个原因：

1. **每轮两次 forward**：旧实现先用一次 forward 刷新“提交 high 置信
   token 后的 root logits”，再用第二次 forward 验证树；论文是一次
   blockwise 批量验证。token 数不变、forward 数翻倍 → TPF 直接腰斩。
   修复：候选池改用本轮 logits（论文的 candidate collection 语义），
   root 与整棵树放进同一次 `forward_rows`。修复后 tau=0.9：
   **Steps 121.1 / TPF 4.23 / TPS 73.9**（正好是预期的 ~120 Steps）。
2. **traj_tau 取值**：tau=0.99 时 root 高置信集合只有 1.06 token/round；
   论文的阈值是 0.9，此时 root 2.78 token/round。`traj_tau` 与
   native 校准阈值（0.99）解耦，单独设为 0.9。

修复后非 inter-block 的 traj 与论文 ablation 一致（~120 Steps），但
精度有约 5pp 的轨迹漂移代价（GSM8K ~69-70% vs native 77%）；全局
top-1 验证只能挽回 ~1pp。SCSD v3 self-spec 的精度基本无损
（GSM8K 79.1%）。

### spec 两行结果（Instruct，同一协议）

| 方法 | GSM8K TPS / Steps / Acc | HumanEval TPS / Steps / Acc |
|---|---|---|
| Fast-dLLM (DC) | 49.2 / 283.1 / 77.2% | 52.3 / 287.3 / 54.9% |
| self-spec (SCSD) | 29.5 / 208.3 / 79.1% | 59.5 / 212.2 / 59.8% |
| traj-spec | 77.0 / 116.8 / 70.3% | 72.0 / 165.5 / 48.8% |

目标 Ours：GSM8K 62.2 / 164.9 / 73.7，HumanEval 78.1 / 180.7 / 54.3。

* **self-spec（SCSD v3）**：精度 GSM8K 79.1%、HE 59.8%（均高于 native）；
  但固定 ~2.4 token/forward 使 TPS 只有 29.5/59.5，Steps 208.3/212.2，
  不再对应目标 Ours 行（该行是旧 SGLang self-spec 的口径）。
  GSM8K TPS 还受评测期间外部占卡影响（正常应 ~49）。
* **traj-spec**（修复后、`traj_tau=0.9`）：Steps 116.8/165.5，对应论文
  Table 4 的 non-inter-block W2D2(3)（124 Steps）；TPS 77.0/72.0。精度
  70.3/48.8，比 native 低 3–6pp，是树提交低置信 token 的轨迹漂移代价。
  全局 top-1 验证只能挽回 ~1pp，且 Steps 升到 ~141。
* traj 的 TPF 从 2.05 修到 4.23：每轮两次 forward → 一次批量 forward，
  详见上一节。
