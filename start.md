# Fast-dLLM self-spec / traj-spec 复现与评测

本目录在 Fast-dLLM v1 的 block-wise KV cache 上实现了
**SSD**（Self Speculative Decoding，论文 *Self Speculative Decoding for
Diffusion Large Language Models* 的 Algorithm 1，沿用 `self_spec` 这一算法名；
提交序列与 native top-1 逐 token 相同）、`TrajectorySpeculative` 与
`ChunkSpeculative`（`chunk_spec.py`，下文简称 chunk-spec / CP-spec）
解码算法：

* **LLaDA-8B-Instruct**：confidence 版（按 max softmax 置信度排序）。
* **Dream-v0-Instruct-7B**：confidence 版。为对齐参考表的 TPS/Steps，
  Dream 使用一套校准过的 Instruct 协议（EOS 抑制、按数据集校准阈值、
  lm-eval 逐文档 5-shot prompt），细节与实测见 §6.3。只有 Vanilla 基线
  使用 Dream 原始的 entropy（`sum(p log p)`）采样。

实现位于 [`v1/dllm_spec/`](v1/dllm_spec/)，评测脚本、配置和结果位于
[`benchmarks/`](benchmarks/)。

SSD 的 lossless 性质可以直接核对（`self_spec` 应与同协议的
`native` + `threshold=null` 逐 token 相同）：

```bash
python benchmarks/check_self_spec_top1.py --model llada --dataset gsm8k \
  --limit 5 --device cuda:1
python benchmarks/check_self_spec_top1.py --model dream --dataset humaneval \
  --limit 5 --device cuda:1 --add-bos --eos-policy after_block
```

实测（GSM8K 前 10 题，gen=128）：LLaDA 8/10 全序列逐 token 一致，
2.41× fewer forwards；Dream 3/10，2.21× fewer。差异已定位为 **batch 与
单行 forward 的 attention kernel 数值差**：同一 batch 内多行 bitwise 相同，
但单行 vs batch 的 logits 平均差 ~0.06，near-tie 会翻转 top-1；Dream 的
失败题改用 `--serial`（逐行单行 forward）后逐 token 一致（gen=64 2/2、
gen=128 4/4，包含 batch 下 3 道失败题）。即算法本身 lossless，batch 推理
不保证与单行参考 bitwise 一致。**正确答案不受影响**：Dream gen=128 前 5 题
的序列抽查只有 1/5 完全一致，但 GSM8K 判分一致率 5/5（both 3、both wrong
2，无单边胜负），即 near-tie 翻转没有改变最终答案。

## 1. 环境

```bash
cd /workspaces/Fast-dLLM/v1
pip install -r requirements.txt          # 若尚未安装
python -c "import torch; print(torch.cuda.device_count())"
```

模型默认从 HuggingFace 缓存加载：

* `GSAI-ML/LLaDA-8B-Instruct`
* `Dream-org/Dream-v0-Instruct-7B`（本轮对齐使用）
* `Dream-org/Dream-v0-Base-7B`（可选，`--model dream_base`；未用于本轮对齐）

可通过 `--model-path` 覆盖。数据集使用 `openai/openai_humaneval`、
`openai/gsm8k`、`mbpp`、`HuggingFaceH4/MATH-500`；需要镜像时设置
`HF_ENDPOINT`。

## 2. 单次评测

```bash
# LLaDA 原生（Fast-dLLM confidence-threshold / top-n 并行解码）
python benchmarks/run_bench.py \
  --model llada --alg native --dataset humaneval \
  --config benchmarks/configs/llada_native.yaml \
  --output-dir benchmarks/results/llada/native/humaneval \
  --device cuda:0

# LLaDA self-spec
python benchmarks/run_bench.py \
  --model llada --alg self_spec --dataset gsm8k \
  --config benchmarks/configs/llada_self_spec.yaml \
  --output-dir benchmarks/results/llada/self_spec/gsm8k \
  --device cuda:0

# LLaDA traj-spec
python benchmarks/run_bench.py \
  --model llada --alg traj_spec --dataset mbpp \
  --config benchmarks/configs/llada_traj_spec.yaml \
  --output-dir benchmarks/results/llada/traj_spec/mbpp \
  --device cuda:0

# Dream 原生（对齐参考表的 Instruct 协议）：GSM8K 全程抑制 EOS、thr=0.99
python benchmarks/run_bench.py \
  --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k \
  --device cuda:0 --resume

# Dream 原生 HumanEval：答案 block 正常解码，仅填充 block 抑制 EOS；thr=0.9955
python benchmarks/run_bench.py \
  --model dream --alg native --dataset humaneval \
  --config benchmarks/configs/dream_native.yaml \
  --threshold 0.9955 --add-bos --eos-policy after_block \
  --output-dir benchmarks/results/dream/native/humaneval \
  --device cuda:1 --resume

# Dream self-spec = SSD（K=4、每 block 一次 dual-cache warmup）
python benchmarks/run_bench.py \
  --model dream --alg self_spec --dataset gsm8k \
  --config benchmarks/configs/dream_self_spec.yaml \
  --output-dir benchmarks/results/dream/self_spec/gsm8k --device cuda:0 --resume

# Dream traj-spec（traj_tau=0.9 已写在配置里）
python benchmarks/run_bench.py \
  --model dream --alg traj_spec --dataset gsm8k \
  --config benchmarks/configs/dream_traj_spec.yaml \
  --output-dir benchmarks/results/dream/traj_spec/gsm8k --device cuda:1 --resume

# Dream chunk-spec（CP-spec，tau=0.95 等沿用 SGLang chunk_spec.py 默认值）
python benchmarks/run_bench.py \
  --model dream --alg chunk_spec --dataset gsm8k \
  --config benchmarks/configs/dream_chunk_spec.yaml \
  --output-dir benchmarks/results/dream/chunk_spec/gsm8k --device cuda:0 --resume

# Dream self-spec（SSD）HumanEval：答案 block 正常解码，之后抑制 EOS
python benchmarks/run_bench.py \
  --model dream --alg self_spec --dataset humaneval \
  --config benchmarks/configs/dream_self_spec.yaml \
  --add-bos --eos-policy after_block \
  --output-dir benchmarks/results/dream/self_spec/humaneval --device cuda:1 --resume
```

长时间评测建议用分离启动，避免会话/终端退出时被杀（日志写到 `/tmp`）：

```bash
bash benchmarks/scripts/run_detached.sh /tmp/eval_gsm8k.log -- \
  python benchmarks/run_bench.py --model dream --alg native --dataset gsm8k \
  --config benchmarks/configs/dream_native.yaml \
  --output-dir benchmarks/results/dream/native/gsm8k --device cuda:0 --resume
```

每个 cell 输出：

* `samples.jsonl`：逐题输出、正确性、TTFT 无关的生成耗时、forward 数；
* `metrics.json`：`accuracy`、`steps`(平均 forward 数/NFE)、
  `tokens_per_forward`(TPF)、`tokens_per_second`(TPS)、
  `mean_e2e_seconds`、p50/p95 端到端延迟。
* `summarize.py` 汇总为 `TPS↑ / Steps↓ / Acc.↑ / Speedup` 表格，
  Speedup 为同数据集相对 Vanilla 的 TPS 倍数。

## 3. 全量四数据集评测

```bash
# 两个模型分别占 GPU0 / GPU1 并行；二者都用 confidence_threshold 版
bash benchmarks/scripts/run_all.sh both

# 只跑一个模型
bash benchmarks/scripts/run_all.sh llada
bash benchmarks/scripts/run_all.sh dream
```

> 注意：`run_all.sh` 只按配置默认值跑（Dream 走 GSM8K 的对齐协议）。
> HumanEval 需要 §2 里的 `--add-bos --eos-policy after_block`（native
> 另加 `--threshold 0.9955`），否则精度会掉到 42% 左右。

结果汇总：

```bash
python benchmarks/summarize.py benchmarks/results \
  --md benchmarks/results/report.md
```

## 4. 关键配置

所有配置统一为 `gen_length=512`、`block_length=32`；二者都使用真正的
dual cache（缓存未来 mask block 的 K/V，并在每轮替换当前 block 的 K/V）。
Dream 的 Instruct 协议按数据集区分：

| 数据集 | threshold | EOS 策略 | BOS | 其他 |
|---|---|---|---|---|
| GSM8K | 0.99 | `full`（全程不采 EOS） | 否 | lm-eval 逐文档随机 5-shot（seed 1234） |
| HumanEval | 0.9955 | `after_block`（答案 block 正常解码） | 是 | — |

Vanilla 基线使用 LLaDA low-confidence / Dream entropy，且不带 KV cache、
`steps=512`。

| 文件 | 说明 |
|---|---|
| `benchmarks/configs/llada_native.yaml` | LLaDA，confidence_threshold（`threshold=0.9`）+ dual cache |
| `benchmarks/configs/llada_self_spec.yaml` | LLaDA，SSD self-spec，K=4、每 block warmup、dual cache |
| `benchmarks/configs/llada_traj_spec.yaml` | LLaDA，conf 版 traj-spec，`traj_tau=0.5` |
| `benchmarks/configs/dream_native.yaml` | Dream，threshold 0.99 + `suppress_eos` + dual cache |
| `benchmarks/configs/dream_self_spec.yaml` | Dream，SSD self-spec，K=4、每 block warmup、`suppress_eos`、dual cache |
| `benchmarks/configs/dream_traj_spec.yaml` | Dream，conf 版 traj-spec，`traj_tau=0.9`、W2D2(3) |
| `benchmarks/configs/dream_chunk_spec.yaml` | Dream，chunk-spec（CP-spec），`tau=0.95`、chunk=1、cap=16 |
| `benchmarks/configs/llada_chunk_spec.yaml` | LLaDA，chunk-spec（CP-spec），同一组默认参数 |
| `benchmarks/configs/legacy/llada_vanilla.yaml` | LLaDA Vanilla（low-confidence，无 cache，`steps=512`） |
| `benchmarks/configs/legacy/dream_vanilla.yaml` | Dream Vanilla（entropy，无 cache，`steps=512`、`suppress_eos`） |

目录约定：`benchmarks/configs/` 只保留两个模型 × 三个算法的最终配置
（native / self_spec / traj_spec，共 6 个）；Vanilla 基线配置放在
`configs/legacy/`（`run_matrix.py` 会自动回退到该目录）。

`traj_tau`（root 块划分）、`max_spec_tokens`（self-spec/SSD 的 draft
长度）是算法参数；实际 TPF（emitted tokens / forwards）由模型、数据集和
算法共同决定。SSD 的 `refresh_interval` 固定为每 block 一次 dual-cache
warmup（论文的 refresh = block_length），不再做 block 内刷新。Dream 的
self-spec/SSD 全量结果用默认 `max_spec_tokens=4`；traj 的全量结果用默认
W2D2(3)。

`run_bench.py` 的覆盖参数（不改配置文件即可复现各 cell）：

| 参数 | 作用 |
|---|---|
| `--threshold` | 覆盖 confidence_threshold（Dream：GSM8K 0.99、HE 0.9955） |
| `--eos-policy {full,after_block}` | EOS 抑制策略 |
| `--add-bos` | Dream prompt 前加 BOS（HE 对齐需要） |
| `--traj-tau` | traj 的 root 划分阈值（与 `--threshold` 解耦，默认 0.9） |
| `--max-spec-tokens` | self-spec/SSD 的 draft 长度（默认 4） |
| `--refresh-interval` | self-spec 的 cache 刷新间隔；SSD 固定为每 block 一次 warmup |
| `--tau` | chunk-spec 高/低置信分界（SGLang 的 `tau`，默认 0.95） |
| `--high-chunk-size` | chunk-spec 每个验证 level 合并的决策数（默认 1） |
| `--cp-penalty` | chunk-spec changepoint 惩罚（默认 1.0） |
| `--min-conf-ratio` | chunk-spec 低置信链的置信度下限比例（默认 0.9） |
| `--promote-tau` | chunk-spec 多行投票覆盖单行草稿的门槛（默认 1.0，即不覆盖） |
| `--low-commit-threshold` | chunk-spec 低置信决策的提交下限（0 = 关闭，保持 SGLang 原始行为）；低于该值的决策本轮不提交、留到后续轮次） |
| `--max-batch-size` | chunk-spec 每轮验证行数上限（默认 16，0 = 不限） |
| `--gsm8k-format {lmeval,cot}` | GSM8K prompt/评分口径（默认 lmeval） |

### KV cache 说明

所有加速配置都使用 `cache_mode: dual`（真正的 dual cache）：每个 block
先对完整画布做一次 warmup forward，把未来 mask block 的 K/V 留在 cache
中；之后每轮只 forward 当前 block，并原地替换该 block 的 K/V。这与官方
`generate_with_dual_cache`（LLaDA）和 `_sample(dual_cache=True)`（Dream）
完全一致。

`cache_mode: prefix` 才是“只缓存 prompt + 已提交 block、不含未来 mask”的
近似；它更快但改变了模型分布（Dream 首块会高置信度预测 EOS），仅用于
对照。`block` 是 Fast-dLLM 的 block-prefix cache。

## 5. 算法要点

* **native**：LLaDA 用 confidence_threshold（`threshold=0.9`）提交所有超过
  阈值的决策；Dream 按官方 dual-cache 采样器先从 warmup forward 提交 block
  的第 0 个位置，再进入阈值循环。Dream 的阈值按数据集校准（GSM8K 0.99、
  HumanEval 0.9955），并通过 `suppress_eos` / `eos_policy` 让 Instruct 把
  512 token 画布填满（见 §6.3）。
* **vanilla**：官方未加速基线，无 KV cache，每个 step 一次全画布 forward，
  每个 step 只提交一个 token，`steps=gen_length=512`。
* **self_spec（SSD，论文 Algorithm 1）**：按 block 顺序解码。每个 block 先做
  一次 full-canvas warmup（与 native 完全相同的 dual-cache warmup），得到该
  block 每个 mask 位置的 top-1 token 与 softmax confidence；按 confidence
  从**当前 block 内**选至多 `max_spec_tokens` 个候选（不跨 block），构造
  N+1 行嵌套链（第 r 行已填前 r 个候选），一次 batch forward 验证。每一行
  只替换当前 block 的 K/V（`replace_position`），未来 block 的 K/V 来自
  block warmup，与 native 一致。从 root 逐行取模型当前步的 top-1 决策（与
  `native` 的 `threshold=null` 完全相同；Dream 额外保留官方 sampler 的
  “每个 block 先提交 block-local 位置 0”规则），与下一个 draft 的
  (position, token) 一致才下移，否则提交模型决策并停止。停止行的 logits
  直接作为下一轮 draft，不额外 forward。因此**提交序列与 native top-1
  逐 token 相同**（论文的 lossless 性质）；`refresh_interval` 固定为
  1 block（论文的 refresh=block_length）。
* **traj_spec**：raw max-prob 高于 `traj_tau` 的决策作为 root 块直接提交；
  其余位置构造 `tree_width x tree_depth` 的轨迹树。**root 与整棵树放在同
  一次批量 forward 中验证**（早期实现每轮两次 forward，TPF 只有 2.05；
  修复后 TPF ≈ 4.2），沿验证通过的路径提交。候选池取自本轮 logits
  （论文的 "candidates from the previous denoising step"）。
* **chunk_spec（CP-spec）**：`chunk_spec.py` 的移植。每轮先对每个 mask
  位置取 top-1 草稿，按 `tau` 分高/低置信：高置信决策按
  `high_chunk_size` 分组、逐 level 用一行验证（第 i 个 level 的 row 提交
  每个组的前 i 个决策）；低置信位置按相邻间距做 changepoint 聚类，每个
  簇是一条从高置信终态出发的链，簇内最高置信度需达到
  `min_conf_ratio` 才保留。随后用链间的 cross-validation 投票决定提交
  哪些节点。验证 batch 的 logits 直接作为下一轮草稿（`promote_tau`
  控制多行投票是否替换单行草稿），因此首轮之后通常不再需要单独的
  draft forward。Fast-dLLM 的 dual cache 已经每 block warmup 一次，故
  SGLang 里的 next-block/tail-row 与借用 KV 优化未移植；`max_batch_size`
  限制每轮验证行数（0 表示不限，可能 OOM）。
* 读出口径：草稿与高置信验证用“排除 mask logit 的 argmax”，链/投票
  用普通 argmax；Dream 的 `suppress_eos` 生效时三者都额外排除 EOS。

## 6. 结果

汇总脚本：`python benchmarks/summarize.py benchmarks/results --detail --md
benchmarks/results/report.md`。结论与 caveat 见
[`benchmarks/results/FINDINGS.md`](benchmarks/results/FINDINGS.md)；所有模型 ×
算法 × 数据集的完整表格见
[`benchmarks/results/data.md`](benchmarks/results/data.md)。

> 快照时间：2026-11-07。**Dream-v0-Instruct 的 GSM8K / HumanEval 已按新
> Instruct 协议全部重跑完成**（4 个解码器 × 2 数据集）；Dream 的 MBPP/MATH
> 与 LLaDA 仍是旧的 `gsm8k_cot` 协议结果，不能与新表混用。表中每格为
> **Acc / TPS / Steps**；HumanEval 按官方 `postprocess_code.py` +
> `sanitize` 口径打分。
>
> **2026-11-13：`self_spec` 已改为论文 SSD 实现**（block-local N+1 链、
> 每 block 一次 dual-cache warmup、与 native top-1 逐 token 相同）。**本节
> 所有 self-spec（SCSD v3）数值都来自旧实现，已失效，必须重跑后才能与当前
> 代码混用**；SSD 的 TPF/Steps 会与旧表不同（算法轨迹已变），精度应与
> `native_top1` 完全一致。

### 6.1 Dream-v0-Instruct-7B

对齐后（Instruct + 下述协议，GSM8K 全量 / HumanEval 全量）：

| Method | GSM8K | HumanEval |
|---|---|---|
| Vanilla | 68.8% / 7.3 / 512.0 (16) | 62.5% / 16.9 / 512.0 (16) |
| Fast-dLLM (DC) | **77.2% / 49.2 / 283.1** | **54.9% / 52.3 / 287.3** |
| Ours (self-spec = SCSD) | **79.1% / 29.5 / 208.3** | **59.8% / 59.5 / 212.2** |
| Ours (traj-spec) | **70.3% / 77.0 / 116.8** | **48.8% / 72.0 / 165.5** |

（每格：Acc / TPS / Steps。Vanilla 为 16 题抽样，仅用于 TPS/Steps 标定。
GSM8K 的 SCSD TPS 受评测期间同机其他租户占卡影响（单题均耗时 17.3s，
正常情况下 ~10.4s，TPS 应在 49 左右）；Acc/Steps 不受影响。）

旧协议（`gsm8k_cot` + EOS 不抑制，已归档到 `*_cot_legacy/`）：

| Method | GSM8K | HumanEval | MBPP | MATH | 平均（不加权） |
|---|---|---|---|---|---|
| Vanilla | 100% (2/2) / 1.5 / 512.0 | — | — | — | 100% (2/2) / 1.5 / 512.0 |
| Fast-dLLM (DC) | 75.2% / 26.4 / 82.5 | 54.9% / 27.7 / 95.5 | 46.8% / 26.3 / 100.8 | 44.2% / 61.2 / 194.3 | 55.3% / 35.4 / 118.3 |
| Ours (traj-spec) | 75.1% / 32.2 / 56.2 | 51.8% / 33.7 / 63.8 | 49.0% / 35.7 / 77.2 | 44.4% / 70.3 / 156.7 | 55.1% / 43.0 / 88.5 |

旧 self-spec（SGLang SelfSpeculative）与旧 SCSD v3 的结果均已清理；
`self_spec` 现在指论文 SSD（§6.5），其精度等于同协议 `native_top1`。

### 6.2 LLaDA-8B-Instruct

| Method | GSM8K | HumanEval | MBPP | MATH | 平均（不加权） |
|---|---|---|---|---|---|
| Vanilla | 100% (1/1) / 2.0 / 512.0 | — | — | — | 100% (1/1) / 2.0 / 512.0 |
| Fast-dLLM (DC) | 81.9% / 44.5 / 95.5 | 45.7% / 57.1 / 177.7 | 38.0% / 49.4 / 135.6 ⁵ | 39.5% / 59.1 / 167.0 ᵖ | 55.2% / 50.3 / 136.2 ᵃ |
| Ours (self-spec) | 未运行 | 未运行 | 未运行 | 未运行 | — |
| Ours (traj-spec) | 未运行 | 未运行 | 未运行 | 未运行 | — |

脚注：

- ᵖ LLaDA native MATH 为进行中的中间值：286/500。
- ᵃ 不加权平均，只对已有结果的数据集求平均。LLaDA Fast-dLLM (DC) 为
  GSM8K + HumanEval + MBPP 三项平均（MATH 未完成）；self-spec 已改为
  SSD，需重跑后才能入表。
- Vanilla 仅 1–2 题，只用于 TPS/Steps 标定，不代表精度。

### 6.3 与目标表的对齐情况

**Dream Fast-dLLM (DC) 已按 Instruct 对齐（A800、gen 512、block 32）：**

| Benchmark | TPS（目标） | Steps（目标） | Acc（目标） | 结论 |
|---|---|---|---|---|
| GSM8K-1319 | 49.2（50.6，−2.8%） | 283.1（280.6，+0.9%） | 77.2%（74.6，+2.6pp） | 速度、精度均达标 |
| HumanEval-164 | 52.3（52.3，±0.0%） | 287.3（295.0，−2.6%） | 54.9%（51.2，+3.7pp） | 速度达标，精度超 0.7pp |

- **为什么之前 TPS 只有 26 / 28**：Instruct 会在答案结束后把画布剩余位置
  全部填 EOS，512 个位置里只有 ~106 个有效 token；EOS block 一两轮就填满，
  总共只有 ~77 次 forward。参考表是“整张 512 画布都是有效 token”的协议
  （512/280.6≈1.8 token/step），必须让模型继续生成才能复现。
- **GSM8K 协议**：`suppress_eos`（全程不采 EOS，threshold=0.99）+
  lm-eval `gsm8k` 逐文档随机 5-shot（seed 1234，RNG 沿测试集推进，
  `Question:/Answer:`、`#### N`、无 BOS、strict-match 评分）。
  固定 5-shot 会得到 232 steps / 83%，逐文档采样才得到 281 / 79%。
- **HumanEval 协议**：`eos_policy=after_block`（答案所在 block 按原样解码，
  只在后续填充 block 抑制 EOS）+ threshold=0.9955 + BOS。若全程抑制 EOS，
  代码轨迹被改变，精度掉到 42.1%；after_block 保留了原始代码轨迹
  （54.9%），同时把 steps 从 95 拉到 287。
- **残留差异**：HumanEval 精度 54.9% vs 51.2%（+3.7pp）。在我们的 harness
  下，Dream-Instruct 在 0.994/0.997/0.9955 各阈值、含/不含 BOS 都稳定在
  90/164，说明这是 harness/prompt 与参考实现的口径差，而非采样参数问题。
- **Vanilla**：HumanEval TPS 16.9 与目标完全一致；GSM8K 7.3 vs 9.0（−19%），
  全画布 forward 受 attention kernel 限制（本仓库 Dream 只有 SDPA），
  因此 Speedup 列会偏高（49.2/7.3≈6.7× vs 目标 5.6×）。
- **Ours 两行已用同一 Instruct 协议重跑**（目标 Ours：GSM8K 62.2 / 164.9 /
  73.7，HumanEval 78.1 / 180.7 / 54.3）：

| 方法 | GSM8K | HumanEval | 结论 |
|---|---|---|---|
| self-spec (old SCSD v3) | 29.5 / 208.3 / 79.1 | 59.5 / 212.2 / 59.8 | 旧实现；2026-11-13 起已替换为 SSD，数值需重跑 |
| traj-spec | 77.0 / 116.8 / 70.3 | 72.0 / 165.5 / 48.8 | 对应论文 non-inter-block ablation（~120 Steps）；比目标 Ours 更快、精度低 3–5pp |

- **traj-spec 的 TPF 修复**：旧实现每轮两次 forward（刷新 root + 验证树），
  TPF 只有 2.05；改成 root+树一次批量 forward 后，`tau=0.9` 下
  TPF 4.23、Steps 116.8，与论文 Table 4 的非 inter-block（124 Steps）
  一致。代价是轨迹漂移约 3–5pp（GSM8K 70.3% vs native 77.2%）。
- self-spec 已替换为论文 SSD：每 block 一次 warmup、block-local N+1 链，
  提交序列与 `native` top-1 **逐 token 相同**（可用
  `benchmarks/check_self_spec_top1.py` 核对），因此精度应等于同协议
  `native_top1`，TPS/Steps 需重跑（见 §6.5 的说明）。
- MBPP / MATH 仍用旧的自定义 prompt，尚未对齐。

### 6.4 chunk-spec（CP-spec）验证

移植自 SGLang-0.5.6 的 `chunk_spec.py`，参数沿用该文件默认值
（`tau=0.95`、`high_chunk_size=1`、`cp_penalty=1.0`、`min_conf_ratio=0.9`、
`promote_tau=1.0`、`max_batch_size=16`），dual cache。GSM8K/HumanEval 用
Instruct 协议；MBPP/MATH 用 `--no-suppress-eos` 与现有 native/self/traj 的
旧协议保持一致：

| 数据集 | n | chunk Acc | chunk TPS↑ | chunk Steps↓ | chunk TPF | native Acc / TPS | self Acc / TPS | traj Acc / TPS |
|---|---:|---:|---:|---:|---:|---|---|---|
| GSM8K | 1319 | 72.9% | 85.2 | 72.4 | 7.54 | 77.2% / 49.2 | 79.1% / 29.5 | 70.3% / 77.0 |
| HumanEval | 164 | 50.0% | 130.9 | 66.8 | 9.10 | 54.9% / 52.3 | 59.8% / 59.5 | 48.8% / 72.0 |
| MBPP ³ ⁵ | 500 | 50.2% | 44.4 | 39.5 | 2.38 | 55.8% / 29.7 | 51.8% / 12.3 | 52.4% / 38.9 |

| MATH ³ | 500 | 45.8% | 89.5 | 77.0 | 5.07 | 44.2% / 60.7 | 44.4% / 43.3 | 44.4% / 70.1 |

- GSM8K 全量：72.9%，比 native/self-spec 低 4.3/6.2pp，比 traj-spec 高 2.6pp；
  Steps 72.4 是 native 的 26%、self-spec 的 35%、traj-spec 的 62%，TPS 85.2
  高于三者。
- HumanEval 全量：50.0%，比 native 低 4.9pp、比 self-spec 低 9.8pp，但仍高于
  traj-spec 1.2pp；TPS 130.9 约为 native 的 2.5×、self-spec 的 2.2×。
- MBPP/MATH（旧协议）：精度 50.2%/45.8%，MBPP 比 native（55.8%/44.2%）低
  5.6pp，MATH 高 1.6pp；Steps 39.5/77.0 远低于 native（100.8/194.3），
  TPS 44.4/89.5 最高（self-spec 在 EOS 填充协议下只有 12.3/43.3）。
- HumanEval 前 100 题上的 `tau` 扫描（修复 exact-draft early-return 的提交
  逻辑后重跑）：

| tau | Acc | TPS | Steps | TPF |
|---|---:|---:|---:|---:|
| 0.90 | 53.0% | 153.9 | 58.3 | 10.73 |
| 0.95（默认） | 55.0% | 141.4 | 62.8 | 9.76 |
| 0.99 | 55.0% | 124.0 | 69.5 | 8.13 |

`tau=0.90` 更快但精度低 2pp；`tau=0.99` 没有精度收益且更慢，故默认取
SGLang 的 `tau=0.95`。³ MBPP/MATH 仍为旧的 `gsm8k_cot` 协议
（`--no-suppress-eos`），不能与 GSM8K/HumanEval 直接混比。  
⁵ 2026-11-12 MBPP 重新评分：旧 `extract_code` 取第一个 ```python 块，Dream
常先输出 `def f(...): # your code here` 骨架（native 80/500 首块无法编译），
把骨架当解答判错。现改为官方 `sanitize`（entry point 从 `test_list` 的
`assert fn(...)` 解析），对已存 samples 重打分，未重跑模型；Acc +3–9pp，
TPS/Steps/TPF 不变。备份见 `benchmarks/results_backup_mbpp_rescore/`。
EOS 填充也计入 token 的 TPF/TPS（MBPP/MATH 六方法全量）见
`benchmarks/results/data.md` §1.4 与 `results/eos_inclusive_mbpp_math.md`。

### 6.5 self-spec（SSD，论文 Algorithm 1）

`self_spec` 已整体替换为论文 SSD 的 block-local 实现：每个 block 一次
full-canvas dual-cache warmup → 从当前 block 的 mask 中按 confidence 选
`max_spec_tokens=4` 个候选 → N+1 行嵌套链一次 batch forward → 逐行按
native top-1 的决策规则（Dream 先提交 block-local 位置 0）验证并提交。
提交序列与 `native` + `threshold=null` 逐 token 相同，可用
[`benchmarks/check_self_spec_top1.py`](benchmarks/check_self_spec_top1.py)
核对。GSM8K/HumanEval 沿用 Dream Instruct 协议（`suppress_eos` /
`after_block` + BOS），MBPP/MATH 用 `--no-suppress-eos` 与现有表一致。

> 下表是**旧 SCSD v3 实现**的数值（2026-11-07），仅保留作对照；当前 SSD
> 代码尚未全量重跑，不能把这些 self-spec 行当作 SSD 结果。SSD 的精度应
> 与同协议 `native_top1` 完全一致，TPS/Steps 需重新测量。

| 数据集 | n | self-spec (SCSD) Acc | TPS↑ | Steps↓ | TPF | native Acc / TPS / Steps |
|---|---:|---:|---:|---:|---:|---|
| GSM8K | 1319 | 79.1% | 29.5 ¹ | 208.3 | 2.47 | 77.2% / 49.2 / 283.1 |
| HumanEval | 164 | 59.8% | 59.5 | 212.2 | 2.42 | 54.9% / 52.3 / 287.3 |
| MBPP ³ ⁵ | 500 | 51.8% | 12.3 | 209.5 | 0.49 | 55.8% / 29.7 / 100.8 |
| MATH ³ | 500 | 44.4% | 43.3 | 235.7 | 1.81 | 44.2% / 60.7 / 194.3 |

- **精度**：GSM8K 79.1%（native 77.2%）、HumanEval 59.8%（native 54.9%，
  +4.9pp）、MATH 44.4% 与 native 持平或更高；MBPP 51.8% 比 native
  55.8% 低 4pp。逐题对比 HumanEval：24 题轨迹不同，self-spec 净胜 8 题，
  属解码轨迹差异而非评分问题。
- **Steps**：GSM8K 208.3（native 283.1）、HumanEval 212.2（native 287.3），
  固定 ~2.4–2.5 token/forward。SCSD 不做阈值批量提交，因此 Steps 明显低于
  native。
- **TPF ~2.4 是算法本身**：每轮构造 K+1=5 行嵌套链，从根开始每行只验证
  “最高优先级 mask 决策”，首个失配即停，实测平均接受 2.44–2.48。参考实现
  自己的 acceptance 表（gen=64、K=4、block=32）为 25.4 forwards → 2.52
  token/forward，K=5/6 无提升，与本实现一致。把 EOS 填充也计入 token 后，
  MBPP 的 TPF = 2.47、TPS = 61.0（0.49/12.3 是只统计非 EOS 的旧口径）。
- **TPS**：HumanEval 59.5（native 52.3，+14%）；GSM8K 正常应在 49 左右 ¹；
  MBPP/MATH 的 legacy 协议不抑制 EOS，画布只有 ~20% 是非 EOS token，
  而 TPF/TPS 的分子只统计非 EOS token（MBPP：0.49 = 2.44 × 103/512），
  所以数值塌缩。EOS 填充本身仍以同样的 ~2.4 token/forward 推进，并非
  “一个链步一个 token”。要比较吞吐，应在 MBPP/MATH 上改用
  `suppress_eos`。
- **与已删除的旧 self-spec 对比**：旧实现是先无条件提交整批过阈值决策再
  验证 K 条草稿的 SGLang 风格，TPF 3.15–3.49；SCSD 每轮只验证窗口链、
  每行复制整份 KV cache，TPF 更低，因此 TPS 更低但精度更高。
- 100 题子集上的 K 扫描（GSM8K/HumanEval）：K=4 → 49.3/59.9 TPS、
  Steps 207.6/210.4；K=5 → 45.9/59.6 TPS、Steps 201.2/200.0。K=5 无收益，
  故保留 K=4。

¹ GSM8K 全量评测期间同机其他租户持续占卡，单题均耗时 17.3s（正常
~10.4s），TPS 因此只有 29.5；Acc 与 Steps 不受影响。该 cell 可在空闲
GPU 上用 `--resume` 重跑刷新 TPS。

³ MBPP/MATH 仍为旧的 `gsm8k_cot` 协议（`--no-suppress-eos`），不能与
GSM8K/HumanEval 直接混比。⁵ MBPP 已按 §6.4 的 sanitize 规则重打分
（+3pp，未重跑模型）。

当前配置统一为 `length=512`、`block_length=32`；LLaDA 与 Dream 都使用
confidence_threshold + dual cache（对应 `eval_llada.py` 与 `eval.py` 的
`use_cache=True, dual_cache=True`），Vanilla 使用各模型原始采样器且不带
cache。Dream 的 Instruct 协议（EOS 抑制、逐数据集阈值、lm-eval 逐文档
5-shot）是复现参考表 TPS/Steps 的必要条件，细节见 §6.3 与
`benchmarks/README.md`。

`metrics.json` 中的 `steps` 为平均 forward 次数（NFE）；TPS 为**聚合口径**
（Σ有效 token / Σ生成时间，排除 EOS），`summarize.py` 输出
`TPS↑ / Steps↓ / Acc.↑ / Speedup` 表格，Speedup 相对同数据集 Vanilla。
长跑评测统一用 `benchmarks/scripts/run_detached.sh`（setsid + nohup）启动，
避免随会话结束被杀。
