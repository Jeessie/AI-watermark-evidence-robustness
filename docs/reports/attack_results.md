# 改写攻击结果

> **状态说明。** 下面的 midterm 段（2026-10-15，本地 `Qwen2.5-1.5B-Instruct` 三档攻击）仍然有效，作为基线保留。Final 阶段的云端改写（固定 `gpt-5.4-mini-2026-03-17` 快照、Best-of-3、数字等价比对、双向 NLI）已经跑完 KGW 的 200 篇，见「Final 阶段复现实验」及其后的结果。**尚未完成**：200 篇人类对照的云端全量、与本地 1.5B-retry1 的拒收归因对比、60–100 条人工抽检。SynthID 的 n5 controlled/adaptive 和 n2 controlled 已在官方 DeepSeek 重跑中完成，见 [synthid_deepseek_official](../../results/h3/attacks/synthid_deepseek_official/README.md)。进度以 [tracker](../plan/tracker.md) 为准。

2026-10-15 使用 A 组新版 CPU green list 的 `data/wm.jsonl` 重跑 200 篇水印文本的三档嵌套攻击。人类原文未变，沿用前 200 篇的人类攻击结果。攻击模型为 Qwen2.5-1.5B-Instruct，不加水印，temperature=0.7，seed=123，在 RTX 5090 上运行；本次水印攻击逐篇计时合计约 11.2 分钟。运行方式见 [attacks 运行说明](../../attacks/README.md)。

## 数据和质量

- `data/attacked_wm.jsonl`：600 条，588 条有效。
- `data/attacked_human.jsonl`：600 条，599 条有效。
- 合计 1200 条，1187 条有效。12 条水印记录因抽查发现明确语义变化而排除；1 条人类记录未通过自动过滤。无效记录仍保留，C 组应只使用 `valid=true`。

下表质量指标均值基于全部 200 条/档。

| 来源 | 名义改写比例 | 有效/总数 | 平均相似度 | 平均 token 编辑比例 | 平均实际改写句子比例 |
|---|---:|---:|---:|---:|---:|
| human | 25% | 199/200 | 0.980 | 0.110 | 0.186 |
| human | 50% | 200/200 | 0.969 | 0.208 | 0.353 |
| human | 100% | 200/200 | 0.949 | 0.421 | 0.692 |
| wm | 25% | 197/200 | 0.977 | 0.117 | 0.187 |
| wm | 50% | 196/200 | 0.964 | 0.227 | 0.354 |
| wm | 100% | 195/200 | 0.941 | 0.449 | 0.686 |

## 水印信号和检测结果

`sanity_attack.py` 已接入 A 组的 `patch_kgw_cpu`。新版原始水印 200 条全部检出，逐 token 指纹 `5d98d773dd` 与 A 组 README 一致，原有的检测环境不匹配问题已解决。

下表使用完整文本的原始、未去重 z-score，固定阈值为 z>4；攻击后的统计只包含有效记录。

| 名义改写比例 | 样本数 | 平均 green 比例 | 平均 z | 检出数 | 检出率 |
|---|---:|---:|---:|---:|---:|
| 未攻击 | 200 | 0.627 | 21.33 | 200 | 100.0% |
| 25% | 197 | 0.569 | 17.94 | 197 | 100.0% |
| 50% | 196 | 0.514 | 14.78 | 196 | 100.0% |
| 100% | 195 | 0.404 | 8.52 | 187 | 95.9% |

攻击越强，平均水印信号越弱，但本次最强档仍有 187/195 条（95.9%）超过 z=4，不能据此声称水印被完全消除。名义 100% 档实际平均成功改写约 68.6% 的完整句子，token 编辑比例约 44.9%，因为失败句子保留原文。

### 改写后人类文本的误报对照

改写模型未添加 KGW 水印，因此人类文本即使经过 AI 改写，也不应被判为带有这把 key 的水印。使用同一 CPU 绿名单补丁、完整文本、未去重 z-score 和固定阈值 z>4，结果如下；改写后的统计只包含有效记录。

| 名义改写比例 | 有效样本数 | 误检数（z>4） | 实测误报率 |
|---|---:|---:|---:|
| 未攻击 | 500 | 0 | 0.0% |
| 25% | 199 | 0 | 0.0% |
| 50% | 200 | 0 | 0.0% |
| 100% | 200 | 0 | 0.0% |

改写后合计 599 条有效记录中没有误报；全部 600 条（包括 1 条无效记录）也均未超过 z=4。三档改写来自同一批 200 篇文章，不是 599 篇独立文档。观察到零误报不代表真实误报率为零。

这里是 B9 检查结果，不代表已经验证 1% 误报率或 e-process 有效性。不同长度、去重、统一误报率及最小所需长度分析，以及固定长度、peeking、e-process 各自的误报率和置信区间，由 C 组完成。攻击文本自然变长或变短，不补齐、不截断；本次水印攻击长度为 435–661 token，因此上表中的水印检测结果也不是固定相同长度的公平比较。

## 验证和限制

全部 1200 条通过字段契约、三档完整性及无重复检查、改写位置嵌套、text 与 token_ids 精确对应、prompt_ids 与新版原记录一致、未改写片段（含末尾半句）保持不变的检查。

抽查新版前五篇水印文本，发现日期变化、最多三年变至少三年、事实关系变化等问题；13 条人工复核决定（12 拒绝、1 通过）见 `configs/attack_manual_review.json`，同一批决定也保存在 `data/attacked_wm.jsonl` 的 `manual_review` 字段。其余文本尚未逐篇人工复核，自动相似度不能证明语义完全不变。

质量汇总、逐条检测与运行日志是当时的本地产物（`logs/attack_*`），未随仓库分发；上表、拒收决定与攻击 JSONL 已入库。

旧版结果已清理。安装依赖见 `attacks/requirements-attack.txt`，本机 PyTorch 2.8.0+cu128、Transformers 4.46.3。

## Final 阶段复现实验

脚本默认使用当前环境的 `python3`，也可通过 `ATTACK_PYTHON` 指定解释器。
先用 KGW 和人类对照做小规模试跑。OpenAI 默认模型快照为
`gpt-5.4-mini-2026-03-17`。可在环境中设置 `OPENAI_API_KEY`，或放在 `attacks/.env`。

```bash
bash attacks/run_attack.sh pilot
bash attacks/run_attack.sh final
# 收到 n5 和 n2 原始数据后运行
bash attacks/run_attack.sh synthid
bash attacks/run_attack.sh check
```

完整操作见 [改写攻击指南](../guides/paraphrase_attacks.md)。

三档共用同一组通过语义质检的改写句子。实际覆盖率的分母是完整句子数。
逐篇记录另外给出 `skipped_tail_tokens`（分句器跳过的未完尾段 token 数）、
`skipped_tail_token_frac`（尾段 token 数除以重新分词的原文总 token 数）和
`token_kept`（用 SequenceMatcher 匹配到的原文 token 数除以原文总 token 数）。
尾段单独分词，三档共享同一个原文尾段值。
拒收比例的分母是该档选定句子的全部候选数，每个候选只记录首个拒收原因。
中期 JSONL 未记录拒收归因，因此需用相同输入重跑 local 基线来比较拒收比例。
云端响应缓存默认写入 `data/paraphrase_cache.jsonl`，包含请求参数和原始响应。
顺序运行各数据集可复用该缓存。

SynthID 运行时加上 `--watermark-family synthid --inputs <生成文件>`，
并为 ngram=5 和 ngram=2 分别指定不同的 `--output-tag`。
人工抽检用 `bash attacks/run_attack.sh review --original <原始 JSONL> --attacked <改写 JSONL>`，
按数据集和强度记录抽检数量、通过率与失败原因。

全量人类对照、与本地基线的拒收归因对照、人工抽检结果待补齐。SynthID 的 n5 controlled/adaptive 和 n2 controlled 已完成并发布在 `results/h3/attacks/synthid_deepseek_official/`。

### OpenAI 小规模试跑

使用 `gpt-5.4-mini-2026-03-17`、每句 3 个候选及 CPU 语义质检，试跑 KGW 和人类对照各 2 篇。
100% 档的文档平均实际覆盖率为 KGW 96.3%、人类 100%，分别改写 45/47 和 40/40 个完整句子。
全部 12 条档位输出通过文档级自动质检。100% 档有 128/141 个 KGW 候选和 116/120 个人类候选通过句子级质检。
这些数字仅用于验证管线。

### KGW 全量 OpenAI 一轮改写

在 200 篇 KGW 文档上复用已缓存的候选，在 CPU 上运行语义质检。三档共 600 条记录，全部通过文档级自动质检。

| 目标档 | 通过自动质检 | 实际句子覆盖率（按文档平均） | 改写 / 合格句子 | 平均 `token_kept` |
| --- | ---: | ---: | ---: | ---: |
| 25% | 200/200 | 26.0% | 1,152 / 4,492 | 91.4% |
| 50% | 200/200 | 49.1% | 2,193 / 4,492 | 83.5% |
| 100% | 200/200 | **95.5%** | 4,265 / 4,492 | 67.7% |

25% 档对每篇目标句数向上取整。100% 档按句子汇总的覆盖率为 94.9%，共有 11,801 / 13,476 个候选通过句子级质检（87.6%）。

未完尾段平均有 **22.7 tokens，占原文 3.78%**，中位数为 13 tokens。192/200 篇存在未完尾段，其中 6 篇至少有 100 tokens。
最长的尾段出现在 `c4_2890`（394 tokens，占原文 65.7%）。该篇 100% 档改写了全部合格句子，仍保留 89.8% 的原文 token。

产物见 [三档改写 JSONL](../../data/attack_final/openai/attacked_kgw_openai_wm.jsonl) 和 [质量与拒收汇总](../../results/attacks/controlled_kgw/quality_summary.json)。

```bash
HF_HUB_OFFLINE=1 ATTACK_PYTHON=.venv/bin/python bash attacks/run_attack.sh \
  --backend openai --cache-only --device cpu --limit 200 --inputs data/wm.jsonl \
  --out-dir data/attack_final/openai --cache data/paraphrase_cache.jsonl
ATTACK_PYTHON=.venv/bin/python bash attacks/run_attack.sh check \
  data/attack_final/openai/attacked_kgw_openai_wm.jsonl
```
