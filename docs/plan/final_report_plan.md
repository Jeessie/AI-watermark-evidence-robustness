# CSCI 544 Group 4 Final Report 执行计划与六人分工方案

> **项目名称**：*When Does AI-Watermark Evidence Hold Up? How Much Text Is Needed to Prove a Watermark Survives Rewriting*
>
> **代码仓库**：[Jeessie/AI-watermark-evidence-robustness](https://github.com/Jeessie/AI-watermark-evidence-robustness)
>
> **目标交付**：CSCI 544 Final Report（8 页单倍行距正文，10pt 字体；含附录与参考文献最高 15 页）
>
> **仓库位置**：本文件位于 `docs/plan/final_report_plan.md`；当前路径、完成状态和阻塞项以 [tracker.md](tracker.md) 与根目录 [README](../../README.md) 为准。

## 1. 当前基线与 Midterm 到 Final 的核心缺口

截至 Midterm，团队已完成 M1（KGW 生成、嵌套改写、`detection/` 检测与统计评估管线）以及 `kgw_cpu.py` 的跨 GPU 绿名单一致性修复。对照 Midterm Report 承诺的 **M2a / M2b / M2c**、教授反馈以及 Final Report 评分要求，以下 5 个缺口必须在终稿前全部补齐：

1. **统计校准样本量不足（M2a）**：500 条人类文本在 $\alpha=0.01$ 下 `Betmix` 的实证 FPR 为 4/500（0.8%），但 95% Wilson CI 为 `0.31%–2.04%`，上限超过 1%。需要扩容负样本集、将 6-key scan 扩至 **20-key scan**，并引入 **document-clustered bootstrap CI** 修正文档复用导致的区间偏窄问题。

2. **缺少第二套水印与强自适应对手（M2b）**：中期仅评估了 KGW 与较弱的 `Qwen2.5-1.5B-Instruct` 改写。需要接入生产级无失真水印 **SynthID-Text**，并引入**自适应/检测器感知攻击**（Adaptive, Detector-Aware Adversary）。

3. **100% 档改写实际覆盖率仅 68.6%**：当前 `attacks/attack.py` 受限于本地 1.5B 模型能力、单次重试和死板的数字字符串匹配，导致名义 100% 改写实际仅成功改写 68.6% 的句子，且人工抽检发现少量语义反转漏网。

4. **阅读预算未对齐与 Signal Retention 缺失（M2c + 教授反馈）**：目前 e-process 停时按去重后的 bigram 位置计，fixed-$z$ 按原始 token 计，两者预算不对等；需要补齐**原始 raw token 口径**的停时与 $L^*$，完成第 4 节预告的 **Signal Retention ($R$)** 指标，并输出实用部署阈值表。

5. **未完整汇报的假设与文本一致性修正**：Midterm Table 1 中的 **Hypothesis 3**（`Betmix` vs. 通用 average e-process）与 **Hypothesis 4**（去重开/关消融 + 多 key 校准）尚缺完整量化汇报；同时需修正 Midterm 第 3 节（`Qwen2.5-1.5B`）与第 5 节（`Qwen2.5-1.5B-Instruct`）的模型名称不一致。

## 2. 全组前置接口冻结（开工前统一）

为了确保 6 人完全并行且下游代码无缝合流，开工前先冻结以下规范：

* **统一生成基座**：所有水印与无水印生成统一使用 `generate.py` 中的 `Qwen/Qwen2.5-1.5B`（`new_tokens=600`、`temperature=0.7`、`repetition_penalty=1.1`、`seed=123`、手动 left-padding）。

* **统一 `detection/` 中间 JSONL Schema**：扩展 `detection/extract_flags.py` 的输出格式，让 KGW 与 SynthID-Text 共用同一套 `eprocess.py` 与 `run_eval.py`：

| 字段名 | 类型 | 说明 |
| ----- | ----- | ----- |
| `doc_id` | `str` | 文档唯一标识（用于配对计算 Signal Retention 与按文档聚类 Bootstrap） |
| `watermark_family` | `str` | `"kgw"` 或 `"synthid"` |
| `key_id` | `int` | 密钥编号（`0`–`19`，支持 20-key scan） |
| `attack_type` | `str` | `"clean"` / `"nested_25"` / `"nested_50"` / `"nested_100"` / `"adaptive_proxy"` / `"adaptive_oracle"` / `"cross_llm_2round"` |
| `null_mean` | `float` | 原假设均值（KGW 为 `0.25`，SynthID-Text 为 `0.5`） |
| `scores` | `list[float]` | 逐 token 分数（KGW 为 `0/1` green flags；SynthID 为 $\bar{g}_t \in [0,1]$ 或加权 $\tilde{g}_t$） |
| `dedup_mask` | `list[bool]` | 逐 token 有效计分掩码（KGW 为 `first_occurrence`；SynthID 为非重复 $n$-gram `mask`） |
| `raw_len` | `int` | 原始文本总 token 数（用于原始 token 预算映射） |

## 3. 核心技术方案深化

### 3.1 SynthID-Text 接入与 E-Process 适配

* **生成配置**：基于官方 [google-deepmind/synthid-text](https://github.com/google-deepmind/synthid-text) 或 [Hugging Face Transformers 的 SynthID-Text 集成](https://huggingface.co/blog/synthid-text)（`SynthIDTextWatermarkingConfig` / `SynthIDLogitsProcessor`），主配置设定锦标赛层数 **`m = 30`**、**`ngram_len = 5`**，并额外增加一组 `ngram_len = 2` 对照组评估短上下文对改写的鲁棒性。选择 `m = 30` 同时呼应 [OpenReview 2025 对 SynthID-Text 的理论分析](https://openreview.net/forum?id=4AfWqR3quK)——该研究指出频繁主义均值检测在层数过多（如 >40 层）时会因方差累积导致 TPR 反而下降。

* **跨硬件确定性**：对标 `scripts/verify_kgw.py`，编写 `scripts/verify_synthid.py` 对 `compute_g_values_and_mask()` 输出生成 `g_values_md5`，在 CARC 不同 GPU（P100 / V100 / A40）与 CPU 上交叉验证结果完全一致。

* **零训练 Betmix E-Process 适配**：直接提取每个有效位置（`mask == 1`）的 $m$ 个二值 $g$-value：$g_{t,1}, \dots, g_{t,m} \in \{0, 1\}$。在原假设 $H_0$ 下，每个 $g_{t,\ell}$ 期望为 $0.5$，因此单 token 均值 $\bar{g}_t = \frac{1}{m}\sum_{\ell=1}^{m} g_{t,\ell} \in [0,1]$ 满足 $\mathbb{E}_{H_0}[\bar{g}_t \mid \mathcal{F}_{t-1}] = 0.5$。可直接套用有界均值 mixture betting e-process（投注权重 $\lambda_j \in (0, 2)$）：

  $$
  M_t = \frac{1}{J}\sum_{j=1}^{J}\prod_{s=1}^{t}\left[1 + \lambda_j(\bar{g}_s - 0.5)\right], \quad J = 200
  $$

* **加权层对比**：由于锦标赛深层可用熵逐渐耗尽、水印信号衰减，同步实现**前层高权重衰减版** $\tilde{g}_t = \sum_{\ell=1}^{m} w_\ell g_{t,\ell}$（$\sum w_\ell = 1$，在 $H_0$ 下仍严格满足期望为 $0.5$），并与官方无训练 `FrequentistDetector`（精确二项检验）及 peeking 基线对比。

### 3.2 修复 68.6% 改写覆盖率的完整方案（改造 `attacks/attack.py`）

1. **改用云端大模型 API + 严格可复现缓存**：将 `attacks/attack.py` 的改写后端从本地 `Qwen/Qwen2.5-1.5B-Instruct` 切换为**云端大模型 API**（不绑定单一厂商，按预算选用主流轻量高速商用模型 API），并通过以下工程规范保障论文可复现性：
   * 锁定具体的 **API 模型快照版本号**（model snapshot ID）、`temperature`、`top_p` 与系统指令模板（显式要求：仅输出改写后的单句、禁止换行或解释性套话、保留所有关键数字与事实）。
   * 实现异步并发/批处理调用、指数退避重试，并将所有原始 API 响应落盘缓存（`data/paraphrase_cache.jsonl`），支持断点续跑且后续重复评测零额外费用、零漂移。

2. **单次重试改为 Best-of-$N$ 候选优选（$N=3\text{–}5$）**：对每个待改写句子请求 $N$ 个候选（搭配 2–3 套轻量改写指令变体，参考 [TSAPA (ACL 2026 Findings)](https://aclanthology.org/2026.findings-acl.459.pdf) 的多样化提示策略），在通过全部质检的候选中选取 **`token_edit_ratio` 最高**的一条，既把 100% 档实际句子覆盖率稳定推升至 **90%–98%**，又防止模型靠极小词面改动蒙混过关。

3. **修复 `clean()` 的数字误杀**：将精确字符串比对改为**规范化数值等价比对**（去除千分位逗号、映射常见英文数词与阿拉伯数字如 `ten` $\leftrightarrow$ `10`、`first` $\leftrightarrow$ `1st`），仅在真实数值缺失或篡改时拒收。

4. **双层语义质检 + 拒收归因统计**：在 `all-MiniLM-L6-v2 >= 0.75` 基础上增加**双向 NLI 校验**（如 `cross-encoder/nli-deberta-v3-base`，拦截高余弦相似度但语义反转的样本）或 `BERTScore`；在 `attacks/check_attacks.py` 中记录每条过滤规则的拒收占比（`identical / newline / incomplete / word_ratio / num_drift / low_sim / nli_fail`），形成“本地 1.5B-retry1 vs. 云端 API-Best-of-$N$”的可量化对照。

## 4. 六人详细研发与 Final Report 分工

全员聚焦核心实验、代码交付与对应章节撰写（每人自产本模块的图与表，不单独设置画图岗或 PPT 岗）：

| 成员 | 核心模块 | 改动 / 新建文件 | 关键交付物 | 负责 Final Report 章节 |
| ----- | ----- | ----- | ----- | ----- |
| **成员 1** | 统计校准与规模扩展（M2a） | `prepare_data.py`, `generate.py`, `configs/keys_20.json`, `detection/run_eval.py` | 2,000 人类对照集、300 无水印模型输出、20-key 扫描、Document-Clustered Bootstrap CI、1000/1000 切分的 out-of-sample `alpha_match`、去重消融 | Experimental Setup、Calibration & Hypothesis 1 / 4 Results |
| **成员 2** | SynthID-Text 生成与确定性（M2b 水印侧） | `configs/SynthID_m30_n5.json`, `configs/SynthID_m30_n2.json`, `generate_synthid.py`, `scripts/verify_synthid.py`, `scripts/run_generate_synthid.slurm` | SynthID-Text（`m=30, ngram_len=5` 主集及 `ngram_len=2` 消融集）200 条水印文本、跨 GPU/CPU `g_values_md5` 校验日志 | Methodology（SynthID-Text 集成与复现性） |
| **成员 3** | 统一 E-Process 检测器（M2b 检测侧） | `detection/extract_synthid_scores.py`, `detection/eprocess.py`, `detection/selftest_sim.py` | SynthID 逐 token 分数抽取器、泛化版 `eprocess_bet` / `eprocess_bet_mix`（等权 vs. 衰减层权重）、`FrequentistDetector` 与 peeking 基线、Hypothesis 3 全量对比 | Methodology（E-Process 适配）& Hypothesis 3 Results |
| **成员 4** | 改写管线修复与语义质控（M2b 常规攻击） | `attacks/attack.py`, `attacks/check_attacks.py`, `attacks/run_attack.sh`, `docs/reports/attack_results.md` | 升级版云端大模型 API + 响应缓存 + Best-of-$N$ + 规范化数字 + 双向 NLI 改写管线、拒收归因表、KGW & SynthID & 人类对照组 $\ge 90\%$ 覆盖率嵌套改写集、人工抽检报告 | Controlled Paraphrasing Fix & Semantic Quality Audit |
| **成员 5** | 自适应 / 检测器感知攻击（M2b 强对抗侧） | `attacks/adaptive_attack.py`, `attacks/run_adaptive_attack.sh` | A1 多目标迭代搜索攻击（基于云端大模型 API 的黑盒高编辑率代理 + 白盒检测器上界，参考 TSAPA）与 A2 跨模型两轮段落改写（呼应 RLCracker 分布偏移），跑通 KGW & SynthID 压力测试 | Adaptive & Detector-Aware Adversary Results |
| **成员 6** | 原始 Token 对齐、Signal Retention 与统稿（M2c） | `detection/run_eval.py`, `detection/deployment_table.py`, Final Report LaTeX 工程 | `raw_tokens` 停时映射、跨水印 Signal Retention $R$ 计算、实用部署指南表（按水印/攻击/$\alpha$ 汇总 $L^*_{\text{raw}}$）、2025–2026 文献更新与 8 页正文统稿 | Introduction、Related Work、Hypothesis 2 / Deployment Guidelines、Discussion & Future Work |

### 各成员验收标准明细

* **成员 1 验收**：在 2,000 条人类文本 × 20 keys 下，产出带 `doc_id` 聚类 Bootstrap 95% CI 的 `results/task1/fpr_20key_bootstrap.csv`，验证 $\alpha=0.01$ 时 CI 宽度显著收窄；产出独立校准/测试切分的 `results/task1/alpha_match_oos.csv` 与去重开/关对比表。

* **成员 2 验收**：`data/wm_synthid_n5.jsonl` 与 `data/wm_synthid_n2.jsonl` 均完成 200 条 600-token 生成；`scripts/verify_synthid.py` 在至少两种不同硬件（如 CPU 与 A40/V100）上输出完全相同的 `g_values_md5`。

* **成员 3 验收**：`selftest_sim.py` 在合成 `Binomial(30, 0.5)/30` 零假设下验证 SynthID `Betmix` 实证 FPR $\le \alpha$；在 KGW 和 SynthID 上输出 `Betmix`（含衰减权重版）对比 `eprocess_wadapt_mix` / `eprocess_weight_adaptive` / `eprocess_nonadaptive` 的停时分位数与未检出率。

* **成员 4 验收**：新版 `attacks/attack.py`（云端大模型 API 后端）在 100% 目标档达到 $\ge 90\%$ 实际句子覆盖率，且完整落盘 `data/paraphrase_cache.jsonl` 与 API 版本号记录；输出“本地 1.5B-retry1 vs. 云端 API-Best-of-$N$”拒收归因对比表；完成 60–100 条人工抽检并更新 `configs/attack_manual_review.json`。

* **成员 5 验收**：产出 `data/attacked_adaptive_kgw.jsonl` 与 `data/attacked_adaptive_synthid.jsonl`（含黑盒代理、白盒上界与跨模型两轮改写），附 `detection/attack_strength.py` 的 `token_kept` / `unigram_new` 与语义保真度统计，明确区分“$L^*$ 升高”与“600 token 内失效”的边界。

* **成员 6 验收**：`run_eval.py` 同时输出 `dedup_positions` 与 `raw_tokens` 两套口径的 `power_curve.csv`、`stopping.csv` 和 `attack.csv`；生成 `results/signal_retention.csv`（计算 $R = \frac{q_{\text{attack}}-\mu_0}{q_{\text{clean}}-\mu_0}$）与 `results/deployment_table.csv`；完成 8 页正文（无模型名笔误、全图表自解释）+ 附录定稿。

## 5. 三阶段并行排期（防阻塞）

| 阶段 | 时间窗口 | 并行工作流 | 依赖与交接点 |
| ----- | ----- | ----- | ----- |
| **Phase 1：基础构建与零阻塞开发** | 第 1–4 天 | 成员 1 扩完 2,000 人类 + 300 无水印与 `keys_20.json`；成员 2 跑完 SynthID 生成与确定性验证；成员 4 完成 `attacks/attack.py` 云端 API 改造并在 KGW 上验证覆盖率 $\ge 90\%$；成员 3、5、6 直接基于合成数据与中期 KGW 数据写完各自代码并跑通单元测试 | 第 4 天末冻结接口与新版 `attacks/attack.py`、SynthID 干净数据集 |
| **Phase 2：全量交叉跑数** | 第 5–8 天 | 成员 4 与成员 5 在 SynthID 数据上跑完常规嵌套改写与自适应攻击；成员 1 与成员 3 对全量 KGW + SynthID（干净、常规、自适应、2,000 人类、300 无水印）跑完 20-key 校准与全部检测器；成员 6 运行 `run_eval.py` 一键产出全套终版 CSV 与部署指南表 | 第 8 天末锁定全部实验数字与 CSV 结果 |
| **Phase 3：并行撰写与 8 页统稿** | 第 9–12 天 | 6 人各自将负责章节及本模块图/表写入共享 LaTeX 工程；成员 6 统一全篇叙事、修正术语一致性、将超参表 / 20-key 明细 / 人工抽检案例移入 Appendix，严格把控 8 页正文 + 总长 $\le 15$ 页 | 第 12 天完成 Final Report 终稿校对 |

## 6. 2025–2026 前沿参考文献清单（补充进 Related Work）

按论文三条主线整理，重点标出中期报告尚未覆盖的新文献：

### 在线 / Anytime-Valid 水印检测与上下文耦合

* **Su, Wang, & Zhao (2026)** — [Online LLM Watermark Detection via E-Processes (arXiv:2602.14286, v4 Apr 2026)](https://arxiv.org/abs/2602.14286)：中期已引；提出统一 e-process 与 online Grenander 校准，但聚焦 Gumbel-max。

* **Huang et al. (Feb 2026)** — [Towards Anytime-Valid Statistical Watermarking (arXiv:2602.17608)](https://arxiv.org/abs/2602.17608)：中期已引；提出 Anchored E-Watermarking，依赖 anchor distribution $p_0$，相比 Bonferroni 节省 13–15% token。

* **Luo et al. (Jul 2026)** — [Efficient Online LLM Watermark Detection via Rao–Blackwellized E-Processes (arXiv:2607.21958)](https://arxiv.org/html/2607.21958v1)：中期已引；针对 Gumbel-max 实现 $O(1)$ 状态递归在线更新。

* **新增：SOLO (Nov 2026)** — [SOLO: Towards Sample-Faithful and Detectable LLM Watermarking (arXiv:2611.34190)](https://arxiv.org/html/2611.34190v1)：揭示固定密钥下重复 $n$-gram 上下文（template funnels）如何破坏 Gumbel-max 与 SynthID-Text 的独立性假设，直接为你们的重复上下文去重与 document-clustered bootstrap 提供最新理论支撑。

### SynthID-Text 理论分析与抗改写评估

* **新增：SynGuard (TrustCom 2025)** — [Robustness Assessment and Enhancement of Text Watermarking for Google's SynthID (arXiv:2508.20228)](https://arxiv.org/abs/2508.20228)：首次系统评估 SynthID-Text 在改写、同义替换、复制粘贴与回译下的鲁棒性，指出轻度改写与回译即可显著拉低其检测率。

* **新增：SynthID-Text 理论分析 (OpenReview, Sep 2025)** — [On Google's LLM Watermarking System: Theoretical Analysis and...](https://openreview.net/forum?id=4AfWqR3quK)：理论分析 SynthID-Text 频繁主义均值检测随锦标赛层数增加出现的方差累积与功率衰减问题，支撑你们的 `m=30` 选择与衰减层权重设计。

* **新增：句子级/语义抗改写趋势 (Oct–Nov 2026)** — [Know the Design, Pick the Attack: Sentence-Keyed Watermarks (arXiv:2611.34505)](https://arxiv.org/html/2611.34505v1) 与 [Semantic Behavioral Watermarking (arXiv:2610.08668)](https://arxiv.org/abs/2610.08668)：体现 2026 年底社区向语义/行为级抗改写水印演进的趋势，适合在 Related Work 与 Future Work 中界定词元级水印（KGW、SynthID-Text）的适用边界。

### 自适应 / 检测器感知改写攻击

* **新增：Zhao et al. (ACL 2026 Findings)** — [The Mark Fades: Adaptive Evolutionary Paraphrase-based Attack against LLM Watermarks (TSAPA)](https://aclanthology.org/2026.findings-acl.459.pdf)：将水印擦除建模为“去除效果 + BERTScore 语义保真”的多目标进化搜索，在保持 0.73–0.77 BERTScore 下实现接近 100% 攻击成功率。

* **补全引用：RLCracker (OpenReview, Sep 2025)** — [RLCracker: Exposing the Vulnerability of LLM Watermarks with Adaptive Attacks](https://openreview.net/forum?id=iuebm4vXuI)：通过拉大与水印分布的 KL 散度、贴近无水印参考分布实现自适应擦除（中期 M2b 提及但未收入参考文献，终稿需补全）。

## 7. CSCI 544 Final Report 评分要求逐项核对表

提交 8 页正文（10pt 单倍行距，含附录/参考文献 $\le 15$ 页）前，逐条打勾确认：

* [ ] **What were you trying to do?**（Introduction 首段完全不使用专业术语清晰陈述目标）

* [ ] **Who cares? What difference will it make?**（明确说明对取证误判、AI 开发者与监管的实际意义，并给出实用最小文本长度部署表）

* [ ] **How is it done today & limits of current practice?**（覆盖固定长度 $z$-test、peeking 假阳性膨胀、现有 e-process 仅测 Gumbel-max 且缺人类文本校准与分级改写评估）

* [ ] **What is new & why did you think it would succeed?**（KGW + SynthID-Text 的 Betmix 适配、跨硬件确定性修复、原始 token 口径与 Signal Retention $R$）

* [ ] **How did you conduct experiments, test hypotheses, and evaluate quality?**（4 条假设逐一对应实验与指标；明确汇报 68.6% $\to$ 90%+ 改写修复、双向 NLI 与人工语义审计结果）

* [ ] **What are the results, discoveries, and were hypotheses supported?**（逐条明确判定 H1–H4 是否成立，附带 20-key + Document-Clustered Bootstrap CI）

* [ ] **Main takeaways, what would you do next, and what new questions arise?**（结合 2026 年底语义/句子级水印与自适应攻击趋势，提出后续研究问题）

* [ ] **回应 Midterm 反馈**：所有正文图表均有自解释图例与 caption；补充了原始 token 停时报告；更新了 2025–2026 文献定位。