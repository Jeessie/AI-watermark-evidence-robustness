# SynthID 官方 DeepSeek 重跑

本轮使用 DeepSeek 官方 API 的 `deepseek-flash`，对应 DeepSeek-V4.1-Flash-1017，请求设置 `reasoning_effort=none`。n5 controlled、n5 adaptive 和 n2 controlled 各使用原项目的 200 篇样本。两组 controlled 各有 25%、50%、100% 三个目标档，n5 adaptive 复用了同批 n5 controlled 的第一轮候选。 [DeepSeek 模型与价格](https://api-docs.deepseek.com/quick_start/pricing/)

三组共 1,400 条结果，全部通过质检。API 记录有 32,742 个成功响应，思考 token 为 0。按官方谷时单价估算，本轮改写共约 1.10 美元。 [API 用量](api_usage.json)

| 改写设置 | 平均句子覆盖率 | avg 在 600 token 内检出 | Betmix 在 600 token 内检出 | avg 首次达到 90% 的测试档位 |
| --- | ---: | ---: | ---: | ---: |
| n5 controlled 100% 目标档 | 93.5% | 195/200 | 192/200 | 500 |
| n5 adaptive 两轮 | 93.5% | 184/200 | 168/200 | 600 |
| n2 controlled 100% 目标档 | 92.9% | 200/200 | 200/200 | 150 |

检测使用 key 0、名义误判阈值 1% 和原始 token 长度。n5 adaptive 覆盖了同批 n5 controlled 100% 目标档改写过的句子，平均保留的原始 token 从 56.5% 降至 47.5%。 [检测汇总](detection_summary.csv) · [改写质量](rewrite_quality.csv) · [候选质检](controlled_quality.json)

完整表格包括各长度的检出率及检出所需的长度。 [检出率曲线数据](power_curve.csv) · [检测长度汇总](stopping.csv) · [运行清单和校验值](run_manifest.json)

## 用已保存的文本复跑检测

从仓库根目录运行以下命令，使用项目的 Python 环境。输入是 [三份改写 JSONL](../../../../data/attack_final/deepseek_official)，输出写入 `artifacts/h3_deepseek_official_replay/`。这一步在本地 CPU 上完成。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python - <<'PY'
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

from detection.run_h3 import evaluate_files
from scripts.run_h3_pipeline import build_jobs, extract_job, worker_init

out = Path("artifacts/h3_deepseek_official_replay")
attacks = Path("data/attack_final/deepseek_official")
families = ["synthid_n5", "synthid_n2"]
jobs, inputs, blockers = build_jobs(out, [0], families, ["wm", "human_test", "nowm"])
if blockers:
    raise SystemExit(blockers)
for family, cohort, filename in (
    ("n5", "controlled", "attacked_synthid_n5_deepseek_official_wm.jsonl"),
    ("n5", "adaptive", "attacked_adaptive_synthid_n5.jsonl"),
    ("n2", "controlled", "attacked_synthid_n2_deepseek_official_wm.jsonl"),
):
    score = out / "scores" / f"synthid_{family}_k00_{cohort}.jsonl"
    jobs.append((f"synthid_{family}", cohort, attacks / filename,
                 Path(f"configs/SynthID_m30_{family}.json"), 0, score, None))
    inputs.append(("attacked", score))

with ProcessPoolExecutor(max_workers=4, initializer=worker_init) as pool:
    for path, count, state in pool.map(extract_job, jobs):
        print(state, path, count, flush=True)
protocol = json.loads(Path("configs/h3_detector.json").read_text())
evaluate_files(inputs, out / "tables", protocol, workers=4, dedup=protocol["dedup"])
PY
```

## Full reviewed tables

The inline script above is kept for provenance. The same run is now reproducible through the
normal pipeline, which uses the official DeepSeek paths by default:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -B scripts/run_h3_pipeline.py \
    --families synthid_n5 synthid_n2 \
    --cohorts human_test nowm wm controlled adaptive \
    --keys 0 --workers 8 --out artifacts/h3_official
```

Reviewed copies live in `full/`:

| File | Contents |
| --- | --- |
| `full/stopping.csv` | 390 rows: family x condition x detector x alpha, with censoring |
| `full/power_curve.csv` | raw-token detection rates at every tested budget |
| `full/fpr_key0_bootstrap.csv` | key-0 human/nowm nominal FPR, single-key interval |
| `full/run_manifest.json` | protocol, input hashes, exclusions, limits |

The full run reproduces the published summary: n5 controlled 100% gives `avg` 195/200 and
Betmix 192/200 by 600 raw tokens; n5 adaptive gives 184/200 and 168/200; n2 controlled 100%
gives 200/200 for both. Key-0 nominal FPR is near zero; the 20-key panel in
`results/h3/tables/fpr_key_bootstrap.csv` remains the correct source for a mean over keys.

Signal retention and the deployment table consume the score caches from this run:

```bash
.venv/bin/python detection/signal_retention.py \
    --clean artifacts/h3_official/scores/synthid_n5_k00_wm.jsonl \
    --attacked artifacts/h3_official/scores/synthid_n5_k00_controlled.jsonl \
               artifacts/h3_official/scores/synthid_n5_k00_adaptive.jsonl \
    --out results/signal_retention.csv --summary results/signal_retention_summary.csv

.venv/bin/python scripts/build_deployment_table.py
```
