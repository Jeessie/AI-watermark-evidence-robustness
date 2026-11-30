# Member 3 -> Member 5 detector handoff

The detector is implemented and validated on real SynthID n5/n2 data. Its code is on
local branch `member3/unified-h3`, based on main `b1ba032`. It has not yet been published
to the shared remote. Use the Member 3 patch/package, or the branch after publication.
Main alone currently does not contain the complete Member 3 implementation.

## Which work can start

| Work | Detector dependency | Next action |
| --- | --- | --- |
| Controlled SynthID paraphrases (Member 4) | No detector needed for generation | Run the existing SynthID attack entry point |
| `adaptive_proxy` (Member 5) | No detector; current objective is token edit ratio | Use the already committed SynthID clean inputs |
| `adaptive_oracle` (Member 5) | Query the detector on each candidate | Obtain Member 3 code, connect the callback below to Member 5's search |
| `cross_llm_2round` (Member 5) | Detector used for evaluation | Implement the cross-model attack and return its output for scoring |

The existing `attacks/adaptive_attack.py` implements `adaptive_proxy`. It does not yet
implement detector-aware search. Receiving this detector supplies the scoring callback;
Member 5 still owns candidate search, quality gates and attack provenance.

## Detector-aware score callback

Run from the repository root. This needs torch/transformers for CPU g-values and SciPy
for the generic baseline adapter; it needs neither model generation nor an API call.
Pass continuation token IDs only, using the frozen generator's tokenizer. Use the same
`doc_id` for candidates of the same source document and the config matching n5 or n2.

```python
import json
import math
from pathlib import Path
import numpy as np

from detection.extract_synthid_scores import extract_records
from detection.run_h3 import record_curves
from detection.eprocess import first_cross

config = json.loads(Path("configs/SynthID_m30_n5.json").read_text(encoding="utf-8"))

def detector_score(doc_id, candidate_token_ids):
    row = {"id": doc_id, "doc_id": doc_id, "source": "wm",
           "token_ids": candidate_token_ids, "attack_type": "adaptive_oracle"}
    record = extract_records([row], config, key_id=0, attack_type="adaptive_oracle")[0]
    curves, _ = record_curves(record, methods=["betmix"], horizon=600)
    wealth = curves["betmix"]
    return {
        "log_peak_wealth": math.log(float(np.max(wealth))),
        "stop_raw": first_cross(wealth, alpha=0.01),
    }
```

Smaller `log_peak_wealth` means less evidence under this declared detector objective.
A `stop_raw` value means it crossed the threshold; `None` means no crossing within the
available 600-token budget. Optimize the peak, since a later fall in terminal wealth does
not undo an earlier rejection. This callback retains raw offset and context-dedup gaps.

If the attack targets `avg`, use `methods=["avg"]` and `curves["avg"]`, and record that
objective explicitly. The clean-text results do not rank Betmix above avg for SynthID.
For the decay objective, request `methods=["betmix"]` and use `curves["betmix_decay"]`.
Freeze the target method/weights/key/threshold before reporting the attack's results.

## Existing proxy command

In Member 5's configured attack environment:

```bash
bash attacks/run_adaptive_attack.sh \
  --input data/wm_synthid_n5.jsonl --watermark-family synthid \
  --out data/attacked_adaptive_synthid_n5.jsonl --device cuda --limit 200
```

Use the n2 input and a separate n2 output for that configuration. This is the current
detector-independent proxy attack, not an oracle-search implementation.

## Return to Member 3

Return JSONL with original `doc_id`, `prompt_ids`, attacked `token_ids` and text,
`watermark_family="synthid"`, configuration/key metadata, `attack_type`, `valid`, semantic
quality verdicts and attack configuration/cache provenance. Keep n5/n2 distinguishable.
Member 3 then extracts scores and runs the same frozen H3/FPR evaluation protocol.
