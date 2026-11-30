# SynthID n5 controlled cloud run

- Input: `data/wm_synthid_n5.jsonl`
- Output: `attacked_synthid_n5_flash_wm.jsonl`
- 200 documents x 3 nested fractions = 600 rows, all `valid = true`.
- Model: `deepseek-v4.1-flash` through a third-party OpenAI-compatible endpoint.
  The provider URL is withheld from the published JSONL; `attack_config.api_base` is
  `<redacted>`.
- `reasoning_effort = "none"`; the provider reported zero reasoning tokens.
- Three candidates per eligible sentence, temperature 0.7, top-p 1.0, MiniLM + NLI gates.
- 10,965 requests; 1,034,240 prompt tokens; 363,536 completion tokens; about $0.75 at
  $0.30/M input and $1.20/M output.
- `config_hash` and the attack rows were produced together. The redacted `out_dir`,
  `output_tag` and `api_base` fields are provenance labels, not inputs to the H3 scoring.

Quality and H3 results: `results/h3/attacks/synthid_n5_controlled/`.
