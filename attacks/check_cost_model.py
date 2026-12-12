"""Verify the attack run against the cost model the SynthID plan assumes.

The plan fixes two things that are invisible in the attacked JSONL unless something checks
them: the model/snapshot, and ``reasoning_effort = "none"``. It also says the full run must
not start until a pilot shows ``reasoning_tokens = 0``. Those are cheap checks and expensive
mistakes, so they are executable rather than prose.

  python attacks/check_cost_model.py usage data/attack_pilot_openai/paraphrase_cache.jsonl \
      --require-zero-reasoning
  python attacks/check_cost_model.py config \
      data/attack_final/deepseek_official/attacked_synthid_n5_deepseek_official_wm.jsonl \
      data/attack_final/deepseek_official/attacked_synthid_n2_deepseek_official_wm.jsonl

Exit codes: 0 the claim holds, 2 the claim is violated, 1 the inputs are unusable.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

# Providers spell the same quantity differently; read every spelling we have seen.
REASONING_PATHS = (("reasoning_tokens",),
                   ("completion_tokens_details", "reasoning_tokens"),
                   ("reasoning",),
                   ("output_tokens_details", "reasoning_tokens"))
# Fields that define which model and which thinking budget produced a row.
IDENTITY_FIELDS = ("backend", "model", "api_base", "reasoning_effort")


def reasoning_tokens(response):
    """Reasoning tokens the provider reported for one response, 0 when unreported."""
    usage = (response or {}).get("usage") or {}
    for path in REASONING_PATHS:
        value = usage
        for step in path:
            value = value.get(step) if isinstance(value, dict) else None
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return 0


def usage_rows(caches):
    """One row per cached response, with the model and the reasoning tokens it reported."""
    rows = []
    for cache in caches:
        path = Path(cache)
        if not path.is_file():
            raise SystemExit(f"cache not found: {path}")
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                entry = json.loads(line)
                request, response = entry.get("request") or {}, entry.get("response") or {}
                usage = response.get("usage") or {}
                rows.append({"cache": path.name, "line": line_no, "key": entry.get("key"),
                             "model": request.get("model"),
                             "reasoning_tokens": reasoning_tokens(response),
                             "prompt_tokens": usage.get("prompt_tokens", 0),
                             "completion_tokens": usage.get("completion_tokens", 0)})
    if not rows:
        raise SystemExit("no cached responses to check")
    return rows


def summarise_usage(rows):
    models = {}
    for row in rows:
        entry = models.setdefault(row["model"] or "<unknown>",
                                  {"requests": 0, "reasoning_tokens": 0,
                                   "prompt_tokens": 0, "completion_tokens": 0})
        entry["requests"] += 1
        for field in ("reasoning_tokens", "prompt_tokens", "completion_tokens"):
            entry[field] += int(row[field] or 0)
    return models


def command_usage(args):
    rows = usage_rows(args.cache)
    models = summarise_usage(rows)
    print(json.dumps({"models": models,
                      "requests": len(rows),
                      "reasoning_tokens": sum(int(r["reasoning_tokens"] or 0) for r in rows)},
                     indent=2, sort_keys=True))
    if not args.require_zero_reasoning:
        return 0
    offenders = [r for r in rows if int(r["reasoning_tokens"] or 0) > 0]
    if not offenders:
        print("OK: no request reported reasoning tokens", file=sys.stderr)
        return 0
    print(f"FAIL: {len(offenders)} request(s) reported reasoning tokens; the plan's cost model "
          f"assumes thinking is disabled. Disable it and rerun; do not reuse these rows.",
          file=sys.stderr)
    for row in offenders[:5]:
        print(f"  {row['cache']}:{row['line']} model={row['model']} "
              f"reasoning_tokens={row['reasoning_tokens']}", file=sys.stderr)
    return 2


def attack_configs(paths):
    """The attack configuration each attacked JSONL was written under."""
    found = {}
    for path in paths:
        path = Path(path)
        if not path.is_file():
            raise SystemExit(f"attacked file not found: {path}")
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                if not line.strip():
                    continue
                row = json.loads(line)
                config = row.get("attack_config")
                if not isinstance(config, dict):
                    raise SystemExit(f"{path}:{line_no}: no attack_config; provenance is missing")
                found[path.name] = {field: config.get(field) for field in IDENTITY_FIELDS}
                break
    return found


def command_config(args):
    configs = attack_configs(args.files)
    print(json.dumps(configs, indent=2, sort_keys=True))
    distinct = {json.dumps(value, sort_keys=True) for value in configs.values()}
    if len(distinct) == 1:
        print("OK: every file was produced by one model configuration", file=sys.stderr)
        return 0
    print("FAIL: these files disagree on model/backend/reasoning; the plan requires one frozen "
          "snapshot across every condition.", file=sys.stderr)
    return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    usage = sub.add_parser("usage", help="tally the token usage of cached requests")
    usage.add_argument("cache", nargs="+", help="paraphrase cache JSONL files")
    usage.add_argument("--require-zero-reasoning", action="store_true",
                       help="fail unless every cached response reported zero reasoning tokens")
    usage.set_defaults(func=command_usage)

    config = sub.add_parser("config", help="require one model configuration across runs")
    config.add_argument("files", nargs="+", help="attacked JSONL files")
    config.set_defaults(func=command_config)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
