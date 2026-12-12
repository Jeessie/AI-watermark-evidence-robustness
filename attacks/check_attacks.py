"""Validate B output contract and summarize quality by source and strength."""
import argparse
import json
import os
from pathlib import Path
from collections import Counter, defaultdict
from statistics import mean, median

B_DIR = Path(__file__).resolve().parent
ROOT = B_DIR.parent
os.environ.setdefault('HF_HOME', str(B_DIR.parent / '.cache/huggingface'))


def _round_candidate_outcomes(row):
    """Pool the per-round candidate tallies the adaptive attack records."""
    tally = Counter()
    for entry in row.get('rounds') or []:
        if isinstance(entry, dict):
            tally.update(entry.get('candidate_outcomes') or {})
    return tally


REQUIRED_FIELDS = ('id', 'source', 'attack_frac', 'text', 'token_ids', 'prompt_ids',
                   'n_sent', 'n_paraphrased', 'sim', 'token_edit_ratio', 'len_ratio', 'valid')


class ContractError(ValueError):
    """An attacked row does not satisfy docs/contracts/data_schema.md §5."""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('paths', nargs='*', default=[str(ROOT / 'data/attacked_wm.jsonl'), str(ROOT / 'data/attacked_human.jsonl')])
    ap.add_argument('--verify-tokens', action='store_true')
    ap.add_argument('--candidate-outcomes', action='store_true', help='Report candidate rejection rates by backend')
    args = ap.parse_args()
    tokenizer = None
    if args.verify_tokens:
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B', local_files_only=True)
    groups = defaultdict(list)
    documents = defaultdict(dict)
    for path in args.paths:
        # Attacks carry UTF-8 prose; the locale codec (cp936 on Windows) breaks on it.
        with open(path, encoding='utf-8') as f:
            for line in f:
                row = json.loads(line)
                missing = [field for field in REQUIRED_FIELDS if field not in row]
                if missing:
                    kind = 'adaptive' if row.get('rounds') else 'controlled'
                    raise ContractError(
                        f"{path}: {kind} record {row.get('id')!r} is missing "
                        f"{', '.join(missing)}; every attacked row must carry the shared "
                        f"schema fields")
                assert row['prompt_ids'] and row['token_ids']
                assert len(row['paraphrased_indices']) == row['n_paraphrased']
                if tokenizer is not None:
                    assert tokenizer(row['text'], add_special_tokens=False)['input_ids'] == row['token_ids'], row['id']
                backend = row.get('attack_config', {}).get('backend', 'midterm')
                family = row.get('watermark_family', 'kgw')
                experiment = row.get('config_hash') if backend != 'midterm' else None
                group = backend, family, experiment or '', row['source']
                key = (*group, row['id'])
                frac = row['attack_frac']
                assert frac not in documents[key], f'duplicate {key} {frac}'
                documents[key][frac] = set(row['paraphrased_indices'])
                groups[(*group, frac)].append(row)
    for key, versions in documents.items():
        assert set(versions) == {0.25, 0.5, 1.0}, f'incomplete {key}'
        assert versions[0.25] <= versions[0.5] <= versions[1.0], key
    summary = []
    for (backend, family, experiment, source, frac), rows in sorted(groups.items()):
        entry = dict(backend=backend, watermark_family=family, experiment=experiment or None,
            source=source, attack_frac=frac, n=len(rows),
            valid=sum(r['valid'] for r in rows),
            **{key: mean(r[key] for r in rows) for key in ('sim', 'token_edit_ratio', 'len_ratio', 'actual_attack_frac')})
        if all('n_eligible' in row for row in rows):
            eligible = sum(row['n_eligible'] for row in rows)
            rewritten = sum(row['n_paraphrased'] for row in rows)
            entry.update(eligible_sentences=eligible, rewritten_sentences=rewritten,
                         pooled_actual_attack_frac=rewritten / max(1, eligible))
        measured = [row for row in rows if 'skipped_tail_tokens' in row]
        if measured:
            tail_lengths = [row['skipped_tail_tokens'] for row in measured]
            tail_fractions = [row['skipped_tail_token_frac'] for row in measured]
            entry.update(tail_metrics_n=len(measured),
                         docs_with_skipped_tail=sum(length > 0 for length in tail_lengths),
                         mean_skipped_tail_tokens=mean(tail_lengths),
                         median_skipped_tail_tokens=median(tail_lengths),
                         max_skipped_tail_tokens=max(tail_lengths),
                         mean_skipped_tail_token_frac=mean(tail_fractions),
                         max_skipped_tail_token_frac=max(tail_fractions),
                         mean_token_kept=mean(row['token_kept'] for row in measured))
        if args.candidate_outcomes:
            tally = Counter()
            for row in rows:
                # Controlled rows keep one document-level tally; the adaptive attack keeps
                # one per round. Both are candidate outcomes, so read both rather than
                # reporting `null` for a file that plainly carries the field.
                tally.update(row.get('candidate_outcomes')
                             or _round_candidate_outcomes(row))
            total = sum(tally.values())
            entry['candidate_counts'] = dict(sorted(tally.items())) if total else None
            entry['candidate_rates'] = {k: v / total for k, v in sorted(tally.items())} if total else None
        summary.append(entry)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
