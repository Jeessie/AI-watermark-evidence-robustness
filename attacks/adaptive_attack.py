"""Iterative paraphrasing with a detector-independent token edit objective."""
import argparse
from collections import Counter
from difflib import SequenceMatcher
import hashlib
import json
from pathlib import Path

from attack import ROOT, complete, plan, read, render
from cloud_paraphrase import CloudParaphraser, STYLES, SYSTEM
from paraphrase_quality import BidirectionalNLI, accepted_candidates, document_similarity


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def proxy(row, client, similarity, nli, tokenizer, args):
    spans, eligible = plan(row['text'], args.seed, row['id'])
    originals = {i: spans[i].strip() for i in eligible}

    def encode(text):
        return tokenizer(text, add_special_tokens=False)['input_ids']

    tokens = {i: encode(text) for i, text in originals.items()}
    original_doc_ids = row.get('token_ids') or encode(row['text'])
    original_unigrams = set(original_doc_ids)
    replacements = {}
    scores = dict.fromkeys(eligible, 0.0)
    rounds = []
    active = eligible
    for _ in range(args.rounds):
        if not active:
            break
        proposals = client.candidates(originals | replacements, active)
        tally = Counter()
        improved = []
        for index in active:
            previous_score = scores[index]
            candidates, outcomes = accepted_candidates(
                originals[index], proposals[index], complete, similarity, nli, args)
            tally.update(outcomes)
            for candidate in candidates:
                score = 1 - SequenceMatcher(None, tokens[index], encode(candidate), autojunk=False).ratio()
                if score > scores[index]:
                    replacements[index] = candidate
                    scores[index] = score
            if scores[index] > previous_score:
                improved.append(index)
        text = render(spans, replacements)
        ids = encode(text)
        match = SequenceMatcher(None, original_doc_ids, ids, autojunk=False)
        kept = sum(block.size for block in match.get_matching_blocks()) / max(1, len(original_doc_ids))
        rounds.append(dict(attempted_sentences=len(active), improved_sentences=len(improved),
                           candidate_outcomes=dict(tally), token_kept=kept,
                           token_edit_ratio=1 - match.ratio()))
        active = improved

    text = render(spans, replacements)
    ids = encode(text)
    sim = document_similarity(row['text'], text, similarity) if replacements else 1.0
    ratio = len(ids) / max(1, len(original_doc_ids))
    unigrams = set(ids)
    # The shared attack schema puts candidate_outcomes on every attacked row; the adaptive
    # attack keeps per-round tallies, so the document-level tally is the sum of its rounds.
    outcomes = Counter()
    for entry in rounds:
        outcomes.update(entry['candidate_outcomes'])
    return dict(
        text=text, token_ids=ids, n_sent=len(spans), n_eligible=len(eligible),
        n_paraphrased=len(replacements),
        paraphrased_indices=sorted(replacements),
        actual_attack_frac=len(replacements) / max(1, len(eligible)),
        valid=bool(replacements and sim >= args.min_sim and 0.5 <= ratio <= 2),
        sim=sim, len_ratio=ratio, token_kept=rounds[-1]['token_kept'] if rounds else 1.0,
        token_edit_ratio=rounds[-1]['token_edit_ratio'] if rounds else 0.0,
        unigram_new=len(unigrams - original_unigrams) / max(1, len(unigrams)),
        passes=len(rounds), rounds=rounds, candidate_outcomes=dict(outcomes),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, default=ROOT / 'data/wm.jsonl')
    parser.add_argument('--out', type=Path, default=ROOT / 'data/attacked_adaptive_kgw.jsonl')
    parser.add_argument('--watermark-family', choices=['kgw', 'synthid'], default='kgw')
    parser.add_argument('--cache', type=Path, default=ROOT / 'data/paraphrase_cache.jsonl')
    parser.add_argument('--limit', type=int, default=200)
    parser.add_argument('--rounds', type=int, default=2)
    parser.add_argument('--candidates', type=int, choices=range(3, 6), default=3)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    parser.add_argument('--model', default='gpt-5.4-mini-2026-03-17')
    parser.add_argument('--backend', choices=('openai', 'cloud'), default='openai')
    parser.add_argument('--api-base', default='https://api.openai.com/v1')
    parser.add_argument('--api-key-env', default='OPENAI_API_KEY')
    parser.add_argument('--reasoning-effort', choices=('none', 'minimal', 'low', 'medium', 'high'),
                        help='Send this reasoning_effort value; use none for non-thinking rewriting')
    parser.add_argument('--min-sim', type=float, default=0.75)
    parser.add_argument('--similarity-model', default='sentence-transformers/all-MiniLM-L6-v2')
    parser.add_argument('--nli-model', default='cross-encoder/nli-deberta-v3-base')
    parser.add_argument('--tokenizer', default='Qwen/Qwen2.5-1.5B')
    parser.set_defaults(temperature=0.7, top_p=1.0, max_new_tokens=256)
    args = parser.parse_args()
    if min(args.limit, args.rounds, args.workers, args.batch_size) < 1:
        parser.error('limit, rounds, workers, and batch size must be positive')
    if args.watermark_family == 'synthid' and args.out == ROOT / 'data/attacked_adaptive_kgw.jsonl':
        parser.error('choose a separate --out path for SynthID')

    method = 'adaptive_proxy'
    config = {key: value for key, value in vars(args).items() if key not in {'cache', 'input', 'out', 'limit'}}
    config.update(attack_type=method, pipeline_version=2, prompt_templates={'system': SYSTEM, 'styles': STYLES})
    fingerprint = digest(config)
    originals = read(args.input)[:args.limit]
    if not originals or len({row['id'] for row in originals}) != len(originals):
        parser.error('input must contain at least one document and unique IDs')
    previous = {}
    if args.out.exists():
        for row in read(args.out):
            if row.get('config_hash') != fingerprint:
                parser.error('output configuration changed; choose a different --out path')
            previous[row['orig_id']] = row['original_hash']

    pending = []
    for row in originals:
        original_hash = digest(row)
        if row['id'] in previous:
            if original_hash != previous[row['id']]:
                parser.error(f"source document changed: {row['id']}")
        else:
            pending.append((row, original_hash))
    if not pending:
        print(f'All {len(originals)} documents already exist in {args.out}')
        return

    import torch
    from sentence_transformers import SentenceTransformer
    from transformers import AutoTokenizer

    if args.device == 'cuda' and not torch.cuda.is_available():
        parser.error('CUDA unavailable; use --device cpu for a pilot')
    client = CloudParaphraser(args)
    similarity = SentenceTransformer(args.similarity_model, device=args.device)
    nli = BidirectionalNLI(args.nli_model, args.device)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('a', encoding='utf-8') as stream:
        for row, original_hash in pending:
            result = proxy(row, client, similarity, nli, tokenizer, args)
            result.update(
                id=f"{row['id']}:{method}", orig_id=row['id'], doc_id=str(row.get('doc_id', row['id'])),
                original_hash=original_hash, source=row['source'], prompt_ids=row['prompt_ids'],
                attack_type=method, attacker=method, attack_frac=1.0,
                watermark_family=args.watermark_family, config_hash=fingerprint, attack_config=config,
            )
            stream.write(json.dumps(result, ensure_ascii=False) + '\n')
            stream.flush()
            print(f"{row['id']}: {result['n_paraphrased']}/{result['n_eligible']} rewritten, "
                  f"keep={result['token_kept']:.3f}, sim={result['sim']:.3f}, valid={result['valid']}", flush=True)


if __name__ == '__main__':
    main()
