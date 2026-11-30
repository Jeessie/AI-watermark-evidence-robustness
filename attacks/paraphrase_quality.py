"""Quality checks and rejection reasons for controlled sentence rewrites."""
from collections import Counter
from decimal import Decimal
from difflib import SequenceMatcher
import re

ONES = dict(zip(
    'zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split(),
    range(20),
))
TENS = dict(zip('twenty thirty forty fifty sixty seventy eighty ninety'.split(), range(20, 100, 10)))
ORDINALS = dict(zip(
    'first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth'.split(),
    range(1, 13),
))
SCALES = {'hundred': 100, 'thousand': 1000, 'million': 1000000, 'billion': 1000000000}
WORD = '|'.join((*ONES, *TENS, *ORDINALS, *SCALES))
NUMBER = re.compile(
    rf'(?<!\w)([+-]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?)(st|nd|rd|th)?'
    rf'(?!\w)|\b((?:{WORD})(?:(?:[-\s]+|\s+and\s+)(?:{WORD}))*)\b',
    re.I,
)
PERCENT = re.compile(r'\s*(?:%|percent\b|per cent\b)', re.I)


def numbers(text):
    """Keep number type and multiplicity while normalizing common English forms."""
    values = []
    consumed = 0
    for match in NUMBER.finditer(text):
        if match.start() < consumed:
            continue
        digits, ordinal, words = match.groups()
        if digits is not None:
            value = Decimal(digits.replace(',', ''))
        else:
            total = part = 0
            previous = None
            for word in re.findall(r'[a-z]+', words.lower()):
                if word == 'and':
                    if previous not in SCALES:
                        values.append((part, 'cardinal'))
                        part = 0
                        previous = None
                    continue
                if word in SCALES:
                    if word == 'hundred':
                        part = max(part, 1) * 100
                    else:
                        total += max(part, 1) * SCALES[word]
                        part = 0
                else:
                    if previous in ONES or previous in ORDINALS or (previous in TENS and word in TENS):
                        values.append((part, 'ordinal' if previous in ORDINALS else 'cardinal'))
                        part = 0
                    part += ONES.get(word, TENS.get(word, ORDINALS.get(word, 0)))
                previous = word
            value = total + part
            ordinal = previous in ORDINALS
        percent = PERCENT.match(text, match.end())
        if percent:
            consumed = percent.end()
        values.append((value, 'ordinal' if ordinal else 'percent' if percent else 'cardinal'))
    return sorted(values)


def assess(output, original, complete, legacy=False):
    text = re.sub(
        r'^\s*(?:(?:here (?:is|\x27s) (?:the |a )?paraphrase|paraphrased sentence|paraphrase)\s*:\s*)',
        '', output, flags=re.I,
    ).strip().strip('"“”')
    if not text or text.casefold() == original.strip().casefold():
        return text, 'identical'
    if not 0.4 <= len(text.split()) / max(1, len(original.split())) <= 2:
        return text, 'word_ratio'
    if legacy:
        pattern = r'(?<!\w)\d+(?:[.,]\d+)*(?:%|st|nd|rd|th)?'
        before, after = sorted(re.findall(pattern, original)), sorted(re.findall(pattern, text))
    else:
        before, after = numbers(original), numbers(text)
    if before != after:
        return text, 'num_drift'
    if '\n' in text or (not legacy and '\r' in text):
        return text, 'newline'
    if not complete(text):
        return text, 'incomplete'
    return text, None


def accepted_candidates(original, outputs, complete, similarity, nli, args):
    tally = Counter()
    passing = []
    for output in outputs:
        value, reason = assess(output, original, complete)
        if reason:
            tally[reason] += 1
        else:
            passing.append(value)
    if not passing:
        return [], tally

    vectors = similarity.encode([original, *passing], normalize_embeddings=True)
    similar = [value for value, vector in zip(passing, vectors[1:])
               if float(vectors[0] @ vector) >= args.min_sim]
    tally['low_sim'] += len(passing) - len(similar)
    validated = [value for value, passed in zip(similar, nli.accepted(original, similar, args.batch_size))
                 if passed]
    tally['nli_fail'] += len(similar) - len(validated)
    tally['accepted'] += len(validated)
    return validated, tally


def document_similarity(original, rewritten, similarity):
    import torch

    def embedding(text):
        # Pool chunks to compare the full document without truncation.
        pieces = similarity.tokenizer.encode(text, add_special_tokens=False, verbose=False)
        width = similarity.max_seq_length - 2
        chunks = [similarity.tokenizer.decode(pieces[i:i + width])
                  for i in range(0, len(pieces), width)] or ['']
        vectors = similarity.encode(chunks, convert_to_tensor=True)
        return torch.nn.functional.normalize(vectors.mean(dim=0), dim=0)

    return float((embedding(original) * embedding(rewritten)).sum().item())


def token_edit_ratio(before, after):
    return 1 - SequenceMatcher(None, before, after, autojunk=False).ratio()


class BidirectionalNLI:
    def __init__(self, model_name, device):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModelForSequenceClassification.from_pretrained(model_name).to(device).eval()
        self.entailment = next(
            (int(index) for index, label in self.model.config.id2label.items() if label.lower() == 'entailment'),
            None,
        )
        if self.entailment is None:
            raise ValueError('NLI model must identify the entailment label in its configuration')

    def accepted(self, original, candidates, batch_size):
        accepted = []
        for start in range(0, len(candidates), batch_size):
            batch = candidates[start:start + batch_size]
            forward = [original] * len(batch)
            pairs = self.tokenizer(forward + batch, batch + forward, padding=True,
                                   truncation=True, return_tensors='pt').to(self.device)
            with self.torch.inference_mode():
                labels = self.model(**pairs).logits.argmax(dim=-1).tolist()
            accepted.extend(a == b == self.entailment for a, b in zip(labels[:len(batch)], labels[len(batch):]))
        return accepted
