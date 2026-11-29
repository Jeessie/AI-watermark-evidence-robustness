"""Document identity and validation shared by Task 1 data preparation and evaluation."""
import hashlib
import json
from pathlib import Path

TASK1_MODEL_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"


def validate_nowm_controls(rows, prompts, manifest, generation, *, prompts_sha256, wm_config_sha256):
    """Validate saved controls against the frozen Task 1 generation protocol."""
    expected = {"model_revision": TASK1_MODEL_REVISION, "source": "nowm",
                "new_tokens": 600, "temperature": 0.7, "repetition_penalty": 1.1,
                "seed": 123, "prompts_sha256": prompts_sha256,
                "wm_config_sha256": wm_config_sha256}
    for field, value in expected.items():
        if generation.get(field) != value:
            raise ValueError(f"model controls: generation manifest {field}: expected {value!r}, got {generation.get(field)!r}")
    if Path(generation.get("model", "")).name != "Qwen2.5-1.5B":
        raise ValueError("model controls: generation manifest model must be the frozen Qwen2.5-1.5B base model")
    if not generation.get("model_weights_sha256"):
        raise ValueError("model controls: generation manifest has no model-weight hashes")
    if manifest["output_sha256"]["prompts.jsonl"] != prompts_sha256:
        raise ValueError("generation prompts: hash differs from frozen data manifest")
    prompt_docs = unique_documents(prompts, "generation prompts")
    controls = unique_documents(rows, "unwatermarked model controls")
    frozen = set(manifest["prompt_doc_ids"])
    for label, actual in (("generation prompts", set(prompt_docs)), ("model controls", set(controls))):
        if actual != frozen:
            raise ValueError(f"{label}: document {sorted(actual ^ frozen)[0]} differs from frozen prompt panel")
    overlap = frozen & set(manifest["human_split"])
    if overlap:
        raise ValueError(f"model controls: human/prompt overlap {sorted(overlap)[0]}")
    for identity, row in controls.items():
        if row.get("source") != "nowm":
            raise ValueError(f"model controls: document {identity}: expected source=nowm")
        prompt = token_ids(row, "prompt_ids", manifest["prompt_len"])
        if prompt != token_ids(prompt_docs[identity], "prompt_ids", manifest["prompt_len"]):
            raise ValueError(f"model controls: document {identity}: prompt token IDs changed")
        token_ids(row, "token_ids", generation["new_tokens"])


def doc_id(record):
    value = record.get("doc_id", record.get("orig_id", record.get("id")))
    if not isinstance(value, str) or not value:
        raise ValueError(f"record {record.get('id')!r}: missing nonempty document ID")
    # These readers enumerate the same C4 realnewslike validation documents.
    return "c4_" + value[5:] if value.startswith("c4hf_") else value


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, 1):
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("expected a JSON object")
                doc_id(row)
            except (ValueError, TypeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from exc
            rows.append(row)
    if not rows:
        raise ValueError(f"{path}: no records")
    return rows


def unique_documents(rows, label):
    by_id = {}
    for row in rows:
        identity = doc_id(row)
        if identity in by_id:
            raise ValueError(f"{label}: duplicate document {identity}")
        by_id[identity] = row
    return by_id


def token_ids(row, field, length=None):
    values = row.get(field)
    if not isinstance(values, list) or not values or any(
        type(v) is not int or v < 0 for v in values
    ):
        raise ValueError(f"document {doc_id(row)}: {field} must be nonempty nonnegative integer IDs")
    if length is not None and len(values) != length:
        raise ValueError(f"document {doc_id(row)}: {field} has {len(values)} IDs; expected {length}")
    return values


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def kgw_signature(config, vocab_size, key_id):
    return fingerprint({"config": config, "vocab_size": vocab_size,
                        "key_id": key_id, "implementation": "kgw_cpu_v1"})


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
