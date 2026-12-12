"""Shared reading and identity keys for score records.

Every evaluation module groups and joins score rows on the same identity: a run is
``(watermark_family, experiment_id, key_id)``, one document inside a run adds ``doc_id``,
and one attacked condition adds ``(attack_type, attack_frac)``. Rebuilding those tuples at
each call site is how a join silently drifts, so they live here once.

``doc_id`` is the join key everywhere (docs/contracts/data_schema.md §1); ``id`` is the
legacy alias and is only used when ``doc_id`` is absent.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

Record = dict[str, Any]
RunKey = tuple[str, str, int]
DocKey = tuple[str, str, int, str]
ConditionKey = tuple[str, str, int, str, str]


def read_score_records(path: str | Path) -> tuple[list[Record], int]:
    """Return the ``valid`` score rows and the number of invalid rows the file carries.

    The contract keeps rejected attack rows in the JSONL and requires every reader to
    count them, so the count is returned instead of being dropped here.
    """
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()
            if line.strip()]
    valid = [row for row in rows if row.get("valid", True) is True]
    return valid, len(rows) - len(valid)


def document_id(record: Record) -> str:
    """Canonical document identity; ``doc_id`` wins, ``id`` is the legacy alias."""
    value = record.get("doc_id")
    if value is None:
        value = record.get("id")
    if not isinstance(value, str) or not value:
        raise ValueError(f"score record without a document id: {sorted(record)[:6]}")
    return value


def run_key(record: Record) -> RunKey:
    """One watermark family / configuration / key: the unit thresholds are fitted per."""
    return (record.get("watermark_family", "kgw"), record.get("experiment_id", "default"),
            int(record.get("key_id", 0)))


def doc_key(record: Record) -> DocKey:
    """One document inside one run: the unit every paired comparison joins on."""
    return run_key(record) + (document_id(record),)


def condition_key(record: Record) -> ConditionKey:
    """One attacked condition inside one run: the unit a rate is reported per."""
    return run_key(record) + (record.get("attack_type", "unknown"),
                              str(record.get("attack_frac", "")))


def group_by(rows: Iterable[Record], key: Callable[[Record], Any]) -> dict[Any, list[Record]]:
    """Group rows by ``key`` in first-seen order."""
    grouped: dict[Any, list[Record]] = {}
    for row in rows:
        grouped.setdefault(key(row), []).append(row)
    return grouped


def sorted_conditions(groups: dict[ConditionKey, Sequence[Record]]) -> list[ConditionKey]:
    """Condition order that is stable across runs, including mixed key types."""
    return sorted(groups, key=lambda item: tuple(str(part) for part in item))
