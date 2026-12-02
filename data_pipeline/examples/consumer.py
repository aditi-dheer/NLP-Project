"""Example interface for the teammates' classifier and scoring modules."""

from __future__ import annotations

import json
from pathlib import Path


def load_documents(path: Path) -> dict[str, str]:
    """Read model input. Gold sentence boundaries are not present in this file."""
    with path.open(encoding="utf-8") as stream:
        return {row["document_id"]: row["text"] for row in map(json.loads, stream)}


def load_gold(path: Path) -> dict[str, list[int]]:
    """Read only for scoring, never to construct inference-time features."""
    with path.open(encoding="utf-8") as stream:
        return {row["document_id"]: row["sentence_end_offsets"] for row in map(json.loads, stream)}


if __name__ == "__main__":
    dataset = Path("processed/wsj/dev")
    texts = load_documents(dataset / "documents.jsonl")
    print(f"Loaded {len(texts)} documents for inference")
    answers = load_gold(dataset / "gold.jsonl")
    print(f"Loaded {sum(map(len, answers.values()))} gold boundaries for evaluation")
