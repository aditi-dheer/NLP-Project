"""Shared I/O for the team format.

Documents : UTF-8 text. Either a directory of ``<doc_id>.txt`` files, or JSONL
            records containing ``id`` or ``document_id`` and ``text``.
Offsets   : JSON mapping document IDs to offset lists, or corpus JSONL records
            containing ``document_id`` and ``sentence_end_offsets``.

OFFSET CONVENTION (agree on this with the team!):
    An offset is the exclusive END index of a sentence, i.e. the character
    index just AFTER the last non-whitespace character of the sentence.
    ``text[prev_end:end].strip()`` is the sentence.  The end of the final
    sentence in a document IS included (== len(text.rstrip())).
"""
import json
import os
from typing import Dict, List


def _unique_keys(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key {key!r}")
        obj[key] = value
    return obj


def _read_records(fh, field):
    values = {}
    for lineno, line in enumerate(fh, 1):
        if not line.strip():
            continue
        row = json.loads(line, object_pairs_hook=_unique_keys)
        location = f"{fh.name}:{lineno}"
        if not isinstance(row, dict) or not ("id" in row or "document_id" in row):
            raise ValueError(f"{location}: missing document ID")
        doc_id = str(row["document_id"] if "document_id" in row else row["id"])
        if "id" in row and str(row["id"]) != doc_id:
            raise ValueError(f"{location}: conflicting id and document_id")
        if doc_id in values:
            raise ValueError(f"{location}: duplicate document ID {doc_id!r}")
        if field not in row:
            raise ValueError(f"{location}: missing {field!r} for {doc_id!r}")
        values[doc_id] = row[field]
    return values


def read_docs(path: str) -> Dict[str, str]:
    docs = {}
    if os.path.isdir(path):
        for root, _, files in os.walk(path):
            for f in sorted(files):
                if f.endswith(".txt"):
                    full = os.path.join(root, f)
                    doc_id = os.path.relpath(full, path)[:-4]
                    # newline='' so \r\n is NOT silently converted (offsets stay exact)
                    with open(full, encoding="utf-8", newline="") as fh:
                        docs[doc_id] = fh.read()
    else:
        with open(path, encoding="utf-8", newline="") as fh:
            docs = _read_records(fh, "text")
    return docs


def write_docs(path: str, docs: Dict[str, str]) -> None:
    os.makedirs(path, exist_ok=True)
    for doc_id, text in docs.items():
        full = os.path.join(path, doc_id + ".txt")
        os.makedirs(os.path.dirname(full), exist_ok=True)
        with open(full, "w", encoding="utf-8", newline="") as fh:
            fh.write(text)


def read_offsets(path: str) -> Dict[str, List[int]]:
    with open(path, encoding="utf-8") as fh:
        # Writers historically accepted any filename for a JSON mapping.
        # Check the values so a document literally named "document_id" works.
        try:
            offsets = json.load(fh, object_pairs_hook=_unique_keys)
        except json.JSONDecodeError as exc:
            if exc.msg != "Extra data" and not str(path).lower().endswith(".jsonl"):
                raise
            offsets = None
        if not isinstance(offsets, dict) or not all(isinstance(v, list) for v in offsets.values()):
            fh.seek(0)
            offsets = _read_records(fh, "sentence_end_offsets")
    return {k: sorted(int(x) for x in v) for k, v in offsets.items()}


def write_offsets(path: str, offsets: Dict[str, List[int]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: [int(x) for x in v] for k, v in offsets.items()}, fh)
