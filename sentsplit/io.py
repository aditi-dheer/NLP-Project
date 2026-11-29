"""Shared I/O for the team format.

Documents : UTF-8 text.  Either a directory of ``<doc_id>.txt`` files, or a
            ``.jsonl`` file with ``{"id": ..., "text": ...}`` per line.
Offsets   : JSON file ``{doc_id: [int, int, ...]}``.

OFFSET CONVENTION (agree on this with the team!):
    An offset is the exclusive END index of a sentence, i.e. the character
    index just AFTER the last non-whitespace character of the sentence.
    ``text[prev_end:end].strip()`` is the sentence.  The end of the final
    sentence in a document IS included (== len(text.rstrip())).
"""
import json
import os
from typing import Dict, List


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
            for line in fh:
                if line.strip():
                    obj = json.loads(line)
                    docs[str(obj["id"])] = obj["text"]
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
        return {k: sorted(int(x) for x in v) for k, v in json.load(fh).items()}


def write_offsets(path: str, offsets: Dict[str, List[int]]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        json.dump({k: [int(x) for x in v] for k, v in offsets.items()}, fh)
