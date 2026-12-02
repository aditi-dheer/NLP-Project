"""Convert Penn Treebank WSJ trees and token files into boundary-aligned documents."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable

from .model import DataError, Document
from .splits import split_for_wsj_section, wsj_section_from_path

LEAF = re.compile(r"\(([^()\s]+)\s+([^()\s]+)\)")
PTB_NORMALIZE = {
    "-LRB-": "(", "-RRB-": ")",
    "-LSB-": "[", "-RSB-": "]",
    "-LCB-": "{", "-RCB-": "}",
    "``": '"', "''": '"',
    r"\/": "/", r"\*": "*",
}
RIGHT_ATTACH = {".", ",", "!", "?", ":", ";", "%", ")", "]", "}", "''", "'", "’", "..."}
LEFT_ATTACH = {"(", "[", "{", "``"}
CONTRACTIONS = {"'s", "'m", "'d", "'ll", "'re", "'ve", "n't", "n’t", "’s", "’m", "’d", "’ll", "’re", "’ve"}


def _read_token_sentences(path: Path, *, tagged: bool) -> list[list[str]]:
    sentences: list[list[str]] = []
    sentence: list[str] = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            if sentence:
                sentences.append(sentence)
                sentence = []
            continue
        if tagged:
            fields = line.rsplit(maxsplit=1)
            if len(fields) != 2:
                raise DataError(f"Expected token and POS at {path}:{lineno}")
            word, pos = fields
            if pos == "-NONE-":
                continue
        else:
            fields = line.split()
            if len(fields) != 1:
                raise DataError(f"Expected one token per line at {path}:{lineno}")
            word = fields[0]
        sentence.append(word)
    if sentence:
        sentences.append(sentence)
    if not sentences:
        raise DataError(f"No token sentences found in {path}")
    return sentences


def read_pos_sentences(path: Path) -> list[list[str]]:
    return _read_token_sentences(path, tagged=True)


def _top_level_trees(text: str) -> Iterable[str]:
    start: int | None = None
    depth = 0
    for i, char in enumerate(text):
        if char == "(":
            if depth == 0:
                start = i
            depth += 1
        elif char == ")":
            depth -= 1
            if depth < 0:
                raise DataError("Unbalanced closing bracket in PTB .mrg file")
            if depth == 0 and start is not None:
                yield text[start : i + 1]
                start = None
        elif depth == 0 and not char.isspace():
            raise DataError(f"Unexpected text outside PTB trees near offset {i}")
    if depth != 0:
        raise DataError("Unclosed PTB parse tree")


def read_mrg_sentences(path: Path) -> list[list[str]]:
    sentences: list[list[str]] = []
    for tree in _top_level_trees(path.read_text(encoding="utf-8-sig")):
        words = [word for pos, word in LEAF.findall(tree) if pos != "-NONE-"]
        if not words:
            raise DataError(f"Tree with no words in {path}")
        sentences.append(words)
    if not sentences:
        raise DataError(f"No PTB parse trees found in {path}")
    return sentences


def ptb_surface(token: str) -> str:
    return PTB_NORMALIZE.get(token, token)


def detokenize_wsj(sentences: list[list[str]]) -> tuple[str, tuple[int, ...]]:
    """Deterministic fallback; sentence separators are spaces, not label-leaking newlines."""
    parts: list[str] = []
    length = 0
    ends: list[int] = []
    for sentence in sentences:
        if not sentence:
            raise DataError("Empty sentence is not supported")
        if parts:
            parts.append(" ")
            length += 1
        previous_glues_to_next = False
        for index, original in enumerate(sentence):
            word = ptb_surface(original)
            glues_to_previous = original in RIGHT_ATTACH or word in RIGHT_ATTACH or word in CONTRACTIONS
            if index and not glues_to_previous and not previous_glues_to_next:
                parts.append(" ")
                length += 1
            parts.append(word)
            length += len(word)
            previous_glues_to_next = original in LEFT_ATTACH or word in LEFT_ATTACH
        ends.append(length)
    return "".join(parts), tuple(ends)


def _raw_variant_match(raw: str, cursor: int, token: str) -> int | None:
    surface = ptb_surface(token)
    variants = [surface]
    if token == "``":
        variants.extend(["“", "„", "«"])
    elif token == "''":
        variants.extend(["”", "»"])
    elif token.startswith("'"):
        variants.append("’" + token[1:])
    elif token == "n't":
        variants.append("n’t")
    elif token in {"`", "'"}:
        variants.extend(["‘", "’"])
    if token == "--":
        variants.append("–")
    for variant in sorted(set(variants), key=len, reverse=True):
        if raw.startswith(variant, cursor):
            return cursor + len(variant)
    return None


def align_wsj_raw(sentences: list[list[str]], raw: str, source: str = "raw WSJ") -> tuple[int, ...]:
    """Map each gold sentence ending to a code-point offset in the original raw text.

    Only whitespace may separate consecutive PTB tokens. Any unexplained text
    causes a hard failure; a guessed offset must not be passed off as gold.
    """
    cursor = 0
    boundaries: list[int] = []
    for si, sentence in enumerate(sentences, 1):
        for token in sentence:
            while cursor < len(raw) and raw[cursor].isspace():
                cursor += 1
            end = _raw_variant_match(raw, cursor, token)
            if end is None:
                context = raw[max(0, cursor - 25) : cursor + 35]
                raise DataError(
                    f"Alignment failed in {source}, sentence {si}, token {token!r}, "
                    f"offset {cursor}; raw text: {context!r}"
                )
            cursor = end
        boundaries.append(cursor)
    if raw[cursor:].strip():
        raise DataError(f"Unaligned trailing nonwhitespace text in {source}")
    return tuple(boundaries)


def _lookup_raw(raw_root: Path | None, stem: str) -> Path | None:
    if raw_root is None:
        return None
    matches = []
    for suffix in (".txt", ".raw"):
        matches.extend(raw_root.rglob(stem + suffix))
    if len(matches) > 1:
        raise DataError(f"Ambiguous raw files for {stem}: {matches}")
    return matches[0] if matches else None


def convert_wsj_file(path: Path, raw_root: Path | None = None) -> Document:
    section = wsj_section_from_path(path)
    split = split_for_wsj_section(section)
    if path.suffix.lower() == ".mrg":
        sentences = read_mrg_sentences(path)
    elif path.suffix.lower() == ".pos":
        sentences = read_pos_sentences(path)
    elif path.suffix.lower() == ".words":
        sentences = _read_token_sentences(path, tagged=False)
    else:
        raise DataError(f"Unsupported WSJ format: {path.name} (expected .mrg, .pos, or .words)")

    raw_file = _lookup_raw(raw_root, path.stem)
    if raw_file is not None:
        with raw_file.open(encoding="utf-8-sig", newline="") as stream:
            text = stream.read()
        ends = align_wsj_raw(sentences, text, str(raw_file))
        alignment = "raw"
    else:
        text, ends = detokenize_wsj(sentences)
        alignment = "detokenized"

    document = Document(
        doc_id=path.stem.lower(), source="wsj", split=split, text=text,
        sentence_end_offsets=ends,
        provenance={
            "input_file": path.name,
            "wsj_section": section,
            "alignment": alignment,
            "offset_unit": "unicode_codepoints_exclusive_end",
        },
    )
    document.validate()
    return document


def collect_wsj(root: Path, raw_root: Path | None = None) -> list[Document]:
    if root.is_file():
        return [convert_wsj_file(root, raw_root)]

    by_id: dict[str, list[Path]] = {}
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".mrg", ".pos", ".words"} or not path.is_file():
            continue
        if path.name.lower().endswith("_sys.pos"):
            continue  # the homework includes example predictions
        by_id.setdefault(path.stem.lower(), []).append(path)
    if not by_id:
        raise DataError(f"No .mrg, .pos, or .words files found under {root}")

    docs: list[Document] = []
    for doc_id, paths in by_id.items():
        if len(paths) == 1:
            docs.append(convert_wsj_file(paths[0], raw_root))
            continue
        formats = {path.suffix.lower(): path for path in paths}
        if len(paths) != 2 or formats.keys() != {".pos", ".words"}:
            raise DataError(f"Duplicate WSJ document ID {doc_id}: {paths}")
        # Both course files can describe the same section. Compare sentence and
        # token boundaries before retaining the tagged source as the canonical copy.
        tagged, words = formats[".pos"], formats[".words"]
        if wsj_section_from_path(tagged) != wsj_section_from_path(words):
            raise DataError(f"Duplicate WSJ document ID {doc_id} in different sections: {paths}")
        if read_pos_sentences(tagged) != _read_token_sentences(words, tagged=False):
            raise DataError(f"Conflicting WSJ token files for {doc_id}: {tagged} and {words}")
        docs.append(convert_wsj_file(tagged, raw_root))
    return docs
