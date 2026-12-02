"""Convert Universal Dependencies CoNLL-U files into aligned document text."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from .model import DataError, Document, Split
from .splits import ud_split_from_path


@dataclass(frozen=True)
class UdSentence:
    text: str
    sent_id: str | None
    newdoc_id: str | None
    begins_doc: bool
    begins_paragraph: bool
    reconstructed: bool


def _surface_text(rows: list[list[str]]) -> str:
    """Reconstruct from surface tokens, not syntactic multiword subparts."""
    coverage: set[int] = set()
    for cols in rows:
        match = re.fullmatch(r"(\d+)-(\d+)", cols[0])
        if match:
            a, b = int(match.group(1)), int(match.group(2))
            if a >= b:
                raise DataError(f"Invalid UD multiword token range {cols[0]}")
            coverage.update(range(a, b + 1))

    words: list[str] = []
    no_space_after: list[bool] = []
    for cols in rows:
        token_id = cols[0]
        if "." in token_id:
            continue  # empty nodes are not visible text
        if token_id.isdecimal() and int(token_id) in coverage:
            continue  # covered by multiword surface token
        if not token_id.isdecimal() and not re.fullmatch(r"\d+-\d+", token_id):
            raise DataError(f"Invalid CoNLL-U token ID: {token_id!r}")
        words.append(cols[1])
        no_space_after.append("SpaceAfter=No" in cols[9].split("|"))

    result = ""
    for index, word in enumerate(words):
        if index and not no_space_after[index - 1]:
            result += " "
        result += word
    return result


def read_conllu_sentences(path: Path) -> list[UdSentence]:
    """Parse UD 10-column format and metadata without reading gold syntax labels."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    blocks: list[list[str]] = []
    block: list[str] = []
    for line in lines:
        if not line.strip():
            if block:
                blocks.append(block)
                block = []
        else:
            block.append(line)
    if block:
        blocks.append(block)

    sentences: list[UdSentence] = []
    for block_index, block in enumerate(blocks, 1):
        comments: dict[str, str] = {}
        begins_doc = False
        begins_paragraph = False
        rows: list[list[str]] = []
        for line in block:
            if line.startswith("#"):
                text = line[1:].strip()
                if text.startswith("newdoc") and (len(text) == 6 or text[6] in " ="):
                    begins_doc = True
                if text.startswith("newpar") and (len(text) == 6 or text[6] in " ="):
                    begins_paragraph = True
                if "=" in text:
                    name, value = text.split("=", 1)
                    comments[name.strip()] = value.strip()
            else:
                cols = line.split("\t")
                if len(cols) != 10:
                    raise DataError(f"Expected 10 CoNLL-U columns in {path}, sentence block {block_index}")
                rows.append(cols)
        if not rows:
            continue  # e.g. # global.columns header
        text = comments.get("text")
        reconstructed = text is None
        if reconstructed:
            text = _surface_text(rows)
        if not text:
            raise DataError(f"Empty UD sentence in {path}, block {block_index}")
        sentences.append(
            UdSentence(
                text=text,
                sent_id=comments.get("sent_id"),
                newdoc_id=comments.get("newdoc id"),
                begins_doc=begins_doc,
                begins_paragraph=begins_paragraph,
                reconstructed=reconstructed,
            )
        )
    if not sentences:
        raise DataError(f"No CoNLL-U sentences in {path}")
    return sentences


def convert_ud_file(path: Path, domain: str, split: Split | None = None) -> list[Document]:
    split = split or ud_split_from_path(path)
    sentences = read_conllu_sentences(path)
    documents: list[Document] = []
    group: list[UdSentence] = []
    doc_key: str | None = None
    fallback_index = 0

    def finalize() -> None:
        nonlocal group, doc_key
        if not group:
            return
        parts: list[str] = []
        ends: list[int] = []
        paragraphs = [0]
        length = 0
        for index, sentence in enumerate(group):
            if index > 0:
                separator = "\n\n" if sentence.begins_paragraph else " "
                parts.append(separator)
                length += len(separator)
                if sentence.begins_paragraph:
                    paragraphs.append(length)
            parts.append(sentence.text)
            length += len(sentence.text)
            ends.append(length)
        doc_id = f"ud:{domain}:{doc_key}"
        document = Document(
            doc_id=doc_id,
            source=f"ud:{domain}",
            split=split,
            text="".join(parts),
            sentence_end_offsets=tuple(ends),
            paragraph_start_offsets=tuple(paragraphs),
            provenance={
                "input_file": path.name,
                "original_document_id": doc_key or "",
                "reconstructed_sentences": str(sum(sentence.reconstructed for sentence in group)),
                "offset_unit": "unicode_codepoints_exclusive_end",
            },
        )
        document.validate()
        documents.append(document)
        group = []
        doc_key = None

    for sentence in sentences:
        if sentence.begins_doc and group:
            finalize()
        if not group:
            if sentence.newdoc_id:
                doc_key = sentence.newdoc_id
            else:
                fallback_index += 1
                doc_key = f"{path.stem}:{fallback_index}"
        group.append(sentence)
    finalize()
    return documents


def collect_ud(root: Path, domain: str) -> list[Document]:
    if root.is_file():
        files = [root]
    else:
        # A treebank checkout can also contain per-document working copies.
        official = sorted(
            path for path in root.glob("*-ud-*.conllu")
            if re.fullmatch(r".+-ud-(train|dev|test)\.conllu", path.name)
        )
        files = official or sorted(root.rglob("*.conllu"))
    if not files:
        raise DataError(f"No .conllu files found under {root}")
    seen: set[str] = set()
    all_docs: list[Document] = []
    for path in files:
        for document in convert_ud_file(path, domain=domain):
            if document.doc_id in seen:
                raise DataError(f"Duplicate UD document ID across files/splits: {document.doc_id}")
            seen.add(document.doc_id)
            all_docs.append(document)
    return all_docs
