"""Shared data structures and offset validation for sentence boundary datasets."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Split = Literal["train", "dev", "test"]


class DataError(ValueError):
    """An input cannot be converted without losing alignment or provenance."""


@dataclass(frozen=True)
class Document:
    doc_id: str
    source: str
    split: Split
    text: str
    sentence_end_offsets: tuple[int, ...]
    paragraph_start_offsets: tuple[int, ...] = (0,)
    provenance: dict[str, str] = field(default_factory=dict)
    raw_sentence_end_offsets: tuple[int, ...] | None = None

    def validate(self) -> None:
        if not self.doc_id or not self.source:
            raise DataError("Document ID and source must not be empty")
        if self.split not in {"train", "dev", "test"}:
            raise DataError(f"Unknown split: {self.split!r}")
        if not self.sentence_end_offsets:
            raise DataError(f"Document {self.doc_id} has no sentence boundaries")
        previous = 0
        for end in self.sentence_end_offsets:
            if not isinstance(end, int) or not previous < end <= len(self.text):
                raise DataError(f"Invalid sentence-end offset {end!r} in {self.doc_id}")
            if self.text[end - 1].isspace():
                raise DataError(f"Sentence-end offset {end} points after whitespace in {self.doc_id}")
            previous = end
        if self.text[self.sentence_end_offsets[-1] :].strip():
            raise DataError(f"Unaccounted nonwhitespace text at the end of {self.doc_id}")
        if self.provenance.get("alignment") == "raw" and "raw_layout" in self.provenance and self.raw_sentence_end_offsets is None:
            raise DataError(f"Missing original raw offsets in {self.doc_id}")
        if self.raw_sentence_end_offsets is not None:
            raw_ends = self.raw_sentence_end_offsets
            raw_length = self.provenance.get("raw_characters", "")
            if (len(raw_ends) != len(self.sentence_end_offsets)
                    or any(type(end) is not int or end <= 0 for end in raw_ends)
                    or any(b <= a for a, b in zip(raw_ends, raw_ends[1:]))
                    or not isinstance(raw_length, str) or not raw_length.isdecimal()
                    or raw_ends[-1] > int(raw_length)
                    or self.provenance.get("alignment") != "raw"):
                raise DataError(f"Invalid original raw offsets in {self.doc_id}")
        if not self.paragraph_start_offsets or self.paragraph_start_offsets[0] != 0:
            raise DataError(f"Paragraph offsets must start with 0 in {self.doc_id}")
        starts = self.paragraph_start_offsets
        if tuple(sorted(set(starts))) != starts:
            raise DataError(f"Paragraph offsets must be unique and increasing: {self.doc_id}")
        if any(offset < 0 or offset >= len(self.text) for offset in starts):
            raise DataError(f"Paragraph offset outside the document: {self.doc_id}")

    def document_record(self) -> dict:
        self.validate()
        return {
            "document_id": self.doc_id,
            "text": self.text,
            "source": self.source,
            "split": self.split,
            "paragraph_start_offsets": list(self.paragraph_start_offsets),
            "provenance": self.provenance,
        }

    def gold_record(self) -> dict:
        self.validate()
        record = {
            "document_id": self.doc_id,
            "sentence_end_offsets": list(self.sentence_end_offsets),
        }
        if self.raw_sentence_end_offsets is not None:
            record["raw_sentence_end_offsets"] = list(self.raw_sentence_end_offsets)
        return record
