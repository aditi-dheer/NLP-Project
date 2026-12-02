"""Pair the NLTK Treebank sample's combined trees with its original raw articles."""

from __future__ import annotations

import re
import tarfile
import warnings
from pathlib import Path, PurePosixPath
from zipfile import ZipFile, is_zipfile

from .model import Document, DataError
from .splits import split_for_wsj_section, wsj_section_from_path
from .wsj import RawAlignmentError, align_wsj_raw, detokenize_wsj, parse_mrg_sentences, project_ptb_raw_bytes


def _article(doc_id: str, parsed_name: str, trees: bytes, raw_source: tuple[str, bytes] | None) -> Document:
    sentences = parse_mrg_sentences(trees.decode("utf-8-sig"), parsed_name)
    section = wsj_section_from_path(Path(doc_id))
    provenance = {
        "input_file": parsed_name,
        "wsj_section": section,
        "offset_unit": "unicode_codepoints_exclusive_end",
    }
    original_ends = None
    fallback_reason = None
    if raw_source is None:
        fallback_reason = "missing_raw"
    else:
        raw_name, raw_bytes = raw_source
        text, raw_ends, metadata = project_ptb_raw_bytes(raw_bytes)
        provenance.update(metadata, raw_file=raw_name)
        try:
            ends = align_wsj_raw(sentences, text, doc_id)
        except RawAlignmentError as exc:
            fallback_reason = exc.reason
        else:
            original_ends = tuple(raw_ends[end] for end in ends)
            provenance["alignment"] = "raw"
    if fallback_reason:
        # An article is either fully aligned or wholly reconstructed, never a mix.
        text, ends = detokenize_wsj(sentences)
        provenance.update(alignment="detokenized", fallback_reason=fallback_reason)
    document = Document(
        doc_id=doc_id, source="wsj", split=split_for_wsj_section(section),
        text=text, sentence_end_offsets=ends, provenance=provenance, raw_sentence_end_offsets=original_ends,
    )
    document.validate()
    return document


def collect_nltk_wsj(path: Path) -> list[Document]:
    """Read paired WSJ articles from the original NLTK treebank.zip without extraction."""
    with ZipFile(path) as archive:
        parsed = {}
        raw = {}
        for name in archive.namelist():
            match = re.fullmatch(r"treebank/(?:(combined)/(wsj_\d{4})\.mrg|(raw)/(wsj_\d{4}))", name)
            if match is None:
                continue
            files, doc_id = (parsed, match[2]) if match[1] else (raw, match[4])
            if doc_id in files:
                raise DataError(f"Duplicate NLTK archive member: {name}")
            files[doc_id] = name
        if not parsed or parsed.keys() != raw.keys():
            raise DataError(f"Unpaired NLTK combined/raw article IDs: {sorted(parsed.keys() ^ raw.keys())}")
        return [
            _article(doc_id, parsed[doc_id], archive.read(parsed[doc_id]), (raw[doc_id], archive.read(raw[doc_id])))
            for doc_id in sorted(parsed)
        ]


def _members(source: Path, pattern: re.Pattern):
    """Yield matching regular members without extracting paths from archives."""
    if source.is_dir():
        for path in sorted(source.rglob("*")):
            if path.is_file() and pattern.fullmatch(path.name):
                yield path.relative_to(source).as_posix(), path.read_bytes()
    elif is_zipfile(source):
        with ZipFile(source) as archive:
            for entry in archive.infolist():
                if not entry.is_dir() and pattern.fullmatch(PurePosixPath(entry.filename).name):
                    yield entry.filename, archive.read(entry)
    elif tarfile.is_tarfile(source):
        with tarfile.open(source) as archive:
            for entry in archive:
                if entry.isfile() and pattern.fullmatch(PurePosixPath(entry.name).name):
                    with archive.extractfile(entry) as data:
                        yield entry.name, data.read()
    else:
        raise DataError(f"Expected a WSJ directory, ZIP, or tar archive: {source}")


def _inventory(source: Path, pattern: str) -> dict[str, tuple[str, bytes]]:
    members = {}
    for name, data in _members(source, re.compile(pattern, re.IGNORECASE)):
        doc_id = PurePosixPath(name).stem.lower()
        if doc_id in members:
            raise DataError(f"Duplicate WSJ article {doc_id} in {source}: {members[doc_id][0]}, {name}")
        members[doc_id] = (name, data)
    if not members:
        raise DataError(f"No matching WSJ articles in {source}")
    return members


def collect_paired_wsj(parses: Path, raw: Path, *, report: dict | None = None) -> list[Document]:
    """Pair PTB .mrg files with raw articles by ID; report unparsed source material.

    The parse inventory defines the gold corpus. Unpaired parses are returned
    with detokenized coordinates. Raw-only articles have no gold sentence trees.
    """
    parsed = _inventory(parses, r"wsj_\d{4}\.mrg")
    raw_files = _inventory(raw, r"wsj_\d{4}(?:\.(?:raw|txt))?")
    raw_only = sorted(raw_files.keys() - parsed.keys())
    parsed_only = sorted(parsed.keys() - raw_files.keys())
    if report is not None:
        report.update(parsed_articles=len(parsed), raw_articles=len(raw_files),
                      raw_without_trees=raw_only, trees_without_raw=parsed_only)
    elif raw_only:
        warnings.warn(f"{len(raw_only)} raw WSJ articles have no corresponding tree in {parses}", stacklevel=2)
    return [
        _article(doc_id, parsed_name, trees, raw_files.get(doc_id))
        for doc_id, (parsed_name, trees) in sorted(parsed.items())
    ]
