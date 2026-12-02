"""Restore WSJ article boundaries in the NYU course's sentence-delimited POS archive."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import shutil
from collections.abc import Iterable
from importlib.resources import files
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

from .model import DataError, Document
from .splits import split_for_wsj_section
from .wsj import _read_token_sentences, detokenize_wsj


# The NYU chunking archive independently preserves the 20 section boundaries
# within 02–21. They match the section totals from the PCEDT parallel corpus.
# Fingerprints cover ordered tokens AND sentence breaks, before detokenization.
COURSE_SOURCES = (
    ("WSJ_02-21.pos", range(2, 22), "48c7f54747dc4d476d3c00da2cdf640887f18cf6be300277c22da28ac339c4bb"),
    ("WSJ_23.words", range(23, 24), "5697e98b1f7b6bf16e5f47769d63bf0dfa2b2904cf0dba380445379454dee691"),
    ("WSJ_24.pos", range(24, 25), "9b56625e56752e9e8f136d15900629f17ec74abc47275559095a5f2a096e2b1b"),
)
INDEX_SHA256 = "34ba5f885452799c4a02f042a2a87a15dc1e1c876337cedb4eecc115a0bb661e"


def read_article_counts() -> dict[str, int]:
    """Original WSJ article IDs in release order, with their gold sentence counts."""
    content = files("sbd_corpora").joinpath("wsj_article_counts.tsv").read_text(encoding="utf-8")
    if hashlib.sha256(content.encode("utf-8")).hexdigest() != INDEX_SHA256:
        raise DataError("The WSJ article index differs from the verified UD Czech-PDTC r2.17 index")
    reader = csv.DictReader(io.StringIO(content), delimiter="\t")
    return {row["doc_id"]: int(row["sentences"]) for row in reader}


def audit_course_coverage(docs: Iterable[Document]) -> dict:
    """Check each WSJ article and report coverage against the full proposal partition."""
    expected = read_article_counts()
    available: set[str] = set()
    for doc in docs:
        key = doc.doc_id
        if key not in expected:
            raise DataError(f"Unknown WSJ article ID: {key}")
        if key in available:
            raise DataError(f"Duplicate WSJ article ID: {key}")
        section = key[4:6]
        if doc.source != "wsj" or doc.provenance.get("wsj_section") != section:
            raise DataError(f"Incorrect source or section for WSJ article {key}")
        if doc.split != split_for_wsj_section(section):
            raise DataError(f"Incorrect split for WSJ article {key}: {doc.split}")
        if len(doc.sentence_end_offsets) != expected[key]:
            raise DataError(f"Incorrect sentence count for WSJ article {key}: expected {expected[key]}")
        doc.validate()
        available.add(key)

    sections = {}
    incomplete = []
    for section in sorted({key[4:6] for key in expected}):
        articles = {key for key in expected if key[4:6] == section}
        missing = sorted(articles - available)
        status = "complete"
        if missing:
            status = "absent" if len(missing) == len(articles) else "partial"
            incomplete.append(section)
        expected_sentences = sum(expected[key] for key in articles)
        missing_sentences = sum(expected[key] for key in missing)
        sections[section] = {
            "split": split_for_wsj_section(section),
            "status": status,
            "expected_articles": len(articles),
            "available_articles": len(articles) - len(missing),
            "missing_articles": len(missing),
            "missing_article_ids": missing,
            "expected_sentences": expected_sentences,
            "available_sentences": expected_sentences - missing_sentences,
            "missing_sentences": missing_sentences,
        }
    return {"complete": not incomplete, "incomplete_sections": incomplete, "sections": sections}


def _token_digest(sentences: list[list[str]]) -> str:
    digest = hashlib.sha256()
    for sentence in sentences:
        line = json.dumps(sentence, ensure_ascii=False, separators=(",", ":"))
        digest.update(line.encode("utf-8") + b"\n")
    return digest.hexdigest()


def collect_course_wsj(archive: Path) -> list[Document]:
    """Read the verified course ZIP, preserving the source's WSJ text and article IDs."""
    counts = read_article_counts()
    documents: list[Document] = []
    try:
        with ZipFile(archive) as bundle, TemporaryDirectory() as tmp:
            for name, sections, digest in COURSE_SOURCES:
                matches = [
                    member for member in bundle.infolist()
                    if not member.is_dir() and PurePosixPath(member.filename).name == name
                ]
                if len(matches) != 1:
                    raise DataError(f"Expected one {name} in the course archive, found {len(matches)}")
                path = Path(tmp) / name
                with bundle.open(matches[0]) as source, path.open("wb") as target:
                    shutil.copyfileobj(source, target)
                sentences = _read_token_sentences(path, tagged=path.suffix == ".pos")
                if _token_digest(sentences) != digest:
                    raise DataError(f"Unrecognized token sequence or sentence order in {name}")
                articles = [(key, size) for key, size in counts.items() if int(key[4:6]) in sections]
                if sum(size for _, size in articles) != len(sentences):
                    raise DataError(f"Article index and source disagree on the sentence count for {name}")
                cursor = 0
                for article_id, size in articles:
                    section = article_id[4:6]
                    text, ends = detokenize_wsj(sentences[cursor:cursor + size])
                    cursor += size
                    doc = Document(
                        doc_id=article_id, source="wsj", split=split_for_wsj_section(section),
                        text=text, sentence_end_offsets=ends,
                        provenance={
                            "input_file": name,
                            "wsj_section": section,
                            "alignment": "detokenized",
                            "article_index": "UD Czech-PDTC r2.17 (PCEDT WSJ sentence IDs)",
                            "offset_unit": "unicode_codepoints_exclusive_end",
                        },
                    )
                    doc.validate()
                    documents.append(doc)
    except BadZipFile as exc:
        raise DataError(f"Invalid WSJ course archive: {archive}") from exc
    return documents
