"""Deterministic JSONL exchange format with separate text and gold labels."""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from pathlib import Path
from typing import Iterable

from .model import DataError, Document


def _write_jsonl_atomic(path: Path, records: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, prefix=".tmp-", delete=False) as tmp:
        temp_path = Path(tmp.name)
        try:
            for record in records:
                tmp.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
            tmp.flush()
            os.fsync(tmp.fileno())
        except Exception:
            temp_path.unlink(missing_ok=True)
            raise
    os.replace(temp_path, path)


def write_dataset(
    documents: Iterable[Document], output_root: Path, dataset_name: str,
    *, wsj_coverage: dict | None = None,
) -> dict:
    if not dataset_name or any(ch in dataset_name for ch in "\\/."):
        raise DataError("dataset_name must be one directory-safe identifier")
    docs = sorted(documents, key=lambda d: (d.split, d.doc_id))
    if not docs:
        raise DataError("No documents to write")
    ids: set[str] = set()
    counts: dict[str, dict[str, int]] = {}
    sections: dict[str, list[str]] = {}
    for doc in docs:
        doc.validate()
        if doc.doc_id in ids:
            raise DataError(f"Duplicate document across splits: {doc.doc_id}")
        ids.add(doc.doc_id)
    target = output_root / dataset_name
    new_splits = {d.split for d in docs}
    old_splits = {s for s in ("train", "dev", "test") if (target / s / "documents.jsonl").exists()}
    if old_splits - new_splits:
        raise DataError(
            f"Output folder has stale splits {sorted(old_splits - new_splits)}; "
            "use a fresh output directory for a different input selection"
        )
    for split in ("train", "dev", "test"):
        batch = [d for d in docs if d.split == split]
        if not batch:
            continue
        _write_jsonl_atomic(target / split / "documents.jsonl", (d.document_record() for d in batch))
        _write_jsonl_atomic(target / split / "gold.jsonl", (d.gold_record() for d in batch))
        counts[split] = {
            "documents": len(batch),
            "sentences": sum(len(d.sentence_end_offsets) for d in batch),
            "characters": sum(len(d.text) for d in batch),
            "raw_aligned_documents": sum(d.provenance.get("alignment") == "raw" for d in batch),
            "detokenized_documents": sum(d.provenance.get("alignment") == "detokenized" for d in batch),
        }
        sections[split] = sorted({d.provenance["wsj_section"] for d in batch if "wsj_section" in d.provenance})

    manifest = {
        "schema_version": 1,
        "dataset": dataset_name,
        "offset_unit": "unicode_codepoints_exclusive_end",
        "sentence_separator_policy": "single space; explicit UD paragraph markers become double newline",
        "gold_separate_from_inputs": True,
        "counts": counts,
        "observed_wsj_sections": sections,
        "note": "A split with no source files is omitted; the manifest does not imply complete WSJ coverage.",
    }
    if wsj_coverage is not None:
        manifest["wsj_article_coverage"] = wsj_coverage
    target.mkdir(parents=True, exist_ok=True)
    path = target / "manifest.json"
    tmp_manifest = target / ".manifest.tmp"
    tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp_manifest, path)
    return manifest


def read_jsonl(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as f:
        for line_num, line in enumerate(f, 1):
            if not line.strip():
                raise DataError(f"Blank JSONL row in {path}:{line_num}")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise DataError(f"Malformed JSONL in {path}:{line_num}: {exc}") from exc
            if not isinstance(record, dict):
                raise DataError(f"Expected a JSON object in {path}:{line_num}")
            records.append(record)
    return records


def validate_dataset(folder: Path) -> dict[str, int]:
    if not (folder / "manifest.json").is_file():
        raise DataError(f"Missing manifest.json in {folder}")
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise DataError(f"Malformed manifest.json in {folder}: {exc}") from exc
    splits = ("train", "dev", "test")
    reported_counts = manifest.get("counts") if isinstance(manifest, dict) else None
    if not isinstance(reported_counts, dict) or not reported_counts or set(reported_counts).difference(splits):
        raise DataError(f"Invalid split counts in manifest.json in {folder}")
    counts = Counter()
    seen: set[str] = set()
    for split in splits:
        text_path = folder / split / "documents.jsonl"
        gold_path = folder / split / "gold.jsonl"
        if split not in reported_counts:
            if text_path.exists() or gold_path.exists():
                raise DataError(f"Data for {split} is absent from manifest.json")
            continue
        if not text_path.is_file() or not gold_path.is_file():
            raise DataError(f"Missing text or gold data for {split} in {folder}")
        docs = read_jsonl(text_path)
        gold = read_jsonl(gold_path)
        reported = reported_counts[split]
        if not isinstance(reported, dict) or not docs or reported.get("documents") != len(docs):
            raise DataError(f"Manifest disagrees with {split} document count")
        if len(docs) != len(gold):
            raise DataError(f"Mismatched documents/gold rows for {split}")
        gold_by_id = {}
        for answer in gold:
            doc_id = answer.get("document_id")
            if not isinstance(doc_id, str) or not doc_id or doc_id in gold_by_id:
                raise DataError(f"Missing or duplicate gold document ID in {split}: {doc_id!r}")
            gold_by_id[doc_id] = answer
        for doc in docs:
            doc_id = doc.get("document_id")
            if not isinstance(doc_id, str) or doc_id not in gold_by_id:
                raise DataError(f"Missing matching gold record in {split} for {doc_id!r}")
            if doc_id in seen:
                raise DataError(f"Duplicate document ID within or across splits: {doc_id}")
            seen.add(doc_id)
            if doc.get("split") != split:
                raise DataError(f"Incorrect split field for {doc_id}")
            ends = gold_by_id[doc_id].get("sentence_end_offsets")
            starts = doc.get("paragraph_start_offsets")
            if not isinstance(doc.get("text"), str):
                raise DataError(f"Missing document text for {doc_id}")
            if not isinstance(ends, list) or any(type(e) is not int for e in ends):
                raise DataError(f"Invalid gold offsets for {doc_id}")
            if not isinstance(starts, list) or any(type(p) is not int for p in starts):
                raise DataError(f"Invalid paragraph offsets for {doc_id}")
            if "raw_sentence_end_offsets" in doc or "sentence_end_offsets" in doc:
                raise DataError(f"Gold sentence offsets present in model input for {doc_id}")
            raw_ends = gold_by_id[doc_id].get("raw_sentence_end_offsets")
            if raw_ends is not None and not isinstance(raw_ends, list):
                raise DataError(f"Invalid raw offsets for {doc_id}")
            provenance = doc.get("provenance", {})
            if not isinstance(provenance, dict):
                raise DataError(f"Invalid provenance for {doc_id}")
            Document(
                doc_id, doc.get("source"), split, doc["text"], tuple(ends), tuple(starts),
                provenance=provenance,
                raw_sentence_end_offsets=tuple(raw_ends) if raw_ends is not None else None,
            ).validate()
            counts[split] += 1
            counts[split + "_sentences"] += len(ends)
        if reported.get("sentences") != counts[split + "_sentences"]:
            raise DataError(f"Manifest disagrees with {split} sentence count")
    return dict(counts)
