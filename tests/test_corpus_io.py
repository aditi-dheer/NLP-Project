import json

import pytest

from sentsplit.baselines import PunctBaseline
from sentsplit.io import read_docs, read_offsets, write_offsets
from sentsplit.scorer import score


def write_rows(path, rows):
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


def test_corpus_jsonl_runs_through_team_scorer(tmp_path):
    rows = [
        {"document_id": "ud:demo:café", "text": "Café.\r\nÇa va?", "split": "dev"},
        {"document_id": "wsj_24", "text": "Stop! Go."},
    ]
    docs = read_docs(write_rows(tmp_path / "documents.jsonl", rows))
    gold = read_offsets(write_rows(tmp_path / "gold.jsonl", [
        {"document_id": "wsj_24", "sentence_end_offsets": [5, 9]},
        {"document_id": "ud:demo:café", "sentence_end_offsets": [5, 13]},
    ]))
    assert docs["ud:demo:café"] == rows[0]["text"]
    result = score(docs, gold, PunctBaseline().predict(docs))["ALL"]
    assert (result["tp"], result["fp"], result["fn"]) == (4, 0, 0)


def test_single_corpus_reference(tmp_path):
    gold = write_rows(tmp_path / "gold.jsonl", [
        {"document_id": "a", "sentence_end_offsets": [2, 4]},
    ])
    assert read_offsets(gold) == {"a": [2, 4]}


def test_legacy_inputs_keep_arbitrary_document_ids(tmp_path):
    docs = write_rows(tmp_path / "docs.jsonl", [
        {"id": 42, "text": "Hi."},
        {"id": "ud:demo:x", "document_id": "ud:demo:x", "text": "Bye."},
    ])
    assert read_docs(docs) == {"42": "Hi.", "ud:demo:x": "Bye."}

    gold = {"document_id": [3], "id": [2], "sentence_end_offsets": [9, 4]}
    path = tmp_path / "legacy.jsonl"
    write_offsets(path, gold)
    assert read_offsets(path) == {**gold, "sentence_end_offsets": [4, 9]}


@pytest.mark.parametrize(("reader", "field", "value"), [
    (read_docs, "text", "End."),
    (read_offsets, "sentence_end_offsets", [4]),
])
def test_jsonl_rejects_conflicting_and_duplicate_ids(tmp_path, reader, field, value):
    row = {"document_id": "a", field: value}
    path = tmp_path / "records.jsonl"
    with pytest.raises(ValueError, match="conflicting id and document_id"):
        reader(write_rows(path, [{**row, "id": "b"}]))
    with pytest.raises(ValueError, match="duplicate document ID 'a'"):
        reader(write_rows(path, [row, {"id": "a", field: value}]))


def test_legacy_offsets_reject_duplicate_document_ids(tmp_path):
    path = tmp_path / "gold.json"
    path.write_text('{"same": [2], "same": [8]}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate JSON key 'same'"):
        read_offsets(path)
