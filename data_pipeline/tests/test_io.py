import json
import tempfile
import unittest
from pathlib import Path

from sbd_corpora import DataError, Document
from sbd_corpora.cli import main
from sbd_corpora.io import read_jsonl, validate_dataset, write_dataset


class IoTests(unittest.TestCase):
    def test_separate_text_from_gold(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            document = Document(
                "wsj_2401", "wsj", "dev", "Hi. Again!", (3, 10),
                provenance={"wsj_section": "24", "alignment": "detokenized"},
            )
            manifest = write_dataset([document], out, "wsj")
            data, = read_jsonl(out / "wsj/dev/documents.jsonl")
            gold, = read_jsonl(out / "wsj/dev/gold.jsonl")
            self.assertNotIn("sentence_end_offsets", data)
            self.assertEqual(gold["sentence_end_offsets"], [3, 10])
            self.assertEqual(manifest["counts"]["dev"]["documents"], 1)
            self.assertEqual(validate_dataset(out / "wsj"), {"dev": 1, "dev_sentences": 2})

    def test_preserves_splits_without_mixing_docs(self):
        from sbd_corpora.wsj import collect_wsj
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            for name in ("wsj_0001.pos", "wsj_0301.pos", "wsj_2301.pos"):
                (path / name).write_text("Hello\tUH\n.\t.\n\n", encoding="utf-8")
            docs = collect_wsj(path)
            write_dataset(docs, path / "out", "wsj")
            self.assertEqual(validate_dataset(path / "out/wsj"), {
                "train": 1, "train_sentences": 1,
                "dev": 1, "dev_sentences": 1,
                "test": 1, "test_sentences": 1,
            })
            (path / "out/wsj/train/documents.jsonl").read_text(encoding="utf-8")

    def test_cannot_reuse_output_with_stale_splits(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            write_dataset([Document("one", "wsj", "train", "A.", (2,))], root, "wsj")
            with self.assertRaisesRegex(DataError, "stale splits"):
                write_dataset([Document("two", "wsj", "test", "B.", (2,))], root, "wsj")

    def test_gold_rows_join_by_document_id(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "wsj"
            docs = [Document("a", "wsj", "dev", "Hi.", (3,)), Document("b", "wsj", "dev", "Go! No.", (3, 7))]
            write_dataset(docs, folder.parent, folder.name)
            path = folder / "dev/gold.jsonl"
            first, second = path.read_text().splitlines(keepends=True)
            path.write_text(second + first)
            self.assertEqual(validate_dataset(folder), {"dev": 2, "dev_sentences": 3})
            path.write_text(first + first)
            with self.assertRaisesRegex(DataError, "duplicate gold"):
                validate_dataset(folder)
            path.write_text(first + second.replace('"b"', '"c"'))
            with self.assertRaisesRegex(DataError, "Missing matching gold"):
                validate_dataset(folder)

    def test_missing_manifest_split_files(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "wsj"
            write_dataset([Document("a", "wsj", "dev", "Hi.", (3,))], folder.parent, folder.name)
            (folder / "dev/gold.jsonl").unlink()
            (folder / "dev/documents.jsonl").unlink()
            with self.assertRaisesRegex(DataError, "Missing text or gold data for dev"):
                validate_dataset(folder)

    def test_manifest_count_mismatches(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "wsj"
            manifest = write_dataset([Document("a", "wsj", "dev", "Hi.", (3,))], folder.parent, folder.name)
            for field in ("documents", "sentences"):
                with self.subTest(field=field):
                    manifest["counts"]["dev"][field] += 1
                    (folder / "manifest.json").write_text(json.dumps(manifest))
                    with self.assertRaisesRegex(DataError, "Manifest disagrees"):
                        validate_dataset(folder)
                    manifest["counts"]["dev"][field] -= 1

    def test_paragraph_offset_outside_text(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "wsj"
            write_dataset([Document("a", "wsj", "dev", "Hi.", (3,))], folder.parent, folder.name)
            path = folder / "dev/documents.jsonl"
            doc, = read_jsonl(path)
            doc["paragraph_start_offsets"] = [0, 3]
            path.write_text(json.dumps(doc) + "\n")
            with self.assertRaisesRegex(DataError, "Paragraph offset outside"):
                validate_dataset(folder)

    def test_wsj_cli_smoke(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            source = path / "wsj_2301.pos"
            source.write_text("One\tCD\nworks\tVBZ\n.\t.\n\n", encoding="utf-8")
            self.assertEqual(main(["wsj", "--input", str(source), "--output", str(path / "out")]), 0)
            self.assertEqual(main(["validate", "--dataset", str(path / "out/wsj")]), 0)

    def test_duplicate_document_id_across_splits(self):
        one = Document("dup", "wsj", "train", "Hi.", (3,))
        two = Document("dup", "wsj", "test", "Bye.", (4,))
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(DataError):
                write_dataset([one, two], Path(root), "wsj")
