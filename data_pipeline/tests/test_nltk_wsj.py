import io
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from sbd_corpora.io import validate_dataset, write_dataset
from sbd_corpora.model import DataError
from sbd_corpora.nltk_wsj import collect_nltk_wsj, collect_paired_wsj
from sbd_corpora.wsj import align_wsj_raw, convert_wsj_file

TREES = "((S (NN Café) (. .)))\n((S (NN Stop) (. !)))"


class RawArticleTests(unittest.TestCase):
    def bundle(self, folder, trees, raw):
        path = folder / "treebank.zip"
        with ZipFile(path, "w") as archive:
            archive.writestr("treebank/combined/wsj_0001.mrg", trees)
            if raw is not None:
                archive.writestr("treebank/raw/wsj_0001", raw)
        return path

    def test_raw_offsets_survive_removing_markers_crlf_and_sentence_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            raw = ".START \r\n\r\nCafé. .START\r\n\n\tStop!  \n"
            for encoding in ("utf-8", "iso-8859-1"):
                with self.subTest(encoding=encoding):
                    doc, = collect_nltk_wsj(self.bundle(folder, TREES, raw.encode(encoding)))
                    self.assertEqual(doc.text, "Café. Stop!")
                    self.assertEqual(doc.sentence_end_offsets, (5, 11))
                    source_ends = [raw.index("Café.") + 5, raw.index("Stop!") + 5]
                    self.assertEqual(doc.gold_record()["raw_sentence_end_offsets"], source_ends)
                    self.assertEqual(doc.provenance["raw_encoding"], encoding)
                    self.assertNotIn("raw_sentence_end_offsets", doc.document_record())
                    self.assertEqual([raw[end-1] for end in source_ends], [".", "!"])

    def test_extensionless_ptb_raw_and_archive_paths_agree(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            tree_file = folder / "wsj_0001.mrg"
            raw_file = folder / "wsj_0001"
            tree_file.write_text(TREES)
            raw = ".START\nCafé.\nStop!"
            raw_file.write_text(raw)
            doc = convert_wsj_file(tree_file, folder)
            zipped, = collect_nltk_wsj(self.bundle(folder, TREES, raw))
            self.assertEqual(doc.gold_record(), zipped.gold_record())
            self.assertEqual(doc.text, zipped.text)

    def test_ptb_typographical_equivalents_consume_only_source_characters(self):
        sentences = [["S.p.A.", r"2\/3", "...", "U.S.", ".", "''"], ["Done", "."]]
        text = 'S.p. A. 2/ 3 . . . U.S." Done.'
        self.assertEqual(align_wsj_raw(sentences, text), (text.index('"') + 1, len(text)))
        with self.assertRaises(DataError):
            align_wsj_raw([["foo", ".", "bar"]], "foo bar")

    def test_failed_article_is_fully_detokenized(self):
        with tempfile.TemporaryDirectory() as tmp:
            doc, = collect_nltk_wsj(self.bundle(Path(tmp), TREES, "Café. Unknown. Stop!"))
            self.assertEqual(doc.text, "Café. Stop!")
            self.assertEqual(doc.provenance["fallback_reason"], "token_mismatch")
            self.assertNotIn("raw_sentence_end_offsets", doc.gold_record())

    def test_missing_article_part_is_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(DataError, "Unpaired NLTK"):
                collect_nltk_wsj(self.bundle(Path(tmp), TREES, None))

    def test_invalid_original_gold_coordinate_fails_dataset_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            doc, = collect_nltk_wsj(self.bundle(folder, TREES, "Café. Stop!"))
            write_dataset([doc], folder, "wsj")
            gold_path = folder / "wsj/train/gold.jsonl"
            gold = json.loads(gold_path.read_text())
            gold["raw_sentence_end_offsets"][-1] = 10000
            gold_path.write_text(json.dumps(gold) + "\n")
            with self.assertRaisesRegex(DataError, "Invalid original raw offsets"):
                validate_dataset(folder / "wsj")

    def test_course_archives_pair_by_article_name_and_report_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            parses, raw = folder / "parses.tgz", folder / "raw.zip"
            with tarfile.open(parses, "w:gz") as archive:
                for name in ("00/wsj_0001.mrg", "03/wsj_0301.mrg"):
                    member = tarfile.TarInfo(name)
                    member.size = len(TREES.encode())
                    archive.addfile(member, io.BytesIO(TREES.encode()))
            with ZipFile(raw, "w") as archive:
                archive.writestr("raw/00/wsj_0001", ".START\nCafé.\nStop!")
                archive.writestr("raw/00/wsj_0002", "Extra raw material.")
            report = {}
            train, test = collect_paired_wsj(parses, raw, report=report)
            self.assertEqual(train.provenance["alignment"], "raw")
            self.assertEqual(test.provenance["fallback_reason"], "missing_raw")
            self.assertEqual((train.split, test.split), ("train", "test"))
            self.assertEqual(report, {
                "parsed_articles": 2, "raw_articles": 2,
                "raw_without_trees": ["wsj_0002"], "trees_without_raw": ["wsj_0301"],
            })
