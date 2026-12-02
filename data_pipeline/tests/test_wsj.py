import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from sbd_corpora import DataError, align_wsj_raw, collect_wsj, convert_wsj_file, detokenize_wsj
from sbd_corpora.cli import main
from sbd_corpora.wsj import read_mrg_sentences


class WsjTests(unittest.TestCase):
    def test_pos_alignment_to_original_text(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            pos = folder / "wsj_0001.pos"
            pos.write_text("Mr.\tNNP\nSmith\tNNP\nspoke\tVBD\n.\t.\n\nHe\tPRP\nleft\tVBD\n.\t.\n", encoding="utf-8")
            raw_root = folder / "raw"
            raw_root.mkdir()
            text = "Mr. Smith spoke. He left."
            (raw_root / "wsj_0001.txt").write_text(text, encoding="utf-8")
            doc = convert_wsj_file(pos, raw_root)
            self.assertEqual(doc.text, text)
            self.assertEqual(doc.split, "train")
            self.assertEqual(doc.sentence_end_offsets, (len("Mr. Smith spoke."), len(text)))
            self.assertEqual(doc.provenance["alignment"], "raw")

    def test_reconstructed_text_does_not_expose_sentence_boundaries(self):
        text, ends = detokenize_wsj([["Hello", "."], ["No", "."]])
        self.assertEqual(text, "Hello. No.")
        self.assertEqual(ends, (6, 10))
        self.assertNotIn("\n", text)

    def test_tree_parser_skips_empty_trace(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "wsj_2301.mrg"
            path.write_text(
                "(TOP (S (NP-SBJ (NNP Bugs)) (VP (VBZ runs)) (. .)))\n"
                "(TOP (S (NP-SBJ (-NONE- *T*-1)) (VP (VBZ hops)) (. !)))",
                encoding="utf-8",
            )
            self.assertEqual(read_mrg_sentences(path), [["Bugs", "runs", "."], ["hops", "!"]])
            doc = convert_wsj_file(path)
            self.assertEqual(doc.split, "dev")
            self.assertEqual(doc.text, "Bugs runs. hops!")

    def test_unexplained_raw_text_fails(self):
        with self.assertRaises(DataError):
            align_wsj_raw([["Hello", "world", "."]], "Hello [extra] world.")

    def test_quotes_and_unicode_offsets(self):
        text = '“Café” is open.'
        ends = align_wsj_raw([["``", "Café", "''", "is", "open", "."]], text)
        self.assertEqual(ends, (len(text),))
        self.assertLess(len(text), len(text.encode("utf-8")))

    def test_course_files_convert_once_per_section_via_cli(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            inputs = folder / "input"
            inputs.mkdir()
            (inputs / "WSJ_23.words").write_text("Café\n!\n\nYes\n.", encoding="utf-8")
            (inputs / "WSJ_24.words").write_text("Done\n.\n", encoding="utf-8")
            (inputs / "WSJ_24.pos").write_text("Done\tVBN\n.\t.\n", encoding="utf-8")
            (inputs / "WSJ_24_sys.pos").write_text("example predictions", encoding="utf-8")
            output = folder / "output"
            with redirect_stdout(io.StringIO()):
                self.assertEqual(main(["wsj", "--input", str(inputs), "--output", str(output)]), 0)
            dev = output / "wsj" / "dev"
            docs = [json.loads(row) for row in (dev / "documents.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([doc["document_id"] for doc in docs], ["wsj_23", "wsj_24"])
            self.assertEqual(docs[0]["text"], "Café! Yes.")
            self.assertEqual(docs[1]["provenance"]["input_file"], "WSJ_24.pos")
            gold = [json.loads(row) for row in (dev / "gold.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([row["sentence_end_offsets"] for row in gold], [[5, 10], [5]])

    def test_paired_token_files_must_agree_on_boundaries(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "WSJ_24.words").write_text("A\n.\n\nB\n.\n", encoding="utf-8")
            (folder / "WSJ_24.pos").write_text("A N\n. .\nB N\n. .\n", encoding="utf-8")
            with self.assertRaisesRegex(DataError, "Conflicting WSJ token files"):
                collect_wsj(folder)

    def test_words_requires_one_token_per_nonblank_line(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "WSJ_23.words"
            path.write_text("One\ntwo tokens\n", encoding="utf-8")
            with self.assertRaisesRegex(DataError, "Expected one token per line"):
                convert_wsj_file(path)

    def test_raw_offsets_preserve_crlf_and_unicode(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            path = folder / "WSJ_23.words"
            path.write_text("Café\n!\n\nYes\n.\n", encoding="utf-8")
            text = "Café!\r\nYes.\r\n"
            (folder / "WSJ_23.raw").write_bytes(text.encode("utf-8"))
            document = convert_wsj_file(path, raw_root=folder)
            self.assertEqual(document.text, text)
            self.assertEqual(document.sentence_end_offsets, (5, 11))

    def test_detokenize_ptb_delimiters_and_punctuation_at_sentence_start(self):
        tokens = [["A", "-LRB-", "word", "-RRB-", "."], ["...", "Maybe", "."]]
        text, ends = detokenize_wsj(tokens)
        self.assertEqual(text, "A (word). ... Maybe.")
        self.assertEqual(ends, (9, 20))

    def test_wsj_combined_sections_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "WSJ_02-21.pos"
            path.write_text("Test\tNN\n.\t.\n\n", encoding="utf-8")
            with self.assertRaisesRegex(DataError, "Cannot infer a single WSJ section"):
                convert_wsj_file(path)
