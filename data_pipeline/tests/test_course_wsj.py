import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile

from sbd_corpora import DataError, Document
from sbd_corpora.course_wsj import _token_digest, audit_course_coverage, collect_course_wsj, read_article_counts


class CourseWsjTests(unittest.TestCase):
    def test_coverage_distinguishes_partial_absent_and_complete_sections(self):
        counts = {"wsj_2200": 2, "wsj_2201": 1, "wsj_2300": 2, "wsj_2400": 2}
        article = Document("wsj_2200", "wsj", "train", "A. B.", (2, 5), provenance={"wsj_section": "22"})
        dev23 = replace(article, doc_id="wsj_2300", split="dev", provenance={"wsj_section": "23"})
        dev24 = replace(dev23, doc_id="wsj_2400", provenance={"wsj_section": "24"})
        extra22 = replace(article, doc_id="wsj_2201", text="A.", sentence_end_offsets=(2,))
        with patch("sbd_corpora.course_wsj.read_article_counts", return_value=counts):
            report = audit_course_coverage([article, dev24])
            self.assertFalse(report["complete"])
            self.assertEqual(report["incomplete_sections"], ["22", "23"])
            rows = report["sections"]
            self.assertEqual(rows["22"]["status"], "partial")
            self.assertEqual(rows["22"]["missing_article_ids"], ["wsj_2201"])
            self.assertEqual(rows["22"]["available_sentences"], 2)
            self.assertEqual(rows["22"]["missing_sentences"], 1)
            self.assertEqual(rows["23"]["status"], "absent")
            self.assertEqual(rows["24"]["status"], "complete")
            self.assertTrue(audit_course_coverage([extra22, dev24, article, dev23])["complete"])

    def test_coverage_rejects_mislabeled_or_duplicate_articles(self):
        doc = Document("wsj_2200", "wsj", "train", "A.", (2,), provenance={"wsj_section": "22"})
        cases = [
            ([doc, doc], "Duplicate"),
            ([replace(doc, doc_id="wsj_22")], "Unknown"),
            ([replace(doc, source="ud")], "Incorrect source"),
            ([replace(doc, provenance={"wsj_section": "23"})], "Incorrect source or section"),
            ([replace(doc, split="dev")], "Incorrect split"),
            ([replace(doc, text="A. B.", sentence_end_offsets=(2, 5))], "Incorrect sentence count"),
        ]
        with patch("sbd_corpora.course_wsj.read_article_counts", return_value={"wsj_2200": 1}):
            for docs, error in cases:
                with self.subTest(error=error), self.assertRaisesRegex(DataError, error):
                    audit_course_coverage(docs)

    def test_index_covers_original_articles_and_checked_section_counts(self):
        counts = read_article_counts()
        self.assertEqual(len(counts), 2312)
        self.assertEqual(sum(counts.values()), 49208)
        self.assertEqual(list(counts), sorted(counts))
        self.assertEqual(counts["wsj_0001"], 2)
        # Double blank lines in the independent course chunking archive delimit
        # these sections even though the POS archive preserves only sentence breaks.
        expected = [1989, 1480, 2265, 2134, 1827, 2163, 477, 2069, 1942, 2236,
                    2124, 2481, 2182, 2118, 2785, 1771, 2262, 1844, 2012, 1671]
        for section, count in enumerate(expected, start=2):
            total = sum(size for key, size in counts.items() if key[4:6] == f"{section:02}")
            self.assertEqual(total, count)

    def test_restore_article_text_and_offsets_across_split_boundary(self):
        tagged_name = "WSJ_02-21.pos"
        words_name = "WSJ_23.words"
        sources = [
            (tagged_name, range(2, 22), _token_digest([["Café", "."], ["Ok", "!"], ["Done", "."]])),
            (words_name, range(23, 24), _token_digest([["Why", "?"]])),
        ]
        counts = {"wsj_0200": 2, "wsj_0300": 1, "wsj_2300": 1}
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "course.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("course/" + tagged_name, "Café N\n. .\n\nOk N\n! .\n\nDone N\n. .\n")
                bundle.writestr("course/" + words_name, "Why\n?\n")
                bundle.writestr("course/WSJ_23_sys.pos", "predicted POS")
            with patch("sbd_corpora.course_wsj.COURSE_SOURCES", sources), \
                 patch("sbd_corpora.course_wsj.read_article_counts", return_value=counts):
                docs = collect_course_wsj(archive)
            self.assertEqual([doc.doc_id for doc in docs], list(counts))
            self.assertEqual([doc.split for doc in docs], ["train", "test", "dev"])
            self.assertEqual([doc.text for doc in docs], ["Café. Ok!", "Done.", "Why?"])
            self.assertEqual([doc.sentence_end_offsets for doc in docs], [(5, 9), (5,), (4,)])
            self.assertEqual(docs[0].provenance["alignment"], "detokenized")

    def test_fingerprint_rejects_reordered_sentences_with_identical_counts(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "course.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("WSJ_02-21.pos", "B N\n\nA N\n")
            sources = [("WSJ_02-21.pos", range(2, 22), _token_digest([["A"], ["B"]]))]
            with patch("sbd_corpora.course_wsj.COURSE_SOURCES", sources), \
                 self.assertRaisesRegex(DataError, "Unrecognized token sequence"):
                collect_course_wsj(archive)

    def test_rejects_ambiguous_archive_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            archive = Path(tmp) / "course.zip"
            with ZipFile(archive, "w") as bundle:
                bundle.writestr("first/WSJ_02-21.pos", "A N\n")
                bundle.writestr("second/WSJ_02-21.pos", "B N\n")
            with self.assertRaisesRegex(DataError, "Expected one WSJ_02-21.pos"):
                collect_course_wsj(archive)
