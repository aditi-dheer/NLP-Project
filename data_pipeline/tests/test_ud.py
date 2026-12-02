import tempfile
import unittest
from pathlib import Path

from sbd_corpora import DataError
from sbd_corpora.ud import collect_ud, convert_ud_file


UD_SAMPLE = """# newdoc id = review-1
# sent_id = review-1-1
# text = Hello world.
1\tHello\t_\tINTJ\t_\t_\t0\troot\t_\t_
2\tworld\t_\tNOUN\t_\t_\t1\tobj\t_\tSpaceAfter=No
3\t.\t_\tPUNCT\t_\t_\t1\tpunct\t_\t_

# newpar id = paragraph-2
# sent_id = review-1-2
# text = Can't go!
1-2\tCan't\t_\t_\t_\t_\t_\t_\t_\t_
1\tCa\tcan\tAUX\t_\t_\t3\taux\t_\t_
2\tn't\tnot\tPART\t_\t_\t3\tadvmod\t_\t_
3\tgo\tgo\tVERB\t_\t_\t0\troot\t_\tSpaceAfter=No
4\t!\t!\tPUNCT\t_\t_\t3\tpunct\t_\t_

# newdoc id = review-2
# sent_id = review-2-1
# text = Café is here.
1\tCafé\t_\tNOUN\t_\t_\t0\troot\t_\t_
2\tis\t_\tAUX\t_\t_\t1\tcop\t_\t_
3\there\t_\tADV\t_\t_\t1\tadvmod\t_\tSpaceAfter=No
4\t.\t_\tPUNCT\t_\t_\t1\tpunct\t_\t_
"""


class UdTests(unittest.TestCase):
    def test_multi_document_paragraph_alignment(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "en_ewt-ud-test.conllu"
            path.write_text(UD_SAMPLE, encoding="utf-8")
            documents = convert_ud_file(path, domain="ewt")
            self.assertEqual(len(documents), 2)
            first, second = documents
            self.assertEqual(first.doc_id, "ud:ewt:review-1")
            self.assertEqual(first.split, "test")
            self.assertEqual(first.text, "Hello world.\n\nCan't go!")
            self.assertEqual(first.sentence_end_offsets, (len("Hello world."), len(first.text)))
            self.assertEqual(first.paragraph_start_offsets, (0, len("Hello world.") + 2))
            self.assertEqual(second.text, "Café is here.")
            self.assertEqual(second.sentence_end_offsets, (len(second.text),))

    def test_missing_text_reconstructs_mwt_surface(self):
        body = """# newdoc id = x
# sent_id = x-1
1-2\tcan't\t_\t_\t_\t_\t_\t_\t_\tSpaceAfter=No
1\tca\t_\tAUX\t_\t_\t0\troot\t_\t_
2\tn't\t_\tPART\t_\t_\t1\tadvmod\t_\t_
3\t.\t_\tPUNCT\t_\t_\t1\tpunct\t_\t_
"""
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "en_gum-ud-train.conllu"
            path.write_text(body, encoding="utf-8")
            document, = convert_ud_file(path, domain="gum")
            self.assertEqual(document.text, "can't.")
            self.assertEqual(document.sentence_end_offsets, (len("can't."),))
            self.assertEqual(document.provenance["reconstructed_sentences"], "1")

    def test_duplicate_doc_ids_fail_across_official_splits(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "en_gum-ud-train.conllu").write_text(UD_SAMPLE, encoding="utf-8")
            (folder / "en_gum-ud-test.conllu").write_text(UD_SAMPLE, encoding="utf-8")
            with self.assertRaisesRegex(DataError, "Duplicate UD document ID"):
                collect_ud(folder, "gum")

    def test_treebank_checkout_uses_published_files_only(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            (folder / "en_ewt-ud-test.conllu").write_text(UD_SAMPLE)
            working = folder / "not-to-release" / "sources"
            working.mkdir(parents=True)
            (working / "review-1.xml.conllu").write_text(UD_SAMPLE)
            docs = collect_ud(folder, "ewt")
            self.assertEqual([doc.doc_id for doc in docs], ["ud:ewt:review-1", "ud:ewt:review-2"])

    def test_nested_split_files_without_a_release_at_root(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            nested = folder / "dev"
            nested.mkdir()
            (nested / "reviews-dev.conllu").write_text(UD_SAMPLE)
            self.assertEqual([doc.split for doc in collect_ud(folder, "ewt")], ["dev", "dev"])
