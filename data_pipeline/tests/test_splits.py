import unittest
from pathlib import Path

from sbd_corpora.model import DataError
from sbd_corpora.splits import split_for_wsj_section, ud_split_from_path, wsj_section_from_path


class SplitTests(unittest.TestCase):
    def test_exact_wsj_sections(self):
        for section in ("00", "01", "02", "07", "08", "22"):
            self.assertEqual(split_for_wsj_section(section), "train")
        for section in ("23", "24"):
            self.assertEqual(split_for_wsj_section(section), "dev")
        for section in ("03", "04", "05", "06"):
            self.assertEqual(split_for_wsj_section(section), "test")
        with self.assertRaises(DataError):
            split_for_wsj_section("25")

    def test_section_file_names(self):
        self.assertEqual(wsj_section_from_path(Path("wsj_0201.mrg")), "02")
        self.assertEqual(wsj_section_from_path(Path("WSJ_24.pos")), "24")
        self.assertEqual(wsj_section_from_path(Path("00/wsj_0001.mrg")), "00")
        with self.assertRaises(DataError):
            wsj_section_from_path(Path("WSJ_02-21.pos"))

    def test_full_partition_has_no_overlap(self):
        from sbd_corpora.splits import WSJ_SECTIONS
        all_sections = [section for partition in WSJ_SECTIONS.values() for section in partition]
        self.assertEqual(len(all_sections), len(set(all_sections)))
        self.assertEqual(len(all_sections), 25)
        self.assertEqual(set(all_sections), {f"{i:02d}" for i in range(25)})

    def test_ud_official_split(self):
        self.assertEqual(ud_split_from_path(Path("en_ewt-ud-train.conllu")), "train")
        self.assertEqual(ud_split_from_path(Path("en_gum-ud-test.conllu")), "test")
        with self.assertRaises(DataError):
            ud_split_from_path(Path("texts.conllu"))
