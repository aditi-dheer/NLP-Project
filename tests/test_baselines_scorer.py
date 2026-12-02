"""Tests for the baselines (Systems A, B), the official scorer and the
error-analysis script.  Run: python -m pytest tests -q"""
import json, os, subprocess, sys

import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from sentsplit import evaluate as local_eval
from sentsplit.baselines import PunctBaseline, RuleSplitter
from sentsplit.error_analysis import categorize, count_table, find_errors, sample
from sentsplit.io import read_docs, read_offsets, write_docs, write_offsets
from sentsplit.scorer import (candidate_recall, normalize, punct_error_rate, score,
                              validate)
import make_fixtures

A, B = PunctBaseline(), RuleSplitter()


def ends(text, *sentences):
    """Gold offsets for the given sentences, located in order inside text."""
    out, pos = [], 0
    for s in sentences:
        i = text.index(s, pos)
        out.append(i + len(s))
        pos = i + len(s)
    return out


@pytest.fixture(scope="module")
def fx(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("fxb"))
    make_fixtures.make_split(os.path.join(out, "dev"), 40, "news", 2)
    make_fixtures.make_split(os.path.join(out, "shift"), 40, "shift", 4)
    ld = lambda n: (read_docs(f"{out}/{n}/docs"), read_offsets(f"{out}/{n}/gold.json"), f"{out}/{n}")
    return {"dev": ld("dev"), "shift": ld("shift")}


# ---------------------------------------------------------- System A --------
def test_a_splits_after_every_terminal_mark():
    t = "Mr. Smith arrived. He left!"
    assert A.split_offsets(t) == [3, 18, 27]


def test_a_includes_closing_quote_and_final_offset():
    t = 'He said "Stop." Then he left.\n'
    assert A.split_offsets(t) == ends(t, 'He said "Stop."', "Then he left.")


def test_baselines_handle_empty_docs():
    assert A.split_offsets("") == [] and B.split_offsets("   \n") == []
    assert B.split_offsets("no punctuation at all") == [21]


# ---------------------------------------------------------- System B --------
def test_b_titles_and_initials_do_not_split():
    t = "Mr. Smith met Dr. J. R. Jones. They talked."
    assert B.split_offsets(t) == ends(t, "Mr. Smith met Dr. J. R. Jones.", "They talked.")


def test_b_sentence_final_abbreviation_before_starter():
    t = "The firm is based in the U.S. The economy grew."
    assert B.split_offsets(t) == ends(t, "the U.S.", "grew.")


def test_b_abbreviation_before_lowercase_or_number_does_not_split():
    t = "The U.S. economy grew approx. 5 percent, e.g. in Texas."
    assert B.split_offsets(t) == [len(t)]


def test_b_exclamation_inside_quote_before_lowercase():
    t = '"Wow!" he said. It worked?  Yes.'
    assert B.split_offsets(t) == ends(t, "he said.", "It worked?", "Yes.")


def test_b_headings_and_paragraphs():
    t = "Introduction\nThe study began. It ended.\n\nResults\nIt worked."
    assert B.split_offsets(t) == ends(t, "Introduction", "began.", "ended.", "Results", "worked.")


def test_b_does_not_split_hard_wrapped_lines():
    t = "The company said that its\nprofits rose sharply.\nAnalysts were\nsurprised."
    assert B.split_offsets(t) == ends(t, "sharply.", "surprised.")


def test_b_extra_abbreviations_are_respected():
    t = "See Tab. 4 for details. Then stop."
    assert RuleSplitter().split_offsets(t) == ends(t, "details.", "stop.")  # lowercase rule
    t2 = "See Tab. Four is wrong."
    assert RuleSplitter(extra_titles=["Tab."]).split_offsets(t2) == [len(t2)]


def test_b_beats_a_on_fixtures(fx):
    for split in ("dev", "shift"):
        docs, gold, _ = fx[split]
        fa = score(docs, gold, A.predict(docs))["ALL"]["f1"]
        fb = score(docs, gold, B.predict(docs))["ALL"]["f1"]
        assert fb > fa + 0.1, (split, fa, fb)


# ---------------------------------------------------------- scorer ----------
def test_scorer_hand_example():
    text = "Aaa. Bbb. Ccc."          # gold ends 4, 9, 14
    s = score({"d": text}, {"d": [4, 9, 14]}, {"d": [4, 6, 14]})["ALL"]
    assert (s["tp"], s["fp"], s["fn"]) == (2, 1, 1)
    assert s["precision"] == pytest.approx(2 / 3) and s["f1"] == pytest.approx(2 / 3)


def test_scorer_ignores_whitespace_differences():
    text = "One.  Two.\n"
    assert normalize(text, [6, 11, 5]) == [4, 10]
    s = score({"d": text}, {"d": [4, 10]}, {"d": [6, 11]})["ALL"]
    assert s["f1"] == 1.0


def test_scorer_ignore_final_and_missing_docs():
    docs = {"a": "One. Two.", "b": "Three."}
    gold = {"a": [4, 9], "b": [6]}
    s = score(docs, gold, {"a": [4, 9]}, ignore_final=True)["ALL"]
    assert (s["tp"], s["fp"], s["fn"]) == (1, 0, 0)
    s = score(docs, gold, {"a": [4, 9]})["ALL"]          # doc b missing -> FN
    assert (s["tp"], s["fn"]) == (2, 1)


def test_scorer_group_by_prefix_and_dir():
    docs = {"ewt_1": "A. B.", "gum_1": "C. D.", "gentle\\legal\\x": "E."}
    gold = {k: B.split_offsets(v) for k, v in docs.items()}
    res = score(docs, gold, gold, group_by="prefix")
    assert list(res) == ["ALL", "ewt", "gum", "x"]   # "ALL" first, then sorted
    res = score(docs, gold, gold, group_by="dir")
    assert "gentle/legal" in res and res["ALL"]["docs"] == 3


def test_validate_reports_problems():
    docs = {"a": "One. Two."}
    probs = validate(docs, {"a": [5, 99], "zzz": [1]}, "p")
    text = " ".join(probs)
    assert "not in --docs" in text and "outside" in text and "after whitespace" in text
    assert validate(docs, {"a": [4, 9]}) == []


def test_scorer_agrees_with_local_scorer(fx):
    """The proposal requires the official and local scorers to agree."""
    for split in ("dev", "shift"):
        docs, gold, _ = fx[split]
        for system in (A, B):
            pred = system.predict(docs)
            mine, hers = score(docs, gold, pred)["ALL"], local_eval.score(gold, pred)
            for k in ("tp", "fp", "fn"):
                assert mine[k] == hers[k], (split, system.name, k)
            assert candidate_recall(docs, gold) == local_eval.candidate_recall(docs, gold)
            assert punct_error_rate(docs, gold, pred)[0] == pytest.approx(
                local_eval.punct_candidate_error_rate(docs, gold, pred))


# ---------------------------------------------------------- error analysis --
def test_categories():
    t = "Prices rose in the U.S. Omar Smith left. Mr. Jones met him."
    assert categorize(t, t.index("U.S.") + 4, "FN") == "sentence-final-abbrev"
    assert categorize(t, t.index("Mr.") + 3, "FP") == "abbreviation"
    assert categorize(t, t.index("Prices") + 3, "FP") == "alignment"
    h = "Background\nIt rose."
    assert categorize(h, 10, "FN") == "unpunctuated"
    q = 'He said "Stop." She did.'
    assert categorize(q, q.index('."') + 2, "FN") == "quotation"
    n = "It cost $4. Fine."
    assert categorize(n, n.index("$4.") + 3, "FN") == "number"


def test_find_errors_counts_and_sample(fx):
    docs, gold, _ = fx["shift"]
    errs = list(find_errors(docs, gold, A.predict(docs), "A"))
    s = score(docs, gold, A.predict(docs))["ALL"]
    assert sum(e.kind == "FP" for e in errs) == s["fp"]
    assert sum(e.kind == "FN" for e in errs) == s["fn"]
    table = count_table(errs)
    assert sum(c["total"] for c in table.values()) == len(errs)
    assert len(sample(errs, 10)) == 10 and sample(errs, 10) == sample(errs, 10)


# ---------------------------------------------------------- command line ----
def run(*args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, check=True,
                          capture_output=True, text=True).stdout


def test_cli_end_to_end(fx, tmp_path):
    docs, gold, path = fx["dev"]
    pa, pb = str(tmp_path / "a.json"), str(tmp_path / "b.json")
    run("sentsplit.baselines", "--system", "A", "--docs", path + "/docs", "--out", pa)
    run("sentsplit.baselines", "--system", "B", "--docs", path + "/docs", "--out", pb)
    out = run("sentsplit.scorer", "--docs", path + "/docs", "--gold", path + "/gold.json",
              "--pred", "A=" + pa, "B=" + pb, "--json", str(tmp_path / "r.json"))
    assert "Boundary P/R/F1" in out and "WARNING" not in out
    res = json.load(open(tmp_path / "r.json"))
    assert res["systems"]["B"]["boundary"]["ALL"]["f1"] > res["systems"]["A"]["boundary"]["ALL"]["f1"]
    tsv = tmp_path / "e.tsv"
    run("sentsplit.error_analysis", "--docs", path + "/docs", "--gold", path + "/gold.json",
        "--pred", "A=" + pa, "--out", str(tsv), "--sample", "7")
    assert len(tsv.read_text(encoding="utf-8").strip().splitlines()) == 8
