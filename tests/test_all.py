import json, os, subprocess, sys
import pytest

HERE = os.path.dirname(__file__)
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tools"))

from sentsplit.candidates import final_offset, generate_candidates
from sentsplit.evaluate import candidate_recall, prf, score
from sentsplit.external import (CommandSplitter, PunktSplitter, align_sentences)
from sentsplit.classifier import SentenceSplitter
from sentsplit.features import extract
from sentsplit.io import read_docs, read_offsets, write_docs, write_offsets
from sentsplit.stats import LabeledStats, UnsupervisedStats
import make_fixtures


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    out = str(tmp_path_factory.mktemp("fx"))
    make_fixtures.make_split(os.path.join(out, "train"), 150, "news", 1)
    make_fixtures.make_split(os.path.join(out, "test"), 40, "news", 3)
    make_fixtures.make_split(os.path.join(out, "shift"), 40, "shift", 4)
    ld = lambda n: (read_docs(f"{out}/{n}/docs"), read_offsets(f"{out}/{n}/gold.json"))
    return ld("train"), ld("test"), ld("shift")


# ---------- scorer: hand-calculated example --------------------------------
def test_score_hand_example():
    gold = {"a": [5, 10, 15]}
    pred = {"a": [5, 12]}           # TP=1 FP=1 FN=2
    s = score(gold, pred)
    assert (s["tp"], s["fp"], s["fn"]) == (1, 1, 2)
    assert s["precision"] == 0.5 and abs(s["recall"] - 1 / 3) < 1e-9
    assert abs(s["f1"] - 0.4) < 1e-9
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


# ---------- candidates ------------------------------------------------------
def test_candidates_basic():
    t = 'He left. "Stop!" she said (twice). Done'
    offs = [c.offset for c in generate_candidates(t)]
    assert t[:offs[0]].endswith("left.")
    assert any(t[:o].endswith('"Stop!"') for o in offs)
    assert any(t[:o].endswith("(twice).") for o in offs)
    assert final_offset(t) == len(t) and len(t) not in offs   # final is not a candidate


def test_candidates_newlines_and_paragraphs():
    t = "Heading\nBody text here.\n\nNext para"
    c = {x.offset: x.kind for x in generate_candidates(t)}
    assert c[len("Heading")] == "newline"
    assert c[len("Heading\nBody text here.")] == "punct"   # punct wins over para
    t2 = "Title\n\nBody."
    assert generate_candidates(t2)[0].kind == "para"


def test_no_candidate_inside_decimal_or_abbrev_without_space():
    t = "It cost 3.5 million. The U.S.A. grew."
    texts = [t[:c.offset] for c in generate_candidates(t)]
    assert not any(x.endswith("3.") for x in texts)
    assert any(x.endswith("million.") for x in texts)


def test_candidate_recall_missed_boundary():
    t = "One.Two. Three."          # gold boundary after "One." has no whitespace -> missed
    gold = {"d": [4, 8, 15]}
    assert candidate_recall({"d": t}, gold) == 0.5


def test_crlf_offsets(tmp_path):
    t = "A b.\r\nC d.\r\n"
    write_docs(str(tmp_path), {"x": t})
    assert read_docs(str(tmp_path))["x"] == t        # \r\n preserved


# ---------- features / stats ------------------------------------------------
def test_features_distinguish_abbrev_vs_boundary():
    t = "Mr. Smith left. He ran."
    cs = generate_candidates(t)
    f_abbr = extract(t, cs[0]); f_end = extract(t, cs[1])
    assert f_abbr["L=mr"] == 1.0 and f_end["L=left"] == 1.0
    assert f_abbr["L_builtin_abbr=1"] == 1.0 and "L_builtin_abbr=1" not in f_end


def test_leave_one_out_stats_removes_own_doc():
    total, doc = LabeledStats(), LabeledStats()
    for _ in range(3):
        total.add("inc", "the", False)
    doc.add("inc", "the", False)
    other_view = total.excluding(doc)
    assert other_view.abbrev("inc")[1] == 2 and total.abbrev("inc")[1] == 3


def test_ablation_groups_remove_features():
    t = "Mr. Smith left. He ran."
    c = generate_candidates(t)[0]
    full = extract(t, c, LabeledStats())
    no_shape = extract(t, c, LabeledStats(), groups=("abbrev", "starter", "layout"))
    assert any(k.startswith("L_shape") for k in full)
    assert not any(k.startswith(("L_shape", "R_cap")) for k in no_shape)


# ---------- classifier end to end ------------------------------------------
def test_train_predict_in_domain(fx):
    (trd, trg), (ted, teg), _ = fx
    m = SentenceSplitter().fit(trd, trg)
    pred = m.predict(ted)
    s = score(teg, pred)
    assert s["f1"] > 0.97, s
    # every doc must contain the final boundary
    assert all(pred[d][-1] == final_offset(ted[d]) for d in ted)


def test_save_load_same_predictions(fx, tmp_path):
    (trd, trg), (ted, _), _ = fx
    m = SentenceSplitter().fit(trd, trg)
    m.save(str(tmp_path / "m.joblib"))
    m2 = SentenceSplitter.load(str(tmp_path / "m.joblib"))
    assert m.predict(ted) == m2.predict(ted)


def test_swap_in_domain_stats_changes_scores_not_weights(fx):
    (trd, trg), _, (shd, shg) = fx
    m = SentenceSplitter().fit(trd, trg)
    w_before = m.clf.coef_.copy()
    p1 = m.predict(shd)
    m.set_stats(UnsupervisedStats(list(shd.values())))      # unlabeled target text only
    p2 = m.predict(shd)
    assert (m.clf.coef_ == w_before).all()
    assert p1 != p2                                         # statistics actually matter


def test_threshold_tuning_returns_value_in_grid(fx):
    (trd, trg), (ted, teg), _ = fx
    m = SentenceSplitter().fit(trd, trg)
    th = m.tune_threshold(ted, teg)
    assert 0.1 <= th <= 0.9


def test_works_on_empty_and_boundaryless_docs(fx):
    (trd, trg), _, _ = fx
    m = SentenceSplitter().fit(trd, trg)
    assert m.split("") == [] and m.split("   \n") == []
    assert m.split("just words") == [len("just words")]


# ---------- external wrappers ----------------------------------------------
def test_align_sentences_whitespace_insensitive():
    block = "One  two.   Three four."
    assert align_sentences(block, ["One two.", "Three four."]) == [9, len(block)]


def test_command_wrapper_roundtrip(fx):
    _, (ted, teg), _ = fx
    tool = CommandSplitter([sys.executable, os.path.join(HERE, "stub_splitter.py")])
    pred = tool.predict(dict(list(ted.items())[:10]))
    gold = {d: teg[d] for d in pred}
    s = score(gold, pred)
    assert tool.n_misaligned == 0
    assert s["recall"] > 0.7 and all(p[-1] == final_offset(ted[d]) for d, p in pred.items())


def test_quote_normalisation_preserves_offsets():
    t = "“No,” he said. Then he left."
    tool = CommandSplitter([sys.executable, os.path.join(HERE, "stub_splitter.py")],
                           normalize_quotes=True)
    assert tool.split(t) == [t.index("said.") + 5, len(t)]


def test_paragraph_split_shifts_offsets():
    t = "Title one\n\nFirst. Second.\n\nLast."
    tool = CommandSplitter([sys.executable, os.path.join(HERE, "stub_splitter.py")],
                           paragraph_split=True)
    ends = tool.split(t)
    assert ends == [len("Title one"), t.index("First.") + 6, t.index("Second.") + 7, len(t)]


def test_failing_command_raises():
    with pytest.raises(RuntimeError):
        CommandSplitter([sys.executable, "-c", "import sys; sys.exit(3)"]).split("Hello. World.")


def test_punkt_trained_on_text_runs(fx):
    pytest.importorskip("nltk")
    (trd, _), (ted, teg), _ = fx
    tool = PunktSplitter.trained_on(list(trd.values()))
    doc = next(iter(ted))
    pred = tool.split(ted[doc])
    assert pred[-1] == final_offset(ted[doc]) and tool.n_misaligned == 0


def test_cli_end_to_end(fx, tmp_path):
    (trd, trg), (ted, teg), _ = fx
    write_docs(str(tmp_path / "tr"), trd); write_offsets(str(tmp_path / "trg.json"), trg)
    write_docs(str(tmp_path / "te"), ted); write_offsets(str(tmp_path / "teg.json"), teg)
    run = lambda *a: subprocess.run([sys.executable, "-m", "sentsplit", *a], cwd=ROOT,
                                    capture_output=True, text=True, check=True).stdout
    run("train", "--train-docs", str(tmp_path / "tr"), "--train-gold", str(tmp_path / "trg.json"),
        "--model", str(tmp_path / "m.joblib"))
    run("predict", "--model", str(tmp_path / "m.joblib"), "--docs", str(tmp_path / "te"),
        "--out", str(tmp_path / "p.json"))
    out = run("eval", "--docs", str(tmp_path / "te"), "--gold", str(tmp_path / "teg.json"),
              "--pred", str(tmp_path / "p.json"))
    assert "F1=" in out
