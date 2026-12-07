"""Command line:  python -m sentsplit <command> ...

  train    --train-docs D --train-gold G --dev-docs D --dev-gold G --model out.joblib
  predict  --model M --docs D --out pred.json
  hybrid   --model M --domain-docs D --docs D --out pred.json   (System D)
  external --tool punkt|punkt-trained|opennlp|ersatz|splitta --docs D --out pred.json [...]
  eval     --docs D --gold G --pred P [--errors N]
  ablate   --train-docs ... --dev-docs ...      (dev-only feature ablations)
"""
import argparse
import shlex
import json
import sys

from .classifier import SentenceSplitter
from .evaluate import candidate_recall, errors, punct_candidate_error_rate, score
from .features import ALL_GROUPS
from .io import read_docs, read_offsets, write_offsets
from .stats import UnsupervisedStats


def _fmt(name, s, cr=None):
    extra = "  cand_recall=%.4f" % cr if cr is not None else ""
    return "%-14s P=%.4f R=%.4f F1=%.4f  (tp=%d fp=%d fn=%d)%s" % (
        name, s["precision"], s["recall"], s["f1"], s["tp"], s["fp"], s["fn"], extra)


def cmd_train(a):
    tr, tg = read_docs(a.train_docs), read_offsets(a.train_gold)
    m = SentenceSplitter(groups=[g for g in ALL_GROUPS if g not in a.drop],
                         include_colon=a.colon, C=a.C)
    m.fit(tr, tg)
    if a.dev_docs:
        dd, dg = read_docs(a.dev_docs), read_offsets(a.dev_gold)
        if a.tune_threshold:
            print("tuned threshold on dev: %.2f" % m.tune_threshold(dd, dg))
        pred = m.predict(dd)
        print(_fmt("dev", score(dg, pred), candidate_recall(dd, dg, a.colon)))
        print("dev punct-candidate error rate: %.4f" % punct_candidate_error_rate(dd, dg, pred, a.colon))
    m.save(a.model)
    print("saved", a.model)


def cmd_predict(a):
    m = SentenceSplitter.load(a.model)
    write_offsets(a.out, m.predict(read_docs(a.docs)))
    print("wrote", a.out)


def cmd_hybrid(a):
    """System D: WSJ-trained classifier weights, unchanged; abbreviation and
    sentence-starter statistics replaced with Punkt-style counts estimated
    from unlabeled target-domain text (no target labels used)."""
    m = SentenceSplitter.load(a.model)
    domain_texts = list(read_docs(a.domain_docs).values())
    m.set_stats(UnsupervisedStats(domain_texts))
    write_offsets(a.out, m.predict(read_docs(a.docs)))
    print("wrote %s (domain stats from %d unlabeled docs)" % (a.out, len(domain_texts)))


def cmd_external(a):
    from . import external as ex
    kw = dict(normalize_quotes=a.normalize_quotes, paragraph_split=a.paragraph_split)
    if a.tool == "punkt":
        tool = ex.PunktSplitter(**kw)
    elif a.tool == "punkt-trained":
        tool = ex.PunktSplitter.trained_on(list(read_docs(a.train_docs).values()), **kw)
    elif a.tool == "opennlp":
        tool = ex.OpenNLPSplitter(a.model_path, **kw)
    elif a.tool == "ersatz":
        tool = ex.ErsatzSplitter(shlex.split(a.extra_args), **kw)
    elif a.tool == "splitta":
        tool = ex.SplittaSplitter(a.splitta_dir, a.python_bin, **kw)
    else:
        sys.exit("unknown tool")
    write_offsets(a.out, tool.predict(read_docs(a.docs)))
    print("wrote %s (misaligned blocks: %d)" % (a.out, tool.n_misaligned))


def cmd_eval(a):
    docs, gold, pred = read_docs(a.docs), read_offsets(a.gold), read_offsets(a.pred)
    print(_fmt("eval", score(gold, pred), candidate_recall(docs, gold)))
    print("punct-candidate error rate: %.4f" % punct_candidate_error_rate(docs, gold, pred))
    for i, e in enumerate(errors(docs, gold, pred)):
        if i >= a.errors:
            break
        print("  %s %s @%d  %s" % e)


def cmd_ablate(a):
    tr, tg = read_docs(a.train_docs), read_offsets(a.train_gold)
    dd, dg = read_docs(a.dev_docs), read_offsets(a.dev_gold)
    configs = [("all", ())] + [("-" + g, (g,)) for g in ALL_GROUPS]
    configs.append(("core only", ALL_GROUPS))
    for name, drop in configs:
        m = SentenceSplitter(groups=[g for g in ALL_GROUPS if g not in drop], C=a.C).fit(tr, tg)
        print(_fmt(name, score(dg, m.predict(dd)), candidate_recall(dd, dg)))


def main(argv=None):
    p = argparse.ArgumentParser(prog="sentsplit")
    sp = p.add_subparsers(dest="cmd", required=True)

    t = sp.add_parser("train")
    t.add_argument("--train-docs", required=True); t.add_argument("--train-gold", required=True)
    t.add_argument("--dev-docs"); t.add_argument("--dev-gold")
    t.add_argument("--model", required=True)
    t.add_argument("--C", type=float, default=10.0)
    t.add_argument("--drop", nargs="*", default=[], choices=ALL_GROUPS)
    t.add_argument("--colon", action="store_true", help="also generate : ; candidates")
    t.add_argument("--tune-threshold", action="store_true")
    t.set_defaults(f=cmd_train)

    pr = sp.add_parser("predict")
    pr.add_argument("--model", required=True); pr.add_argument("--docs", required=True)
    pr.add_argument("--out", required=True)
    pr.set_defaults(f=cmd_predict)

    hy = sp.add_parser("hybrid")
    hy.add_argument("--model", required=True, help="WSJ-trained classifier (System C)")
    hy.add_argument("--domain-docs", required=True,
                    help="unlabeled target-domain docs for Punkt-style stats (no gold used)")
    hy.add_argument("--docs", required=True)
    hy.add_argument("--out", required=True)
    hy.set_defaults(f=cmd_hybrid)

    e = sp.add_parser("external")
    e.add_argument("--tool", required=True,
                   choices=["punkt", "punkt-trained", "opennlp", "ersatz", "splitta"])
    e.add_argument("--docs", required=True); e.add_argument("--out", required=True)
    e.add_argument("--train-docs", help="raw text to train punkt-trained on (unlabeled!)")
    e.add_argument("--model-path", help="opennlp en-sent.bin")
    e.add_argument("--splitta-dir"); e.add_argument("--python-bin", default="python2")
    e.add_argument("--extra-args", default="", help='quoted string, e.g. "--model_name default"')
    e.add_argument("--normalize-quotes", action="store_true")
    e.add_argument("--paragraph-split", action="store_true")
    e.set_defaults(f=cmd_external)

    ev = sp.add_parser("eval")
    ev.add_argument("--docs", required=True); ev.add_argument("--gold", required=True)
    ev.add_argument("--pred", required=True); ev.add_argument("--errors", type=int, default=0)
    ev.set_defaults(f=cmd_eval)

    ab = sp.add_parser("ablate")
    ab.add_argument("--train-docs", required=True); ab.add_argument("--train-gold", required=True)
    ab.add_argument("--dev-docs", required=True); ab.add_argument("--dev-gold", required=True)
    ab.add_argument("--C", type=float, default=10.0)
    ab.set_defaults(f=cmd_ablate)

    a = p.parse_args(argv)
    a.f(a)


if __name__ == "__main__":
    main()
