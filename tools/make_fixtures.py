"""Generate synthetic fixtures with KNOWN gold boundaries.

    python tools/make_fixtures.py fixtures/

Creates fixtures/{train,dev,test,shift}/docs/*.txt and gold.json.
'train/dev/test' = news-like style; 'shift' = different style (headings with no
punctuation, other abbreviations, curly quotes) to mimic a cross-domain test.
Gold is built by construction (no aligner needed) using the offset convention
in sentsplit/io.py.  Contains the hard cases: sentence-final "U.S.", "Inc.",
initials, decimals, quotes, headings.
"""
import json
import os
import random
import sys

FIRST = ["John", "Mary", "Alice", "Robert", "Linda", "Omar", "Priya", "Chen"]
LAST = ["Smith", "Jones", "Patel", "Garcia", "Miller", "Nguyen", "Brown", "Cohen"]
CO = ["Acme", "Globex", "Initech", "Hooli", "Vandelay", "Umbrella"]
NOUN = ["profit", "revenue", "output", "demand", "price", "sales"]
VERB = ["rose", "fell", "jumped", "slipped", "climbed"]
MONTH = ["January", "March", "June", "September", "November"]
PLACE = ["the U.S.", "the U.K.", "Washington, D.C.", "Texas", "Japan"]


def _end(s):
    return s if s.endswith(".") else s + "."


def news_sentence(r):
    n, l, c = r.choice(FIRST), r.choice(LAST), r.choice(CO)
    t = r.randrange(11)
    if t == 0:
        return "%s %s said %s %s %s %d.%d percent in %s." % (n, l, "the", r.choice(NOUN), r.choice(VERB), r.randrange(1, 20), r.randrange(10), r.choice(MONTH))
    if t == 1:
        return "Mr. %s met Dr. %s at %s Inc. on Tuesday." % (l, r.choice(LAST), c)
    if t == 2:
        return _end("The firm is based in %s" % r.choice(PLACE[:3]))          # sentence-final abbreviation
    if t == 3:
        return "%s. %s. %s bought the unit for $%d.%d million." % (n[0], r.choice(FIRST)[0], l, r.randrange(1, 90), r.randrange(10))
    if t == 4:
        return '"We expect growth," said %s %s.' % (n, l)
    if t == 5:
        return "Shares of %s Corp. fell %d.%d%% to $%d.%d." % (c, r.randrange(1, 9), r.randrange(10), r.randrange(10, 99), r.randrange(10, 99))
    if t == 6:
        return "Will %s %s resign?" % (n, l)
    if t == 7:
        return '%s %s said, "The deal is done."' % (n, l)
    if t == 8:
        return "%s operates in %s and employs %d people in the %s." % (c, r.choice(PLACE[:3]), r.randrange(100, 9000), "U.S.")
    if t == 9:
        return "Analysts at %s were surprised!" % c
    return "The %s %s %s in %s." % (c, r.choice(NOUN), r.choice(VERB), r.choice(MONTH))


SHIFT_HEAD = ["Introduction", "Background", "Terms of Service", "Results and Discussion"]
SHIFT_ABBR = ["Prof.", "approx.", "e.g.", "Fig.", "vs."]


def shift_sentence(r):
    n, l = r.choice(FIRST), r.choice(LAST)
    t = r.randrange(7)
    if t == 0:
        return "Prof. %s argued that results vary (e.g. by region)." % l
    if t == 1:
        return "The sample was approx. %d km from the coast." % r.randrange(2, 90)
    if t == 2:
        return "See Fig. %d for details." % r.randrange(1, 9)
    if t == 3:
        return "“I do not agree,” wrote %s %s." % (n, l)
    if t == 4:
        return _end("Prices are higher in %s" % r.choice(PLACE[:3]))
    if t == 5:
        return "Is that right? Maybe not."  # two sentences handled below
    return "%s %s said it was fine." % (n, l)


def build_doc(r, style):
    parts = []        # list of (text, is_sentence_end)
    text = ""
    gold = []

    def add(s, end=True, sep=" "):
        nonlocal text
        if text and not text.endswith(("\n", " ")):
            text += sep
        text += s
        if end:
            gold.append(len(text))

    for _ in range(r.randrange(2, 5)):  # paragraphs
        if style == "shift" and r.random() < 0.7:
            add(r.choice(SHIFT_HEAD), end=True, sep="")      # heading: boundary at newline
            text += "\n"
        for _ in range(r.randrange(2, 6)):
            if style == "news":
                add(news_sentence(r))
            else:
                s = shift_sentence(r)
                if s == "Is that right? Maybe not.":
                    add("Is that right?")
                    add("Maybe not.")
                else:
                    add(s)
        text += "\n\n"
    return text.rstrip() + "\n", gold


def make_split(path, n, style, seed):
    r = random.Random(seed)
    os.makedirs(os.path.join(path, "docs"), exist_ok=True)
    gold_all = {}
    for i in range(n):
        text, gold = build_doc(r, style)
        # gold final offset must equal len(text.rstrip())
        assert gold[-1] == len(text.rstrip()), (gold[-1], len(text.rstrip()))
        doc_id = "%s_%04d" % (style, i)
        with open(os.path.join(path, "docs", doc_id + ".txt"), "w", encoding="utf-8", newline="") as fh:
            fh.write(text)
        gold_all[doc_id] = gold
    with open(os.path.join(path, "gold.json"), "w") as fh:
        json.dump(gold_all, fh)


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "fixtures"
    make_split(os.path.join(out, "train"), 300, "news", 1)
    make_split(os.path.join(out, "dev"), 60, "news", 2)
    make_split(os.path.join(out, "test"), 60, "news", 3)
    make_split(os.path.join(out, "shift"), 60, "shift", 4)
    print("fixtures written to", out)
