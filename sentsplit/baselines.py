"""Baseline sentence splitters (Systems A and B in the proposal).

Both follow the team interface used by ``SentenceSplitter``:
``predict(docs: {doc_id: text}) -> {doc_id: [sentence-end offsets]}``, with
offsets in the convention of ``sentsplit/io.py`` (exclusive end of the last
non-whitespace character; the document-final end is always included).

System A, ``PunctBaseline``
    Splits after every run of ". ? !" (plus any closing quotes/brackets)
    that is followed by whitespace.  This is the "always pick the most
    frequent class" baseline: most such marks do end sentences.

System B, ``RuleSplitter``
    System A plus hand-written rules:
      * no split after titles (Mr., Dr., Prof., ...) or single-letter initials;
      * after other known abbreviations (Inc., U.S., e.g., ...) split only if
        the next word is a common sentence starter or a paragraph follows;
      * no split when the next word starts with a lowercase letter or digit
        (covers "approx. 5", "e.g. by", '"Wow!" he said');
      * ellipses split only before an uppercase word;
      * forced boundaries at paragraph breaks (blank lines) and after
        heading-like lines that have no terminal punctuation.
    Decimals ("4.5") and abbreviations without a following space ("U.S.-based")
    never become candidates in the first place (see candidates.py).

Command line:
    python -m sentsplit.baselines --system A --docs DOCS --out pred.json
    python -m sentsplit.baselines --system B --docs DOCS --out pred.json
"""
import argparse
import re
from typing import Dict, List

from .candidates import CLOSERS, Candidate, final_offset, generate_candidates
from .features import chunk_before, chunks_after, word_key
from .io import read_docs, write_offsets

# Abbreviations that are (almost) never sentence-final: a name follows them.
TITLES = {
    "mr", "mrs", "ms", "messrs", "dr", "prof", "rev", "hon", "fr", "st",
    "gen", "sen", "rep", "gov", "pres", "col", "lt", "maj", "sgt", "capt",
    "cmdr", "adm", "supt", "insp",
}

# Abbreviations that can end a sentence ("... based in the U.S. The firm ...").
ABBREVIATIONS = {
    # companies / names
    "inc", "corp", "co", "ltd", "llc", "plc", "bros", "jr", "sr", "esq",
    # places
    "u.s", "u.k", "u.n", "e.u", "d.c", "n.y", "l.a", "calif", "mass", "ariz",
    "conn", "fla", "ill", "mich", "minn", "penn", "tenn", "tex", "va", "wash",
    "wis", "ave", "blvd", "rd", "mt", "ft",
    # months / days
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec", "mon", "tue", "tues", "wed", "thu", "thur", "thurs", "fri",
    "sat", "sun",
    # general / academic
    "etc", "vs", "v", "e.g", "i.e", "cf", "al", "approx", "ca", "dept",
    "univ", "assn", "est", "fig", "figs", "eq", "eqs", "vol", "vols", "ch",
    "sec", "p", "pp", "ed", "eds", "no", "nos", "a.m", "p.m", "ph.d", "m.d",
    "b.a", "m.a", "b.s", "m.s",
    # legal
    "id", "ibid", "supp", "cir", "ct", "app", "stat", "art", "para",
}

# Words that frequently start a sentence after a sentence-final abbreviation.
SENTENCE_STARTERS = {
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "he",
    "she", "they", "we", "i", "you", "his", "her", "their", "our", "there",
    "but", "and", "or", "so", "yet", "however", "meanwhile", "also", "in",
    "on", "at", "for", "as", "if", "when", "while", "after", "before",
    "since", "although", "though", "still", "then", "now", "today",
    "yesterday", "some", "many", "most", "other", "others", "all", "both",
    "each", "no", "not", "one", "two", "what", "who", "how", "why", "where",
    "mr", "mrs", "ms", "dr", "analysts", "shares", "prices", "sales",
}

_INITIALS_RE = re.compile(r"^(?:[a-z]\.)+[a-z]$")   # u.s, e.g, ph.d
_OPENERS = "\"'“‘«([{"
_HEADING_MAX_WORDS = 12


def is_title(key: str) -> bool:
    return key in TITLES


def is_abbreviation(key: str) -> bool:
    """True for listed abbreviations, dotted forms (u.s) and single letters."""
    return (key in ABBREVIATIONS or key in TITLES or bool(_INITIALS_RE.match(key))
            or (len(key) == 1 and key.isalpha()))


def _next_word(text: str, offset: int):
    """(whitespace after the candidate, next chunk, next chunk without openers)."""
    ws, (nxt, _) = chunks_after(text, offset, 2)
    return ws, nxt, nxt.lstrip(_OPENERS)


class PunctBaseline:
    """System A: split after every . ? ! cluster followed by whitespace."""
    name = "A-punct"

    def split_offsets(self, text: str) -> List[int]:
        end = final_offset(text)
        if end == 0:
            return []
        offs = [c.offset for c in generate_candidates(text) if c.kind == "punct"]
        return offs + [end]

    def predict(self, docs: Dict[str, str]) -> Dict[str, List[int]]:
        return {doc_id: self.split_offsets(text) for doc_id, text in docs.items()}


class RuleSplitter(PunctBaseline):
    """System B: System A plus abbreviation, initial, quote and layout rules."""
    name = "B-rules"

    def __init__(self, extra_abbreviations=(), extra_titles=()):
        self.abbreviations = ABBREVIATIONS | {a.lower().rstrip(".") for a in extra_abbreviations}
        self.titles = TITLES | {t.lower().rstrip(".") for t in extra_titles}

    # ---- punctuation candidates -------------------------------------------
    def _punct_is_boundary(self, text: str, c: Candidate) -> bool:
        ws, nxt, bare = _next_word(text, c.offset)
        if ws.count("\n") >= 2:
            return True                                    # paragraph break follows
        if not bare:
            return True                                    # only closers / end follow
        first = bare[0]
        if first.islower() or first.isdigit():
            return False                                   # "approx. 5", '"Wow!" he said'
        marks = text[c.start:c.offset].rstrip(CLOSERS)
        if "?" in marks or "!" in marks:
            return True
        if marks.endswith("..") or "…" in marks:
            return first.isupper()                         # ellipsis
        key = word_key(chunk_before(text, c.offset))
        if key in self.titles:
            return False                                   # "Mr. Smith"
        if len(key) == 1 and key.isalpha():
            return False                                   # initials: "J. Smith"
        if key in self.abbreviations or _INITIALS_RE.match(key):
            # possible sentence-final abbreviation ("the U.S. The firm ...")
            nk = word_key(bare)
            return nk in SENTENCE_STARTERS or nk in self.titles or first in "\"“'‘"
        return True

    # ---- line-break candidates --------------------------------------------
    @staticmethod
    def _is_heading_line(text: str, c: Candidate) -> bool:
        line_start = text.rfind("\n", 0, c.offset) + 1
        line = text[line_start:c.offset].strip()
        if not line or len(line.split()) > _HEADING_MAX_WORDS:
            return False
        if not (line[0].isupper() or line[0].isdigit()):
            return False
        if line[-1] in ",;:-–—":
            return False
        # the next line must look like a new sentence, not a wrapped continuation
        _, _, nxt = _next_word(text, c.offset)
        if not nxt or not (nxt[0].isupper() or nxt[0].isdigit()):
            return False
        before = text[:line_start]
        prev = before.rstrip()
        # a heading starts the document, follows a blank line, or follows a
        # line that already ended a sentence; a hard-wrapped line does not.
        return (not prev or before.endswith(("\n\n", "\n\r\n"))
                or prev[-1] in ".?!…:" + CLOSERS)

    def split_offsets(self, text: str) -> List[int]:
        end = final_offset(text)
        if end == 0:
            return []
        offs = []
        for c in generate_candidates(text):
            if c.kind == "punct":
                keep = self._punct_is_boundary(text, c)
            elif c.kind == "para":
                keep = True
            else:  # newline
                keep = self._is_heading_line(text, c)
            if keep:
                offs.append(c.offset)
        return offs + [end]


SYSTEMS = {"A": PunctBaseline, "B": RuleSplitter}


def main(argv=None):
    p = argparse.ArgumentParser(prog="python -m sentsplit.baselines",
                                description="Run baseline System A or B.")
    p.add_argument("--system", required=True, choices=sorted(SYSTEMS))
    p.add_argument("--docs", required=True, help="directory of .txt files or .jsonl")
    p.add_argument("--out", required=True, help="output offsets JSON")
    a = p.parse_args(argv)
    pred = SYSTEMS[a.system]().predict(read_docs(a.docs))
    write_offsets(a.out, pred)
    print("wrote %s (%d docs, %d boundaries)" % (a.out, len(pred), sum(map(len, pred.values()))))


if __name__ == "__main__":
    main()
