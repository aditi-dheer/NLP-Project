"""Feature extraction for one boundary candidate (Reynar & Ratnaparkhi style,
plus Punkt-style abbreviation / starter scores).

Feature groups (for the dev-set ablations in the proposal):
    core    : always on (token identity, punctuation, numbers, neighbours)
    shape   : word shape, capitalisation, initials, internal periods
    abbrev  : abbreviation scores (labeled or domain stats) + small built-in list
    starter : sentence-starter scores of the next word
    layout  : newlines, line length, indentation, candidate kind
"""
import re
from typing import Dict, Iterable, Optional

from .candidates import CLOSERS, Candidate
from .stats import WordStats

ALL_GROUPS = ("shape", "abbrev", "starter", "layout")

_OPENERS = "\"'“‘«([{"
_TRAIL_RE = re.compile(r"[.?!…" + re.escape(CLOSERS) + r"]+$")
_LEAD_RE = re.compile("^[" + re.escape(_OPENERS) + "]+")
_COMMON_ABBR = {
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "vs", "etc", "inc",
    "corp", "co", "ltd", "no", "gen", "sen", "rep", "gov", "col", "lt",
    "sgt", "capt", "jan", "feb", "mar", "apr", "aug", "sept", "oct", "nov",
    "dec", "e.g", "i.e", "u.s", "u.k", "fig", "approx", "dept",
}


def word_key(chunk: str) -> str:
    """lower-cased word with leading openers / trailing punctuation removed."""
    return _TRAIL_RE.sub("", _LEAD_RE.sub("", chunk)).lower()


def shape(chunk: str, maxlen: int = 8) -> str:
    out = []
    for ch in chunk:
        c = "X" if ch.isupper() else "x" if ch.islower() else "d" if ch.isdigit() else ch
        if not out or out[-1] != c:
            out.append(c)
    return "".join(out)[:maxlen]


def chunk_before(text: str, off: int) -> str:
    s = off
    while s > 0 and not text[s - 1].isspace():
        s -= 1
    return text[s:off]


def chunk_before_prev(text: str, off: int) -> str:
    s = off
    while s > 0 and not text[s - 1].isspace():
        s -= 1
    while s > 0 and text[s - 1].isspace():
        s -= 1
    return chunk_before(text, s) if s > 0 else ""


def chunks_after(text: str, off: int, n: int = 2):
    """(whitespace_after, [next n whitespace-delimited chunks])"""
    m = re.compile(r"\s*").match(text, off)
    ws = m.group()
    pos = m.end()
    chunks = []
    for _ in range(n):
        m2 = re.compile(r"\S+").match(text, pos)
        if not m2:
            chunks.append("")
            break
        chunks.append(m2.group())
        pos = m2.end()
        pos = re.compile(r"\s*").match(text, pos).end()
    while len(chunks) < n:
        chunks.append("")
    return ws, chunks


def _bucket(p: float, n: int) -> str:
    return "unk" if n < 2 else str(min(9, int(p * 10)))


def abbrev_key(left_chunk: str) -> str:
    return word_key(left_chunk)


def extract(text: str, cand: Candidate, stats: Optional[WordStats] = None,
            groups: Iterable[str] = ALL_GROUPS) -> Dict[str, float]:
    groups = set(groups)
    f: Dict[str, float] = {"bias": 1.0}
    off = cand.offset
    L = chunk_before(text, off)
    L2 = chunk_before_prev(text, off)
    ws, (R, R2) = chunks_after(text, off, 2)
    lk, l2k, rk, r2k = word_key(L), word_key(L2), word_key(R), word_key(R2)
    punct = L[len(L) - (off - cand.start):] if cand.kind in ("punct", "colon") else ""
    term = re.sub("[" + re.escape(CLOSERS) + "]", "", punct)
    closers = punct[len(term):] if term else ""

    # ---- core -----------------------------------------------------
    f["kind_punct=%s" % ("none" if cand.kind in ("newline", "para") else term[-1:])] = 1.0
    f["term_len=%d" % min(len(term), 3)] = 1.0
    f["L=" + lk] = 1.0
    f["R=" + rk] = 1.0
    f["L2=" + l2k] = 1.0
    f["R2=" + r2k] = 1.0
    f["L|R=%s|%s" % (lk, rk)] = 1.0
    f["L_len=%d" % min(len(lk), 8)] = 1.0
    f["closers=" + closers] = 1.0
    f["R_open=" + ("".join(_LEAD_RE.findall(R)) or "none")] = 1.0
    f["L_num=%d" % int(bool(re.fullmatch(r"[\d.,$%\-]+", lk)) and any(c.isdigit() for c in lk))] = 1.0
    f["L_has_digit=%d" % int(any(c.isdigit() for c in lk))] = 1.0
    f["R_has_digit=%d" % int(any(c.isdigit() for c in rk))] = 1.0
    f["R_empty=%d" % int(not R)] = 1.0

    # ---- shape ----------------------------------------------------
    if "shape" in groups:
        f["L_shape=" + shape(L)] = 1.0
        f["R_shape=" + shape(R)] = 1.0
        f["L_shape|R_shape=%s|%s" % (shape(L, 5), shape(R, 5))] = 1.0
        core_R = _LEAD_RE.sub("", R)
        r_cap = int(core_R[:1].isupper())
        r_low = int(core_R[:1].islower())
        f["R_cap=%d" % r_cap] = 1.0
        f["R_lower=%d" % r_low] = 1.0
        f["L_cap=%d" % int(_LEAD_RE.sub("", L)[:1].isupper())] = 1.0
        f["L_allcaps=%d" % int(lk.upper() == lk and any(c.isalpha() for c in lk))] = 1.0
        initial = int(bool(re.fullmatch(r"[A-Za-z]", lk)))
        internal = int("." in lk)
        f["L_initial=%d" % initial] = 1.0
        f["L_internal_period=%d" % internal] = 1.0
        f["L_internal_period|R_cap=%d|%d" % (internal, r_cap)] = 1.0
        f["L_initial|R_cap=%d|%d" % (initial, r_cap)] = 1.0
        f["R_cap|term=%d|%s" % (r_cap, term[-1:])] = 1.0

    # ---- abbreviation --------------------------------------------
    if "abbrev" in groups and term == ".":
        f["L_builtin_abbr=%d" % int(lk in _COMMON_ABBR)] = 1.0
        if stats is not None:
            p, n = stats.abbrev(lk)
            f["L_abbr_score=" + _bucket(p, n)] = 1.0
            f["L_abbr_score|R_cap=%s|%d" % (_bucket(p, n), int(_LEAD_RE.sub("", R)[:1].isupper()))] = 1.0
            f["L_abbr_seen=%d" % int(n >= 2)] = 1.0

    # ---- sentence starter ----------------------------------------
    if "starter" in groups and stats is not None and R:
        p, n = stats.starter(rk)
        f["R_starter_score=" + _bucket(p, n)] = 1.0
        if term == ".":
            pa, na = stats.abbrev(lk)
            f["R_starter|L_abbr=%s|%s" % (_bucket(p, n), _bucket(pa, na))] = 1.0

    # ---- layout ---------------------------------------------------
    if "layout" in groups:
        nl = ws.count("\n")
        f["kind=" + cand.kind] = 1.0
        f["nl_after=%d" % min(nl, 2)] = 1.0
        ls = text.rfind("\n", 0, cand.start) + 1
        line_len = off - ls
        f["line_len=%d" % min(line_len // 20, 6)] = 1.0
        indent = len(ws) - len(ws.lstrip(" \t")) if nl == 0 else len(ws.split("\n")[-1])
        f["indent_after=%d" % min(indent, 4)] = 1.0
        line_text = text[ls:off]
        f["line_ends_term=%d" % int(bool(term))] = 1.0
        f["line_short_noterm=%d" % int(line_len < 60 and not term)] = 1.0
        f["line_title_case=%d" % int(line_text[:1].isupper() and not term and nl >= 1)] = 1.0
        f["nl_after|term=%d|%d" % (min(nl, 2), int(bool(term)))] = 1.0
        f["nl_after|R_cap=%d|%d" % (min(nl, 2), int(_LEAD_RE.sub("", R)[:1].isupper()))] = 1.0
    return f
