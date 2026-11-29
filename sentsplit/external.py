"""Wrappers for external sentence splitters (Punkt, OpenNLP, Splitta, ersatz).

All wrappers expose  .split(text) -> sorted list of sentence-end offsets
in the ORIGINAL text, so they can be scored exactly like our own systems.

Offset safety: every preprocessing step is length-preserving
  * quote normalisation  (curly -> ASCII, 1 char -> 1 char)
  * newline flattening   (\\n / \\r -> space, 1 char -> 1 char)
so tool output is aligned back by counting non-whitespace characters.
Options from the proposal's analysis: normalize_quotes, paragraph_split.
"""
import logging
import re
import subprocess
from typing import List, Sequence

log = logging.getLogger(__name__)

QUOTE_MAP = str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'",
                           "«": '"', "»": '"'})
_PARA_RE = re.compile(r"(?s)\S.*?(?=\n[ \t\r]*\n|\Z)")


def _compact(s: str) -> str:
    return re.sub(r"\s+", "", s)


def align_sentences(block: str, sents: Sequence[str]) -> List[int]:
    """Exclusive end offsets (within `block`) for tool output `sents`, found by
    consuming as many non-whitespace characters as each sentence contains."""
    ends, pos, n = [], 0, len(block)
    for s in sents:
        need = sum(1 for ch in s if not ch.isspace())
        if need == 0:
            continue
        got, last = 0, pos
        while pos < n and got < need:
            if not block[pos].isspace():
                got += 1
                last = pos + 1
            pos += 1
        ends.append(last)
    return ends


class ExternalSplitter:
    name = "external"

    def __init__(self, normalize_quotes: bool = False, paragraph_split: bool = False):
        self.normalize_quotes = normalize_quotes
        self.paragraph_split = paragraph_split
        self.n_misaligned = 0  # blocks where tool changed non-whitespace chars

    def sentences(self, block: str) -> List[str]:
        """Split ONE block (no newlines) into sentence strings."""
        raise NotImplementedError

    def split(self, text: str) -> List[int]:
        t = text.translate(QUOTE_MAP) if self.normalize_quotes else text
        if self.paragraph_split:
            spans = [(m.start(), m.group().rstrip()) for m in _PARA_RE.finditer(t)]
        else:
            body = t.rstrip()
            lead = len(body) - len(body.lstrip())
            spans = [(lead, body[lead:])] if body[lead:] else []
        out = []
        for start, block in spans:
            flat = block.replace("\n", " ").replace("\r", " ")
            sents = self.sentences(flat)
            if _compact("".join(sents)) != _compact(flat):
                self.n_misaligned += 1
                log.warning("%s changed non-whitespace characters; offsets may drift", self.name)
            ends = align_sentences(flat, sents)
            if not ends or ends[-1] != len(flat):
                ends = [e for e in ends if e < len(flat)] + [len(flat)]
            out.extend(start + e for e in ends)
        return sorted(set(out))

    def predict(self, docs):
        return {d: self.split(t) for d, t in docs.items()}


# ------------------------------------------------------------------ Punkt
class PunktSplitter(ExternalSplitter):
    """NLTK Punkt.  By default loads the pretrained English model
    (needs:  python -m nltk.downloader punkt_tab).  Use
    PunktSplitter.trained_on(texts) to train Punkt on raw domain text instead."""
    name = "punkt"

    def __init__(self, tokenizer=None, **kw):
        super().__init__(**kw)
        if tokenizer is None:
            try:
                from nltk.tokenize.punkt import PunktTokenizer
                tokenizer = PunktTokenizer("english")
            except Exception as e:  # LookupError if data not downloaded
                raise RuntimeError("Punkt English model missing. Run: "
                                   "python -m nltk.downloader punkt_tab") from e
        self.tok = tokenizer

    @classmethod
    def trained_on(cls, texts: Sequence[str], **kw):
        from nltk.tokenize.punkt import PunktSentenceTokenizer, PunktTrainer
        trainer = PunktTrainer()
        trainer.INCLUDE_ALL_COLLOCS = True
        trainer.train("\n\n".join(texts), finalize=True)
        return cls(tokenizer=PunktSentenceTokenizer(trainer.get_params()), **kw)

    def sentences(self, block):
        return self.tok.tokenize(block)


# ------------------------------------------- generic one-sentence-per-line CLI
class CommandSplitter(ExternalSplitter):
    """Run any command that reads text on stdin and writes one sentence per
    line on stdout.  `cmd` is an argv list."""
    name = "command"

    def __init__(self, cmd: Sequence[str], timeout: int = 600, **kw):
        super().__init__(**kw)
        self.cmd, self.timeout = list(cmd), timeout

    def sentences(self, block):
        r = subprocess.run(self.cmd, input=block + "\n", capture_output=True, text=True,
                           encoding="utf-8", timeout=self.timeout)
        if r.returncode != 0:
            raise RuntimeError("%s failed (%d): %s" % (self.cmd[0], r.returncode, r.stderr[:500]))
        return [ln for ln in r.stdout.splitlines() if ln.strip()]


class OpenNLPSplitter(CommandSplitter):
    """Apache OpenNLP:  opennlp SentenceDetector en-sent.bin  < text > sentences
    Needs Java + OpenNLP + the en-sent.bin model."""
    name = "opennlp"

    def __init__(self, model_path: str, opennlp_bin: str = "opennlp", **kw):
        super().__init__([opennlp_bin, "SentenceDetector", model_path], **kw)


class ErsatzSplitter(CommandSplitter):
    """ersatz (Wicks & Post 2021):  pip install ersatz.
    Reads stdin / writes stdout by default.  CHECK `ersatz --help` for your
    installed version and pass extra_args (e.g. ['--model_name', 'default-multilingual'])."""
    name = "ersatz"

    def __init__(self, extra_args: Sequence[str] = (), ersatz_bin: str = "ersatz", **kw):
        super().__init__([ersatz_bin, *extra_args], **kw)


class SplittaSplitter(CommandSplitter):
    """Splitta (Gillick 2009).  Splitta is old Python-2 code; point `python_bin`
    at an interpreter that can run it.  The command below is the documented
    stdin form -- VERIFY against the README of the copy you cloned and adjust
    `cmd` if needed (e.g. -t FILE -o FILE instead of stdin/stdout)."""
    name = "splitta"

    def __init__(self, splitta_dir: str, python_bin: str = "python2",
                 model: str = "model_nb", **kw):
        super().__init__([python_bin, "%s/sbd.py" % splitta_dir.rstrip("/"), "-m",
                          "%s/%s" % (splitta_dir.rstrip("/"), model)], **kw)
