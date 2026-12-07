# Sentence Splitter

The [corpus handoff](data_pipeline/INTEGRATION.md) lists the available WSJ and Universal Dependencies splits, how to reproduce them, and how to train and score the team systems.

## Findings so far (dev data)

The proposal (§1) asks three questions. This is what the dev-set evidence
answered -- WSJ (in-domain), UD EWT (web/forum/email), UD GUM (mixed
written/spoken genres); numbers are boundary P/R/F1 from
`data/results/*-dev-scores.json`, reproducible with the commands below. Per
the proposal's own rule, only dev data informed any code or model change
below; configurations were frozen before the test-set numbers in
["Test-set results"](#test-set-results-frozen-configs) were ever generated,
and nothing changed as a result of seeing them.

### 1. How much does accuracy decline outside newswire?

| System | WSJ dev F1 | UD EWT dev F1 | UD GUM dev F1 |
|---|---|---|---|
| A (punctuation only) | 0.8656 | 0.8671 (+0.002) | 0.9283 (+0.063) |
| B (hand-written rules) | 0.9720 | 0.9109 (-0.061) | 0.9788 (+0.007) |
| C (WSJ classifier) | 0.9829 | 0.8990 (-0.084) | 0.9671 (-0.016) |
| D (classifier + domain stats) | 0.9728 | 0.8990 (-0.074) | 0.9671 (-0.006) |

The WSJ-trained classifier loses the most moving to EWT; the hand-written
rules hold up better there and actually score *higher* on GUM than on WSJ.
Part of the EWT drop is a hard ceiling, not a modeling failure:
`candidate_recall` -- the fraction of gold boundaries that are even
*candidates* -- is 0.974 on WSJ and 0.963 on GUM but only 0.876 on EWT.
About one in eight EWT boundaries (headings, list items, replies with no
terminal punctuation at all) has no punctuation or layout cue to generate a
candidate from, so no system scored here can reach WSJ-level F1 on EWT no
matter how good its classifier is.

### 2. Can unsupervised domain statistics reduce that loss?

Modestly, once a real bug in the estimator was fixed, and the effect is
domain-dependent rather than a clean win everywhere. System D keeps System
C's WSJ-trained weights but re-estimates its abbreviation/sentence-starter
statistics from unlabeled target-domain text (`sentsplit/stats.py`,
`UnsupervisedStats`) -- the Punkt-style idea in proposal §4, no target
labels used.

The first working version made things *worse* on every dev set (e.g. UD EWT
F1 0.899 -> 0.884): its sentence-starter estimate conditioned on the wrong
event (how often a word is ever capitalized anywhere in the corpus, instead
of how often it's capitalized specifically right after a period), which
crushed common words like "the" to a near-zero starter score and flipped a
strongly boundary-favoring learned feature into a boundary-suppressing one.
Fixing the conditioning brought System D back to roughly tied with System C
on EWT and GUM F1, with a genuine recall gain on GUM (0.945 -> 0.953,
closing part of the gap to System B's 0.962) traded against a little
precision. The abbreviation half of the estimator still has a known issue
(documented in its docstring): it conflates "almost always written with a
period" (true abbreviations) with "often stands alone as a one-word
utterance ending in a period" (e.g. a bare "no." in casual text), which
needs a proper collocation test (what Kiss & Strunk's actual Punkt does) to
tell apart -- not yet implemented here.

### 3. Which boundary types account for the remaining errors?

From the 100-per-system dev sample on UD EWT (`dev_errors.tsv`), after
fixing System C to force a boundary at paragraph breaks (it couldn't learn
that cue: WSJ's raw-text alignment collapses all layout to single spaces,
so `kind=para` never appears during training -- see `sentsplit/classifier.py`):

| category | B (FP+FN) | C (FP+FN) |
|---|---|---|
| unpunctuated (no terminal `. ? !`, e.g. headings/replies) | 208 | 208 |
| other (ambiguous casual-text endings, emoji, trailing marks) | 107 | 148 |
| sentence-final abbreviation ("...the U.S.\| The firm...") | 8 | 3 |
| quotation-adjacent | 2 | 4 |
| number-adjacent | 5 | 4 |
| abbreviation false split ("Mr.\| Smith") | 1 | 1 |

`unpunctuated` is the single largest category for both systems and
identical in count -- these are exactly the candidate-recall-ceiling cases
from Q1, structurally unreachable without a better candidate generator, not
a classifier weakness. The real gap between B and C is in `other`: System
C still misses more ambiguous, informal-text sentence endings than System
B's hand-written rules catch, even after the paragraph-break fix closed
most of C's layout-related recall gap.

### Test-set results (frozen configs)

Generated after the dev-set work above and the model/threshold choices it
led to were finished -- per the proposal's own rule, these numbers were
not allowed to, and did not, change any code or configuration. Also
included: UD GENTLE (legal/medical/poetry/other genres), touched here for
the first time since it has no dev split. Sources:
`data/results/*-test-scores.json`.

| Corpus | A | B | C | D |
|---|---|---|---|---|
| WSJ (in-domain) | 0.8563 | 0.9785 | **0.9865** | 0.9777 |
| UD EWT | 0.8388 | **0.9009** | 0.8918 | 0.8915 |
| UD GUM | 0.9162 | **0.9767** | 0.9726 | 0.9707 |
| UD GENTLE *(first look)* | 0.6570 | 0.8554 | **0.8880** | -- |

The test numbers track the dev-set story closely, which is itself a useful
check -- no sign that dev-set choices were overfit to dev: C wins on WSJ
and GENTLE, B edges out C on EWT and GUM, same pattern as dev. GENTLE has
no row for D: there is no unlabeled GENTLE train split locally to build
Punkt-style domain statistics from, consistent with the proposal's own
caveat that Brown/GENTLE adaptation only happens "if separate suitable
unlabeled text is obtained" (§4). GENTLE is clearly the hardest genre for
every system that could run on it -- punctuation alone (A) collapses to
F1 0.657, and even the best system (C) tops out at 0.888, well below any
other corpus.

## Classifier, baselines and evaluation

```
sentsplit/candidates.py   candidate generation (punct, closers, newline, para, optional : ;)
sentsplit/features.py     feature extraction, groups: shape / abbrev / starter / layout
sentsplit/stats.py        abbreviation + sentence-starter statistics (swap point for the hybrid module)
sentsplit/classifier.py   System C: logistic regression, threshold tuning, save/load
sentsplit/external.py     Punkt, OpenNLP, Splitta, ersatz wrappers (offset-safe)
sentsplit/evaluate.py     local scorer, candidate recall, punct error rate, error dump
sentsplit/baselines.py    System A (punctuation baseline) and System B (rule-based splitter)
sentsplit/scorer.py       OFFICIAL scorer: P/R/F1, no-final variant, per-genre breakdown
sentsplit/error_analysis.py  error categories + sampled errors for manual inspection
sentsplit/io.py           doc / offset formats + THE OFFSET CONVENTION
tools/make_fixtures.py    synthetic docs with gold offsets
tests/                    model, scorer and integration tests
```
Setup: `pip install -r requirements.txt`. Run the model and corpus tests from the repository root with `python -m pytest -q`.

## Classifier and hybrid (Aditi / Yang)

```
# train System C on WSJ, tune the decision threshold on WSJ dev
python -m sentsplit train --train-docs TRAIN --train-gold train-gold.jsonl \
    --dev-docs DEV --dev-gold dev-gold.jsonl --tune-threshold --model system-C.joblib

python -m sentsplit predict --model system-C.joblib --docs DOCS --out predC.json

# System D: same WSJ-trained weights, abbreviation/sentence-starter stats
# re-estimated (Punkt-style, UnsupervisedStats) from unlabeled target-domain
# text -- no target labels are used, per the proposal's hybrid design
python -m sentsplit hybrid --model system-C.joblib \
    --domain-docs TARGET-DOMAIN-TRAIN-DOCS --docs DOCS --out predD.json
```
`--domain-docs` should be the target domain's own *unlabeled* train split
(e.g. `data/processed/ud_ewt/train/documents.jsonl`), never its dev/test
documents. On the current dev sets System D is roughly on par with System C
(and trades a little precision for better recall on UD GUM) -- see
`sentsplit/stats.py` for the `UnsupervisedStats` estimator and the
calibration note in its docstring, including a known remaining gap in the
abbreviation estimator.

## Baselines, official scorer, error analysis (Eric)

All three use the team format: documents (`.txt` directory or `.jsonl`) and
offsets as either JSON `{doc_id: [end, ...]}` or corpus `gold.jsonl` records. Both use the convention in `sentsplit/io.py`.

```
# System A (split after every . ? !) and System B (rules)
python -m sentsplit.baselines --system A --docs DOCS --out predA.json
python -m sentsplit.baselines --system B --docs DOCS --out predB.json

# official scores for any number of systems in one table
python -m sentsplit.scorer --docs DOCS --gold gold.json \
    --pred A=predA.json B=predB.json C=predC.json \
    --group-by prefix --json results.json

# error categories + 100 sampled errors per system (DEV data only)
python -m sentsplit.error_analysis --docs DOCS --gold gold.json \
    --pred B=predB.json C=predC.json --out dev_errors.tsv
```

Scorer notes:
* Reports P/R/F1 over all boundaries and again without the trivial
  document-final boundary, plus punctuation-candidate error rate and
  candidate-generation recall.
* Offsets that land on whitespace are snapped back to the preceding
  character, so whitespace differences are not counted as errors; the
  scorer prints a WARNING when this (or any other offset problem) happens.
* `--group-by prefix` breaks results down by the doc-id part before the
  first `_` (e.g. `ewt_0001` -> `ewt`); `--group-by dir` by sub-directory.
  Name UD/Brown documents accordingly to get per-genre tables.
* Its numbers match `sentsplit/evaluate.py` exactly on the fixtures
  (checked in `tests/test_baselines_scorer.py`).

Error categories: alignment, unpunctuated, sentence-final-abbrev (missed
"U.S." endings), abbreviation (false split after Mr./e.g.), quotation,
number, other.  The TSV has an empty `note` column for manual comments.
