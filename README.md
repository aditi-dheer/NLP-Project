# Sentence Splitter

The corpus preparation guide covers the course WSJ archive, Universal Dependencies data and the commands for running both baselines through the official scorer. [Prepare and score the data](data_pipeline/INTEGRATION.md)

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
