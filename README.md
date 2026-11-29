# Supervised classifier, features, external tools

```
sentsplit/candidates.py   candidate generation (punct, closers, newline, para, optional : ;)
sentsplit/features.py     feature extraction, groups: shape / abbrev / starter / layout
sentsplit/stats.py        abbreviation + sentence-starter statistics (swap point for the hybrid module)
sentsplit/classifier.py   System C: logistic regression, threshold tuning, save/load
sentsplit/external.py     Punkt, OpenNLP, Splitta, ersatz wrappers (offset-safe)
sentsplit/evaluate.py     local scorer, candidate recall, punct error rate, error dump
sentsplit/io.py           doc / offset formats + THE OFFSET CONVENTION
tools/make_fixtures.py    synthetic docs with gold offsets
tests/                    21 tests
```
Setup: `pip install -r requirements.txt`. Run tests: `python -m pytest tests -q`.
