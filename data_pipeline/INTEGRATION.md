# Prepare and score the WSJ development data

Run these commands from the repository root with Python 3.10 or later.

```sh
python -m pip install -r requirements.txt -e ./data_pipeline
python -m pytest -q
```

The project uses WSJ sections 23 and 24 for development. Each course file combines a whole section into one document. Section 23 has blank lines between sentences, which provide gold boundaries even though the tokens have no POS tags. Without the original article text, the converter detokenizes each section and counts character offsets in that reconstructed text.

```sh
archive="$HOME/Downloads/WSJ_POS_CORPUS_FOR_STUDENTS.zip"
mkdir -p data/wsj-dev-inputs
unzip -jo "$archive" \
  'WSJ_POS_CORPUS_FOR_STUDENTS/WSJ_23.words' \
  'WSJ_POS_CORPUS_FOR_STUDENTS/WSJ_24.pos' -d data/wsj-dev-inputs
python -m sbd_corpora wsj --input data/wsj-dev-inputs --output data/processed
python -m sbd_corpora validate --dataset data/processed/wsj
```

The two sections together contain 3,762 gold boundaries. The file `WSJ_02-21.pos` combines training sections with held-out sections 03–06 and has no section markers. Training and final testing require sources with identifiable sections.

## Run the team baselines and official scorer

```sh
dev=data/processed/wsj/dev
python -m sentsplit.baselines --system A --docs "$dev/documents.jsonl" --out data/pred-A.json
python -m sentsplit.baselines --system B --docs "$dev/documents.jsonl" --out data/pred-B.json
python -m sentsplit.scorer --docs "$dev/documents.jsonl" --gold "$dev/gold.jsonl" \
  --pred A=data/pred-A.json B=data/pred-B.json --json data/wsj-dev-results.json
```

Predictors receive only the text records. The scorer joins predictions and gold labels by document ID. A sentence end is the exclusive index after its last non-whitespace character in the document's Unicode text. For `A. B.` the offsets are 2 and 5.

## Use a Universal Dependencies release

Run each treebank separately to retain its official splits. For example, to check English Web Treebank development data from release r2.15, download the [official development file](https://github.com/UniversalDependencies/UD_English-EWT/blob/r2.15/en_ewt-ud-dev.conllu) and run:

```sh
python -m sbd_corpora ud --domain ewt --input /path/to/en_ewt-ud-dev.conllu --output data/processed
python -m sbd_corpora validate --dataset data/processed/ud_ewt
```

This file contains 318 documents and 2,001 sentences. Use its `dev/documents.jsonl` and `dev/gold.jsonl` with the same scorer. Record the treebank release in any results. See the [converter reference](README.md) for the WSJ split table, raw-text alignment and UD conventions.

## Development results

The official scorer micro-averages sentence-boundary counts across documents. All values below are percentages. The final column excludes the last boundary of each document.

| Development data | System | Precision | Recall | F1 | F1 excluding document ends |
| --- | --- | ---: | ---: | ---: | ---: |
| WSJ 23–24 | A (punctuation) | 78.45 | 97.42 | 86.91 | 86.90 |
| WSJ 23–24 | B (rules) | 99.39 | 95.40 | 97.36 | 97.35 |
| English Web Treebank r2.15 | A (punctuation) | 94.78 | 79.91 | 86.71 | 83.94 |
| English Web Treebank r2.15 | B (rules) | 98.66 | 84.61 | 91.09 | 89.26 |

WSJ scores use the two reconstructed section texts. Both runs use the existing team baselines with their default settings. Held-out evaluation of the supervised and hybrid systems is still pending.
