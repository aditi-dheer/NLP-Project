# Corpus handoff for Group 31

The team tools read `documents.jsonl` for prediction and `gold.jsonl` for training or scoring. Join them by document ID. Offsets are exclusive Unicode character positions after the final non-whitespace character of each sentence. For `A. B.` the offsets are 2 and 5.

## Available data

| Corpus | Training documents / sentences | Development documents / sentences | Test documents / sentences |
| --- | ---: | ---: | ---: |
| WSJ | 1,776 / 37,740 | 155 / 3,762 | 381 / 7,706 |
| UD English EWT | 540 / 12,544 | 318 / 2,001 | 316 / 2,077 |
| UD English GUM | 165 / 9,520 | 26 / 1,341 | 26 / 1,285 |
| UD English GENTLE | — | — | 26 / 1,334 |

**WSJ coverage.** All 25 proposal sections are represented. Training uses 00–02 and 07–22, development uses 23–24, and the final test uses 03–06. Original article IDs are disjoint across all three splits. The pinned structural index agrees with the sentence count of each of the 2,312 articles.

**WSJ alignment.** The converter aligned 1,966 articles to decoded source text and recorded both original and model-text end offsets in the gold records. It removed release markup and normalized layout in model input so original line breaks cannot reveal gold sentences. For the remaining 346 articles it reconstructed text from the parse and recorded the reason in article provenance. PTB tokenization can change spacing, quotes, and punctuation in reconstructed text.

The official parse tar also contains 287 legacy `.cmb` files. The benchmark uses the 2,312 standard `.mrg` articles, yielding the same 7,706 held-out reference boundaries reported by Read et al. The 187 raw articles outside that index have no corresponding `.mrg` file. The verification record lists their IDs and the raw alignment outcome of each reconstructed article. [Source verification](verification/wsj-verification.json) · [Read et al., 2012](https://aclanthology.org/C12-2096.pdf)

**Repeated source text.** One five-sentence earnings notice appears verbatim under eight WSJ training IDs and three held-out test IDs. All IDs follow their source sections. EWT has a pair of identical documents within development. Report the WSJ overlap when interpreting final test scores.

**UD coverage.** All seven published splits from release r2.15 are included. EWT and GUM training documents can supply unlabeled text for Yang’s domain statistics. GENTLE publishes only a test split. Each gold span was checked against its source sentence, with paragraph boundaries retained. The [verification record](verification/ud-r2.15.json) contains upstream commits, file hashes and split counts.

## Rebuild the corpora

From the repository root, use Python 3.10 or later.

```sh
python -m pip install -r requirements.txt -e ./data_pipeline
python -m pytest -q
mkdir -p data/sources
```

Download `PTB-parses.tgz` and `wsj-raw.zip` from the instructor’s [NYU class Drive folder](https://drive.google.com/drive/folders/1a7La0Vqq1Q47wXpMG38gl3pMl_IxZ-6L) and place both files under `data/sources/`. These materials are available to class members for the final project. [Course resources](https://cs.nyu.edu/courses/fall26/CSCI-UA.0469-001/#Downloadable%20Resources)

```sh
python -m sbd_corpora wsj-ptb --parses data/sources/PTB-parses.tgz \
  --raw data/sources/wsj-raw.zip --output data/processed
python -m sbd_corpora validate --dataset data/processed/wsj
```

With only the homework ZIP, the `wsj-course` command recovers original article IDs from a fingerprinted token sequence. This alternative emits a coverage manifest identifying missing articles. The commands below add sections 00–01 from the NLTK sample to the homework sources for a partial training set. Supplying a separately licensed section 22 with `--extra-wsj /path/to/parsed/mrg/wsj/22 --require-complete` completes the article inventory.

```sh
curl -fL https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/treebank.zip \
  -o data/sources/nltk-treebank.zip
python -m sbd_corpora wsj-course --input "$HOME/Downloads/WSJ_POS_CORPUS_FOR_STUDENTS.zip" \
  --nltk-sample data/sources/nltk-treebank.zip --output data/homework-processed
```

The independent article index was derived from WSJ sentence identifiers in Czech-PDTC r2.17. The homework mapping was also checked against English PropBank/NomBank predicate positions and the separate NYU chunking archive. [PCEDT source](https://ufal.mff.cuni.cz/pcedt2.0/) · [Index attribution](src/sbd_corpora/wsj_article_counts.LICENSE.txt) · [Index verification tool](tools/verify_course_index.py)

Run the following loop once from a fresh `data/sources` folder to obtain the UD releases.

```sh
for corpus in EWT GUM GENTLE
do
  git clone --depth 1 --branch r2.15 "https://github.com/UniversalDependencies/UD_English-${corpus}.git" "data/sources/${corpus}"
  domain=$(echo "$corpus" | tr '[:upper:]' '[:lower:]')
  python -m sbd_corpora ud --domain "$domain" --input "data/sources/$corpus" --output data/processed
done
```

## Train, predict and score

From the repository root, place the prepared datasets under `data/processed/` or set `wsj` to the extracted WSJ directory. Training below uses the full proposed training split. Keep final test labels reserved until the team freezes its models. Raw corpus text stays in the local dataset folder.

```sh
wsj=data/processed/wsj
mkdir -p data/results
python -m sentsplit train --train-docs "$wsj/train/documents.jsonl" --train-gold "$wsj/train/gold.jsonl" \
  --dev-docs "$wsj/dev/documents.jsonl" --dev-gold "$wsj/dev/gold.jsonl" --model data/results/system-C.joblib
python -m sentsplit predict --model data/results/system-C.joblib --docs "$wsj/dev/documents.jsonl" --out data/results/C.json
python -m sentsplit.baselines --system A --docs "$wsj/dev/documents.jsonl" --out data/results/A.json
python -m sentsplit.baselines --system B --docs "$wsj/dev/documents.jsonl" --out data/results/B.json
python -m sentsplit.scorer --docs "$wsj/dev/documents.jsonl" --gold "$wsj/dev/gold.jsonl" \
  --pred A=data/results/A.json B=data/results/B.json C=data/results/C.json --json data/results/wsj-dev.json
```

## Development results

The official scorer micro-averages sentence boundaries. Scores are percentages. The final column excludes the last boundary of each document. The WSJ rows use all 155 original development articles.

| Development data | System | Precision | Recall | F1 | F1 excluding document ends |
| --- | --- | ---: | ---: | ---: | ---: |
| WSJ 23–24 | A (punctuation) | 77.84 | 97.47 | 86.56 | 86.05 |
| WSJ 23–24 | B (rules) | 98.95 | 95.51 | 97.20 | 97.08 |
| WSJ 23–24 | C (supervised) | 99.62 | 97.00 | 98.29 | 98.22 |
| EWT r2.15 | A (punctuation) | 94.78 | 79.91 | 86.71 | 83.94 |
| EWT r2.15 | B (rules) | 98.66 | 84.61 | 91.09 | 89.26 |
| EWT r2.15 | C (supervised) | 99.25 | 79.81 | 88.48 | 86.01 |

System C used default settings and its WSJ-trained weights for both development corpora. Held-out test labels were used only to validate corpus structure during preparation.
