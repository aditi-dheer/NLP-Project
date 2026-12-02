# Sentence Splitter: corpus preparation

This directory contains **Vihaan's assigned part** of the NLP Group 31 final project: WSJ text alignment, Universal Dependencies (UD) corpus conversion, and deterministic train/development/test partitions. It does **not** implement the team's sentence-boundary classifier, baseline models, hybrid model, or scorer.

The interface follows the group's October 28 proposal: UTF-8 documents keyed by document ID, with sentence-end character offsets in a separate label file. It uses Python's standard library and requires Python 3.10 or newer.

## Installation and checks

From this directory:

```sh
python -m pip install -e .
python -m unittest discover -s tests -v
```

## Convert WSJ

For the complete NYU corpus, use the `wsj-ptb` archive command in the [handoff guide](INTEGRATION.md). It pairs each standard parse with its original raw article, projects successful alignments to model-facing text, and records the original offsets separately. For extracted individual files, provide individual Penn Treebank files such as `wsj/02/wsj_0201.mrg` (or `wsj_0201.pos`). An optional raw-text directory may contain corresponding `wsj_0201.txt` or `wsj_0201.raw` files.

```sh
sbd-corpora wsj --input /path/to/PTB/wsj --raw-root /path/to/wsj/raw --output processed
sbd-corpora validate --dataset processed/wsj
```

If original raw text is available, offsets are validated against that exact text. If raw text is missing, the pipeline detokenizes the Penn Treebank tokens and marks the document's provenance as `detokenized`. When raw alignment fails, it raises an error rather than silently inventing gold offsets.

For the original NYU course ZIP, use `sbd-corpora wsj-course`. This command checks the exact token sequence before recovering article IDs from a verified structural index. A stand-alone mixed-section file lacks this verification and the general `wsj` command rejects it. The [handoff guide](INTEGRATION.md) covers the verified course path, sections 00 and 01, and how to add section 22.

WSJ section assignment is **exactly** the project proposal, not the HW3 assignment:

| Split | WSJ sections |
| --- | --- |
| Train | 00, 01, 02, 07–22 |
| Development | 23–24 |
| Test | 03–06 |

## Convert UD

Download the official `.conllu` data from each public UD treebank. Feed each corpus separately; do not combine their document IDs or their official splits.

- [UD English EWT](https://github.com/UniversalDependencies/UD_English-EWT)
- [UD English GUM](https://github.com/UniversalDependencies/UD_English-GUM)
- [UD English GENTLE](https://github.com/UniversalDependencies/UD_English-GENTLE)

```sh
sbd-corpora ud --input /path/to/UD_English-EWT --domain ewt --output processed
sbd-corpora ud --input /path/to/UD_English-GUM --domain gum --output processed
sbd-corpora ud --input /path/to/UD_English-GENTLE --domain gentle --output processed
sbd-corpora validate --dataset processed/ud_ewt
```

The converter uses `# text` as the authoritative sentence text. When this field is absent, it reconstructs from visible surface forms, including multiword tokens and `SpaceAfter=No`. It respects `# newdoc` and `# newpar` metadata. It joins sentences within a document using a single space and preserves explicit paragraph boundaries as `\n\n`, avoiding the leakage that would result from putting a newline at every gold sentence break. Test and development files retain their official UD partitions.

UD sources are **not included in this package**. The official repositories list licensing terms; retain attribution and comply with each treebank's license when distributing data.

## Outputs and integration

Each dataset generates these files, where `SPLIT` is `train`, `dev`, or `test`:

```
processed/wsj/SPLIT/documents.jsonl
processed/wsj/SPLIT/gold.jsonl
processed/wsj/manifest.json
processed/ud_ewt/SPLIT/documents.jsonl
processed/ud_ewt/SPLIT/gold.jsonl
processed/ud_ewt/manifest.json
```

`documents.jsonl` is the **model input**, without gold sentence-boundary labels:

```json
{"document_id":"wsj_2301","paragraph_start_offsets":[0],"provenance":{"alignment":"detokenized","input_file":"wsj_2301.pos","offset_unit":"unicode_codepoints_exclusive_end","wsj_section":"23"},"source":"wsj","split":"dev","text":"Hello. No."}
```

`gold.jsonl` contains boundary annotations. In the paired-archive workflow, an aligned article also has `raw_sentence_end_offsets` relative to its original decoded article. All models and scoring commands use `sentence_end_offsets` relative to the emitted document text.

```json
{"document_id":"wsj_2301","sentence_end_offsets":[6,10]}
```

A boundary is the **exclusive** ending character offset, counted in Python Unicode code points (not UTF-8 bytes). `text[:6] == "Hello."` in the example. The model must output the same document IDs and offset convention. `paragraph_start_offsets` contains 0 and any explicit later paragraph starts.

The output files are sorted by stable document ID. `manifest.json` reports document/sentence counts, observed WSJ sections, and whether WSJ text was aligned or reconstructed. The validator catches duplicate IDs across splits, mismatched text/gold records, and invalid offsets.

For commands using the team baselines and scorer, see [the integration guide](INTEGRATION.md). Only pass the text records to model inference; pass the separate gold file to Eric's scorer. This is especially important for held-out test data and Paul's unlabeled target-domain statistics.

## Scope and limitations

- The pipeline **does not train on or tune against official test labels**. It only prepares separate reference files for evaluation.
- Accurate alignment to *original* WSJ text requires the corresponding raw file. Reconstructed text is a documented fallback, not a claim that the original article's character offsets have been recovered.
- Source `.mrg` files are read one parsed sentence at a time, and `-NONE-` traces are ignored. The parser uses regular expressions over PTB terminal nodes; advanced PTB extensions should be checked with real licensed data.
- Files lacking an unambiguous WSJ section or official UD split are rejected; they are not guessed into a training split.
- This pipeline does not implement Brown data ingestion because that was not included in Vihaan's assigned module in the proposal.
