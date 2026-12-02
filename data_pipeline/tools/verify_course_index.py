"""Rebuild article counts from Czech-PDTC and cross-check English predicate pointers.

Requires NLTK for its Porter stemmer. Read local copies of the official resources:
UD Czech-PDTC r2.17 (train-wt0, train-wt1, train-wt2, dev, test), the NLTK
data archives propbank.zip and nombank.1.0.zip, and the original NYU POS ZIP.
Run with --help for the path arguments. The output contains counts and hashes.
"""

import argparse
from collections import Counter, defaultdict
from functools import cache
import hashlib
from itertools import groupby
import json
from pathlib import Path
import re
from zipfile import ZipFile

from nltk.stem import PorterStemmer


def verify_index(paths, index_path):
    counts = Counter()
    seen = set()
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                match = re.fullmatch(r"# sent_id = (wsj(\d{4})-\S+)\s*", line)
                if match:
                    sentence_id, article = match.groups()
                    if sentence_id in seen:
                        raise ValueError(f"Repeated Czech-PDTC sentence ID {sentence_id}")
                    seen.add(sentence_id)
                    counts["wsj_" + article] += 1
    counts = dict(sorted(counts.items()))
    tsv = "doc_id\tsentences\n" + "".join(f"{key}\t{n}\n" for key, n in counts.items())
    if tsv != index_path.read_text(encoding="utf-8"):
        raise ValueError("Counts reconstructed from Czech-PDTC do not match the article index")
    return counts, hashlib.sha256(tsv.encode("utf-8")).hexdigest()


stemmer = PorterStemmer()


@cache
def stem(word):
    return stemmer.stem(word.casefold())


def read_pointers(propbank, nombank):
    pointers = defaultdict(list)
    inputs = [(propbank, "propbank/prop.txt", 4), (nombank, "nombank.1.0/nombank.1.0", 3)]
    for path, member, lemma_column in inputs:
        with ZipFile(path) as bundle, bundle.open(member) as stream:
            for raw in stream:
                row = raw.decode("utf-8").split()
                if row[1].isdigit() and row[2].isdigit():
                    article = Path(row[0]).stem
                    lemma = row[lemma_column].split(".")[0] if lemma_column == 4 else row[lemma_column]
                    pointers[article].append((int(row[1]), int(row[2]), stem(lemma)))
    return pointers


def verify_english(course_zip, counts, pointers):
    articles = sentences = total_pointers = 0
    totals = Counter()
    sources = [("WSJ_02-21.pos", range(2, 22)), ("WSJ_23.words", [23]), ("WSJ_24.pos", [24])]
    with ZipFile(course_zip) as bundle:
        for name, sections in sources:
            member = "WSJ_POS_CORPUS_FOR_STUDENTS/" + name
            with bundle.open(member) as stream:
                source = [
                    [stem(line.decode("utf-8").split()[0]) for line in lines]
                    for nonblank, lines in groupby(stream, key=lambda row: bool(row.strip()))
                    if nonblank
                ]
            start = 0
            for article, size in counts.items():
                if int(article[4:6]) not in sections:
                    continue
                matches = Counter()
                for sentence, position, lemma in pointers[article]:
                    if not 0 <= sentence < size:
                        raise ValueError(f"Pointer exceeds sentence count for {article}")
                    # The syntax pointers count PTB empty categories. Allow up
                    # to eight preceding visible tokens, identically for controls.
                    for shift in (0, -1, 1):
                        i = start + sentence + shift
                        if 0 <= i < len(source) and lemma in source[i][max(0, position - 8):position + 1]:
                            matches[shift] += 1
                if matches[0] <= max(matches[-1], matches[1]):
                    raise ValueError(f"Article {article} did not outperform both shifted controls")
                totals.update(matches)
                articles += 1
                sentences += size
                total_pointers += len(pointers[article])
                start += size
            if start != len(source):
                raise ValueError(f"Article counts do not cover all sentences in {name}")
    return {
        "course_articles": articles, "course_sentences": sentences,
        "english_pointers": total_pointers, "aligned_pointer_matches": totals[0],
        "previous_sentence_matches": totals[-1], "next_sentence_matches": totals[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdtc", type=Path, nargs="+", required=True, help="WSJ-bearing Czech-PDTC r2.17 CoNLL-U files")
    parser.add_argument("--index", type=Path,
                        default=Path(__file__).resolve().parents[1] / "src/sbd_corpora/wsj_article_counts.tsv")
    parser.add_argument("--course-zip", type=Path, required=True)
    parser.add_argument("--propbank", type=Path, required=True, help="NLTK propbank.zip")
    parser.add_argument("--nombank", type=Path, required=True, help="NLTK nombank.1.0.zip")
    args = parser.parse_args()
    counts, digest = verify_index(args.pdtc, args.index)
    pointers = read_pointers(args.propbank, args.nombank)
    report = verify_english(args.course_zip, counts, pointers)
    print(json.dumps({
        "index_sha256": digest, "index_articles": len(counts), "index_sentences": sum(counts.values()),
        **report,
    }, indent=2))


if __name__ == "__main__":
    main()
