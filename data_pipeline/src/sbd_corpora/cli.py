"""Command line interface for the team's corpus preparation component."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .io import validate_dataset, write_dataset
from .model import DataError
from .ud import collect_ud
from .wsj import collect_wsj


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare WSJ and UD datasets for sentence boundary detection")
    sub = parser.add_subparsers(dest="command", required=True)
    wsj = sub.add_parser("wsj", help="Convert section-labeled Penn Treebank .mrg, .pos or .words files")
    wsj.add_argument("--input", required=True, type=Path, help="WSJ section directory or one file")
    wsj.add_argument("--output", required=True, type=Path, help="Output directory")
    wsj.add_argument("--raw-root", type=Path, help="Optional directory containing matching raw .txt/.raw files")
    ptb = sub.add_parser("wsj-ptb", help="Align the instructor's original WSJ parses and raw text by article ID")
    ptb.add_argument("--parses", required=True, type=Path, help="PTB-parses.tgz or extracted WSJ parse directory")
    ptb.add_argument("--raw", required=True, type=Path, help="wsj-raw.zip or extracted WSJ raw directory")
    ptb.add_argument("--output", required=True, type=Path)
    course = sub.add_parser("wsj-course", help="Restore article IDs and proposal splits from the NYU course ZIP")
    course.add_argument("--input", required=True, type=Path, help="WSJ_POS_CORPUS_FOR_STUDENTS.zip")
    course.add_argument("--nltk-sample", type=Path, help="Optional official NLTK treebank.zip for sections 00 and 01")
    course.add_argument("--extra-wsj", type=Path, help="Additional per-article PTB files, e.g. the section 22 folder")
    course.add_argument("--raw-root", type=Path, help="Matching raw files for --extra-wsj")
    course.add_argument("--output", required=True, type=Path)
    course.add_argument("--require-complete", action="store_true", help="Fail if any indexed article is absent")
    ud = sub.add_parser("ud", help="Convert official UD .conllu train/dev/test files")
    ud.add_argument("--input", required=True, type=Path)
    ud.add_argument("--output", required=True, type=Path)
    ud.add_argument("--domain", required=True, help="Unique treebank name, e.g. ewt, gum, gentle")
    validation = sub.add_parser("validate", help="Validate emitted JSONL and split integrity")
    validation.add_argument("--dataset", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> int:
    options = build_parser().parse_args(argv)
    try:
        if options.command == "wsj":
            docs = collect_wsj(options.input, raw_root=options.raw_root)
            manifest = write_dataset(docs, options.output, "wsj")
            report = validate_dataset(options.output / "wsj")
        elif options.command == "wsj-ptb":
            from .course_wsj import audit_course_coverage
            from .nltk_wsj import collect_paired_wsj

            source_inventory = {}
            docs = collect_paired_wsj(options.parses, options.raw, report=source_inventory)
            coverage = audit_course_coverage(docs)
            coverage["source_inventory"] = source_inventory
            if not coverage["complete"]:
                raise DataError(f"Missing WSJ articles in sections {coverage['incomplete_sections']}")
            manifest = write_dataset(docs, options.output, "wsj", wsj_coverage=coverage)
            report = validate_dataset(options.output / "wsj")
        elif options.command == "wsj-course":
            from .course_wsj import collect_course_wsj, audit_course_coverage
            from .nltk_wsj import collect_nltk_wsj

            if options.raw_root and not options.extra_wsj:
                raise DataError("--raw-root for wsj-course requires --extra-wsj")
            docs = collect_course_wsj(options.input)
            if options.nltk_sample:
                docs.extend(collect_nltk_wsj(options.nltk_sample))
            if options.extra_wsj:
                docs.extend(collect_wsj(options.extra_wsj, raw_root=options.raw_root))
            coverage = audit_course_coverage(docs)
            if options.require_complete and not coverage["complete"]:
                raise DataError(f"WSJ article coverage is incomplete in sections {coverage['incomplete_sections']}")
            manifest = write_dataset(docs, options.output, "wsj", wsj_coverage=coverage)
            report = validate_dataset(options.output / "wsj")
        elif options.command == "ud":
            if not options.domain.isidentifier():
                raise DataError("--domain must be a simple identifier such as ewt, gum, gentle")
            docs = collect_ud(options.input, domain=options.domain)
            manifest = write_dataset(docs, options.output, f"ud_{options.domain}")
            report = validate_dataset(options.output / f"ud_{options.domain}")
        else:
            report = validate_dataset(options.dataset)
            manifest = None
    except (DataError, OSError, UnicodeError) as exc:
        print(f"data pipeline error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"validation": report, "manifest": manifest}, indent=2))
    return 0
