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
