"""Explicit, audited corpus partitions from the agreed group proposal."""

from __future__ import annotations

import re
from pathlib import Path

from .model import DataError, Split

# Follows the group's October 28 proposal, rather than the homework splits.
WSJ_SECTIONS: dict[Split, frozenset[str]] = {
    "train": frozenset({"00", "01", "02"} | {f"{i:02d}" for i in range(7, 23)}),
    "dev": frozenset({"23", "24"}),
    "test": frozenset({"03", "04", "05", "06"}),
}


def split_for_wsj_section(section: str) -> Split:
    matches = [split for split, sections in WSJ_SECTIONS.items() if section in sections]
    if len(matches) != 1:
        raise DataError(f"WSJ section {section!r} is not in the agreed train/dev/test partition")
    return matches[0]


def wsj_section_from_path(path: Path) -> str:
    """Infer a WSJ section only when the source filename is unambiguous.

    wsj_0201.mrg belongs to section 02; WSJ_24.pos belongs to section 24.
    Aggregates such as WSJ_02-21.pos are deliberately rejected.
    """
    match = re.fullmatch(r"wsj_(\d{2})(\d{2})?", path.stem, flags=re.IGNORECASE)
    if match:
        return match.group(1)
    # Some PTB distributions use numeric parent directories and numbered files.
    if re.fullmatch(r"\d{2}", path.parent.name) and re.fullmatch(r"\w+_\d{4}", path.stem):
        return path.parent.name
    raise DataError(
        f"Cannot infer a single WSJ section from {path}. "
        "Supply per-section files (not WSJ_02-21.pos) so train/test data cannot be mixed."
    )


def ud_split_from_path(path: Path) -> Split:
    # Examples: en_ewt-ud-train.conllu, en_gum-ud-dev.conllu.
    match = re.search(r"(?:^|[-_])(train|dev|test)(?:\.|$)", path.name, flags=re.IGNORECASE)
    if match is None:
        raise DataError(f"Cannot infer an official UD split from filename: {path.name}")
    return match.group(1).lower()  # type: ignore[return-value]
