"""Read-only validation for ``data/caption.txt``.

Scans caption lines (tab- or whitespace-separated), tokenizes them with the
structure-aware tokenizer and reports length / UNK / overlong / empty stats.
The caption and dictionary files are never modified.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
from typing import List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from data.latex_tokenizer import tokenize_latex
from models.caption_encoder import build_vocab


def _read_caption_lines(path: str) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.rstrip("\n").strip()
            if not line:
                continue
            parts = line.split(None, 1)
            if len(parts) < 2:
                rows.append((parts[0], ""))
            else:
                rows.append((parts[0], parts[1]))
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate caption tokenization (read-only)")
    parser.add_argument("--caption", default="data/caption.txt")
    parser.add_argument("--dictionary", default="data/dictionary.txt")
    parser.add_argument("--max-len", type=int, default=256)
    parser.add_argument("--samples", type=int, default=5)
    args = parser.parse_args()

    if not os.path.exists(args.caption):
        raise FileNotFoundError(args.caption)
    if not os.path.exists(args.dictionary):
        raise FileNotFoundError(args.dictionary)

    token2id, _ = build_vocab(args.dictionary)
    rows = _read_caption_lines(args.caption)

    lengths: List[int] = []
    empty = 0
    overlong = 0
    unknown_total = 0
    unknown_tokens: Counter = Counter()
    sample_rows: List[Tuple[str, str, int]] = []

    for name, formula in rows:
        tokens = tokenize_latex(formula)
        lengths.append(len(tokens))
        if not tokens:
            empty += 1
        if len(tokens) > args.max_len:
            overlong += 1
        unknown = [tok for tok in tokens if tok not in token2id]
        unknown_total += len(unknown)
        unknown_tokens.update(unknown)
        if len(sample_rows) < args.samples:
            sample_rows.append((name, formula, len(tokens)))

    print(f"file: {args.caption}")
    print(f"dictionary: {args.dictionary} ({len(token2id)} entries incl. pad/unk)")
    print(f"captions: {len(rows)}")
    if lengths:
        ordered = sorted(lengths)
        print(
            "token length: "
            f"min={ordered[0]} max={ordered[-1]} mean={sum(ordered)/len(ordered):.2f} "
            f"p95={ordered[int(0.95 * (len(ordered)-1))]} p99={ordered[int(0.99 * (len(ordered)-1))]}"
        )
    print(f"empty captions: {empty}")
    print(f"overlong (> {args.max_len}): {overlong}")
    print(f"UNK tokens: {unknown_total} (unique {len(unknown_tokens)})")
    if unknown_tokens:
        print("top UNK: " + ", ".join(f"{tok!r}={cnt}" for tok, cnt in unknown_tokens.most_common(10)))

    print("samples:")
    for name, formula, length in sample_rows:
        tokens = tokenize_latex(formula)
        preview = " ".join(tokens[:20])
        suffix = " ..." if len(tokens) > 20 else ""
        print(f"  {name}: len={length} | {preview}{suffix}")


if __name__ == "__main__":
    main()
