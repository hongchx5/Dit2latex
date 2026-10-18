"""LaTeX caption tokenizer and structural parser.

The caption file may store formulas either as whitespace-separated tokens or as
compact LaTeX.  Both forms are normalised to the same token sequence here.

The parser also derives lightweight structure annotations used by the caption
encoder:

* ``depth_ids``   -- grouping depth (curly/square/round brackets), clamped.
* ``role_flags``  -- six multi-hot roles (fraction numerator/denominator,
  superscript, subscript, sqrt argument/index).
* ``type_ids``    -- command / brace / operator / digit / letter / other.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple, Union

PAD_ID = 0
UNK_ID = 1
PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"

TYPE_COMMAND = 0
TYPE_BRACE = 1
TYPE_OPERATOR = 2
TYPE_DIGIT = 3
TYPE_LETTER = 4
TYPE_OTHER = 5
NUM_TYPES = 6

ROLE_FRAC_NUM = 0
ROLE_FRAC_DEN = 1
ROLE_SUP = 2
ROLE_SUB = 3
ROLE_SQRT_ARG = 4
ROLE_SQRT_INDEX = 5
NUM_ROLES = 6
ROLE_NAMES = ("frac_num", "frac_den", "sup", "sub", "sqrt_arg", "sqrt_index")

# Commands (including escaped punctuation), brackets, and single characters.
_TOKEN_RE = re.compile(r"\\[A-Za-z]+|\\[^A-Za-z]|[{}()\[\]^_]|[0-9]|[A-Za-z]|\S")

_NORMALIZE_COMMANDS = {
    "\\dfrac": "\\frac",
    "\\tfrac": "\\frac",
}

_SIZE_COMMANDS = {
    "\\left", "\\right", "\\middle",
    "\\big", "\\Big", "\\bigg", "\\Bigg",
    "\\bigl", "\\bigr", "\\Bigl", "\\Bigr",
    "\\biggl", "\\biggr", "\\Biggl", "\\Biggr",
    "\\bigm", "\\Bigm", "\\biggm", "\\Biggm",
}

_OPERATOR_CHARS = set("^_+-=*/<>!|,:;.%&")
_BRACE_CHARS = set("{}[]()")
_OPEN_TO_CLOSE = {"{": "}", "[": "]", "(": ")"}


def _normalise_command(token: str) -> str:
    token = _NORMALIZE_COMMANDS.get(token, token)
    return token


def tokenize_latex(formula: str) -> List[str]:
    """Tokenize compact or whitespace-separated LaTeX into atomic tokens.

    Commands, brackets, ``^``/``_``, operators, letters and digits become
    individual tokens.  ``\\dfrac``/``\\tfrac`` are normalised to ``\\frac``;
    sizing commands such as ``\\left``/``\\right``/``\\big`` are dropped while
    their delimiters are kept.  Unknown commands are retained (mapped to UNK
    later by the vocabulary encoder).
    """
    tokens: List[str] = []
    for match in _TOKEN_RE.finditer(formula):
        token = _normalise_command(match.group(0))
        if token in _SIZE_COMMANDS:
            continue
        tokens.append(token)
    return tokens


def token_type(token: str) -> int:
    """Return the type id for one token."""
    if token.startswith("\\"):
        return TYPE_COMMAND
    if token in _BRACE_CHARS:
        return TYPE_BRACE
    if token in _OPERATOR_CHARS:
        return TYPE_OPERATOR
    if len(token) == 1 and token.isdigit():
        return TYPE_DIGIT
    if len(token) == 1 and token.isalpha():
        return TYPE_LETTER
    return TYPE_OTHER


def _parse_structure_tokens(
    tokens: Sequence[str], max_depth: int = 8
) -> Tuple[List[int], List[List[int]], List[int]]:
    n = len(tokens)
    depth_ids = [0] * n
    role_flags: List[List[int]] = [[0] * NUM_ROLES for _ in range(n)]
    type_ids = [token_type(tok) for tok in tokens]
    assigned = [False] * n

    def mark(index: int, depth: int, roles: int) -> None:
        if index < 0 or index >= n:
            return
        depth_ids[index] = max(0, min(int(depth), int(max_depth)))
        role_flags[index] = [1 if roles & (1 << bit) else 0 for bit in range(NUM_ROLES)]
        assigned[index] = True

    def parse_sequence(index: int, stop: Union[str, None], depth: int, roles: int) -> int:
        while index < n:
            tok = tokens[index]
            if stop is not None and tok == stop:
                return index
            if tok in _OPEN_TO_CLOSE:
                mark(index, depth, roles)
                close = _OPEN_TO_CLOSE[tok]
                index = parse_sequence(index + 1, close, depth + 1, roles)
                if index < n:
                    mark(index, depth, roles)
                    index += 1
                continue
            if tok in ("}", "]", ")"):
                # Unmatched closing bracket: stop and let the caller consume it.
                return index
            if tok == "\\frac":
                mark(index, depth, roles)
                index += 1
                index = parse_argument(index, depth, roles, ROLE_FRAC_NUM)
                index = parse_argument(index, depth, roles, ROLE_FRAC_DEN)
                continue
            if tok == "\\sqrt":
                mark(index, depth, roles)
                index += 1
                if index < n and tokens[index] == "[":
                    index = parse_argument(index, depth, roles, ROLE_SQRT_INDEX, opener="[")
                index = parse_argument(index, depth, roles, ROLE_SQRT_ARG)
                continue
            if tok in ("^", "_"):
                mark(index, depth, roles)
                role_bit = ROLE_SUP if tok == "^" else ROLE_SUB
                index += 1
                index = parse_argument(index, depth, roles, role_bit, allow_single=True)
                continue
            mark(index, depth, roles)
            index += 1
        return index

    def parse_argument(
        index: int,
        depth: int,
        roles: int,
        role_bit: int,
        opener: str = "{",
        allow_single: bool = True,
    ) -> int:
        if index >= n:
            return index
        if tokens[index] == opener:
            mark(index, depth, roles)
            close = _OPEN_TO_CLOSE[opener]
            new_roles = roles | (1 << role_bit)
            index = parse_sequence(index + 1, close, depth + 1, new_roles)
            if index < n:
                mark(index, depth, roles)
                index += 1
            return index
        if allow_single:
            mark(index, depth, roles | (1 << role_bit))
            return index + 1
        return index

    parse_sequence(0, None, 0, 0)
    # Defensive fallback: every token must receive an annotation.
    for i in range(n):
        if not assigned[i]:
            mark(i, 0, 0)
    return depth_ids, role_flags, type_ids


def parse_structure(
    formula_or_tokens: Union[str, Sequence[str]], max_depth: int = 8
) -> Tuple[List[int], List[List[int]], List[int]]:
    """Parse depth / roles / types from a formula or an existing token list.

    Returns:
        ``(depth_ids, role_flags, type_ids)`` aligned with the token sequence.
    """
    if isinstance(formula_or_tokens, str):
        tokens = tokenize_latex(formula_or_tokens)
    else:
        tokens = list(formula_or_tokens)
    return _parse_structure_tokens(tokens, max_depth=max_depth)


@dataclass
class EncodedCaption:
    """A fully encoded caption including structural annotations."""

    token_ids: List[int] = field(default_factory=list)
    depth_ids: List[int] = field(default_factory=list)
    role_flags: List[List[int]] = field(default_factory=list)
    type_ids: List[int] = field(default_factory=list)
    truncated: bool = False

    def __len__(self) -> int:
        return len(self.token_ids)


def encode_caption(
    formula: str,
    token2id: Dict[str, int],
    max_len: int = 256,
    max_depth: int = 8,
) -> EncodedCaption:
    """Tokenize and structurally encode one caption."""
    tokens = tokenize_latex(formula)
    depth_ids, role_flags, type_ids = _parse_structure_tokens(tokens, max_depth=max_depth)
    token_ids = [token2id.get(tok, UNK_ID) for tok in tokens]

    truncated = len(token_ids) > max_len
    if truncated:
        token_ids = token_ids[:max_len]
        depth_ids = depth_ids[:max_len]
        role_flags = role_flags[:max_len]
        type_ids = type_ids[:max_len]

    return EncodedCaption(
        token_ids=token_ids,
        depth_ids=depth_ids,
        role_flags=role_flags,
        type_ids=type_ids,
        truncated=truncated,
    )


def encode_caption_string(
    formula: str,
    token2id: Dict[str, int],
    max_len: Union[int, None] = None,
) -> List[int]:
    """Backward-compatible token-id-only caption encoder."""
    ids = [token2id.get(tok, UNK_ID) for tok in tokenize_latex(formula)]
    if max_len is not None:
        ids = ids[:max_len]
    return ids
