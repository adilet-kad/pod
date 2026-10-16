"""SQuAD-style answer normalisation, matching and labels."""

from __future__ import annotations

import re
import string
from collections import Counter

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)


def normalize_answer(s: str) -> str:
    s = str(s).lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    return " ".join(s.split())


def token_f1(pred: str, gold: str) -> float:
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    if not p or not g:
        return float(p == g)
    common = Counter(p) & Counter(g)
    ns = sum(common.values())
    if ns == 0:
        return 0.0
    prec, rec = ns / len(p), ns / len(g)
    return 2 * prec * rec / (prec + rec)


REFUSAL_PATTERNS = re.compile(
    r"(unanswerable|cannot be determined|can not be determined|not (be )?determined|"
    r"no answer|not mentioned|not provided|not stated|do(es)? not (contain|mention|provide|say)|"
    r"insufficient (information|evidence)|not enough information|i don'?t know|unknown|"
    r"cannot answer|can't answer|not specified|not given|not available)",
    re.IGNORECASE,
)


def is_refusal(answer: str) -> bool:
    a = str(answer).strip()
    return bool(REFUSAL_PATTERNS.search(a)) and len(a.split()) <= 20


def label_answer(answer: str, golds: list[str], max_tokens: int = 10):
    """Return (y, best_f1, ambiguous).

    y = 1 if a gold alias equals the answer, is contained in an answer of at most max_tokens
    tokens, or reaches token F1 >= 0.8. Items with 0.3 <= F1 < 0.8 are flagged ambiguous and
    labelled by F1 >= 0.5.
    """
    na = normalize_answer(answer)
    toks = na.split()
    best = 0.0
    for g in golds:
        ng = normalize_answer(g)
        if not ng:
            continue
        if na == ng:
            return 1, 1.0, 0
        if len(toks) <= max_tokens and re.search(r"(^|\s)" + re.escape(ng) + r"(\s|$)", na):
            return 1, 1.0, 0
        best = max(best, token_f1(answer, g))
    if best >= 0.8:
        return 1, best, 0
    if best >= 0.3:
        return int(best >= 0.5), best, 1
    return 0, best, 0
