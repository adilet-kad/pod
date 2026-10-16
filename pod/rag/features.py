"""Stage-0 retrieval features."""

from __future__ import annotations

import re

import numpy as np

STOP = set(
    """a an the of in on at to for from by with and or is are was were be been being
what which who whom whose when where why how do does did can could would should
this that these those it its as into than then there their they them he she his her
""".split()
)
_tok = re.compile(r"[a-z0-9]+")


def tokenize(s: str):
    return _tok.findall(s.lower())


def rbo(l1, l2, p=0.9):
    """Rank-biased overlap (extrapolated, Webber et al. 2010), truncated lists."""
    k = max(len(l1), len(l2))
    s1, s2, acc = set(), set(), 0.0
    for d in range(1, k + 1):
        if d <= len(l1):
            s1.add(l1[d - 1])
        if d <= len(l2):
            s2.add(l2[d - 1])
        acc += (p ** (d - 1)) * len(s1 & s2) / d
    return (1 - p) * acc


def shape_features(scores: np.ndarray, prefix: str) -> dict:
    s = np.asarray(scores, dtype=float)
    s = np.nan_to_num(s)
    k = len(s)
    f = {}
    f[f"{prefix}_s1"] = s[0]
    f[f"{prefix}_mean"] = s.mean()
    f[f"{prefix}_margin"] = s[0] - s[1] if k > 1 else 0.0
    f[f"{prefix}_std"] = s.std()
    z = s - s.max()
    # softmax entropy over the top-k list (temperature 1 on the raw score scale)
    e = np.exp(z)
    pr = e / e.sum()
    f[f"{prefix}_entropy"] = float(-(pr * np.log(pr + 1e-12)).sum())
    # slope of score vs log-rank
    x = np.log(np.arange(1, k + 1))
    f[f"{prefix}_slope"] = float(np.polyfit(x, s, 1)[0]) if k > 2 else 0.0
    f[f"{prefix}_s1_over_mean"] = s[0] / (abs(s.mean()) + 1e-6)
    return f


class MockEncoder:
    """Random unit vectors in place of a sentence encoder (smoke tests)."""

    def encode(self, texts, **kw):
        rng = np.random.default_rng(abs(hash(texts[0])) % (2**32))
        v = rng.normal(size=(len(texts), 768)).astype(np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True)
