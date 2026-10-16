"""NLI cross-encoder and discrete semantic entropy."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from .answers import normalize_answer


class NLI:
    def __init__(self, name: str, device: str, batch_size: int):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()
        if device == "cuda":
            self.model = self.model.half()
        self.device, self.bs = device, batch_size
        labels = {v.lower(): k for k, v in self.model.config.id2label.items()}
        self.i_ent = labels["entailment"]
        self.i_con = labels["contradiction"]
        self.torch = torch
        self.probs(["warm-up premise text."] * 8, ["warm-up hypothesis."] * 8)  # untimed warm-up

    def probs(self, premises, hypotheses):
        out = []
        with self.torch.no_grad():
            for i in range(0, len(premises), self.bs):
                enc = self.tok(
                    premises[i : i + self.bs],
                    hypotheses[i : i + self.bs],
                    truncation=True,
                    max_length=512,
                    padding=True,
                    return_tensors="pt",
                ).to(self.device)
                logits = self.model(**enc).logits.float()
                out.append(self.torch.softmax(logits, -1).cpu().numpy())
        return np.vstack(out) if out else np.zeros((0, 3))


def semantic_entropy(samples: list[str], entails) -> tuple[float, int]:
    """Discrete semantic entropy: cluster samples by bidirectional entailment
    (Kuhn et al. 2023), entropy of cluster frequencies."""
    uniq = []
    for s in samples:
        ns = normalize_answer(s)
        if ns not in uniq:
            uniq.append(ns)
    clusters = []  # list of lists of normalised strings
    for s in uniq:
        placed = False
        for cl in clusters:
            rep = cl[0]
            if entails(rep, s) and entails(s, rep):
                cl.append(s)
                placed = True
                break
        if not placed:
            clusters.append([s])
    s2c = {s: ci for ci, cl in enumerate(clusters) for s in cl}
    counts = Counter(s2c[normalize_answer(s)] for s in samples)
    n = sum(counts.values())
    H = -sum((c / n) * math.log(c / n) for c in counts.values())
    return H, len(clusters)
