"""Information-gain question policy.

Given the current ranking, a yes/no question about attribute value v splits the candidate probability mass
p(v) vs 1-p(v); its expected information gain is the binary entropy H_b(p(v)) in bits (1.0 when p=0.5).
A question is asked only if the best EIG exceeds theta, so a confident ranking is not interrupted."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


def binary_entropy(p: float) -> float:
    if p <= 0.0 or p >= 1.0:
        return 0.0
    return -(p * math.log2(p) + (1 - p) * math.log2(1 - p))


@dataclass
class Question:
    kind: str          # "attribute" | "scope"
    attr: str
    value: str
    text: str
    eig: float = 0.0


def best_attribute_question(scores: np.ndarray, item_keys: list[list[str]], known: set[str], asked: set[str],
                            top: int = 50, temperature: float = 0.15, min_mass_items: int = 2):
    """scores: scores of the top candidates (descending). item_keys[i]: keys 'attr::value' of candidate i."""
    n = min(top, len(scores))
    if n < 5:
        return None
    s = np.asarray(scores[:n], dtype=float)
    p = np.exp((s - s.max()) / max(temperature, 1e-6))
    p /= p.sum()
    mass, cnt = {}, {}
    for i in range(n):
        for k in set(item_keys[i]):
            mass[k] = mass.get(k, 0.0) + p[i]
            cnt[k] = cnt.get(k, 0) + 1
    best = None
    for k, m in mass.items():
        if k in known or k in asked or cnt[k] < min_mass_items or k.startswith("genre::"):
            continue
        e = binary_entropy(m)
        if best is None or e > best[0]:
            best = (e, k)
    if best is None:
        return None
    e, k = best
    attr, value = k.split("::", 1)
    text = (f"Would you like books by {value.title()}?" if attr == "author"
            else f"Do you want something related to '{value}'?")
    return Question("attribute", attr, value, text, e)
