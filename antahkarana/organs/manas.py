"""manas — the intake organ: avidyā novelty (label-free), PLUGGABLE implementation.

Philosophy is the interface (novelty of input under the current model); the implementation is swappable and
benchmarked against SOTA:
  • "msp"    — v0: max-softmax / mean-confidence response (simple, validated).
  • "energy" — SOTA: energy-based OOD score, E(x) = −logsumexp(logits); ID low, OOD high
               (Liu et al., NeurIPS 2020). Stronger OOD/zero-day separability; powers the security domain.
A backbone exposing logits(inputs) unlocks "energy"; otherwise it falls back to "msp".

Author - Deepak Soni
"""
from __future__ import annotations
import math


def _energy(logits_row):
    """Energy score E(x) = −logsumexp(logits). Higher = more novel/OOD."""
    row = [float(x) for x in logits_row]
    m = max(row)
    lse = m + math.log(sum(math.exp(x - m) for x in row))
    return -lse


def avidya(backbone, inputs, n=20, strategy="msp"):
    """Novelty of `inputs` under the current model. Higher = more novel. strategy ∈ {msp, energy}."""
    sample = list(inputs)[:n]
    if not sample:
        return 1.0
    if strategy == "energy" and hasattr(backbone, "logits"):
        rows = backbone.logits(sample)
        es = [_energy(r) for r in rows]
        return sum(es) / len(es)
    # v0 fallback: max-softmax / mean-confidence response
    _, confs = backbone.predict_with_confidence(sample)
    confs = [float(c) for c in confs]
    return -sum(confs) / len(confs)
