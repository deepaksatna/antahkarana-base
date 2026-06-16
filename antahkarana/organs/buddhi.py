"""buddhi — the discrimination organ: guṇa (adaptive plasticity), pramāṇa (abstention), viveka (selection).

guṇa reads the avidyā novelty and self-regulates learning rate + consolidation strength RELATIVE to a running
baseline (validated in v3.0). pramāṇa = calibrated abstention via risk–coverage. viveka selects which examples
to act on (the v3.1 lesson: middle-band, not the unlearnable bottom).

Author - Deepak Soni
"""
from __future__ import annotations
from ..eval import risk_coverage


class GunaController:
    """sattva / rajas / tamas plasticity, judged relative to the model's own running novelty baseline.
    Skill 0 is maximally novel → rajas (learning begins active)."""
    # lr_mult scales the domain base_lr (domain-agnostic); lam is the saṃskāra restraint
    RAJAS = dict(state="rajas", lr_mult=1.5, lam=25.0)
    SATTVA = dict(state="sattva", lr_mult=1.0, lam=50.0)
    TAMAS = dict(state="tamas", lr_mult=0.6, lam=100.0)

    def __init__(self, hi=1.10, lo=0.90):
        self.hist, self.hi, self.lo = [], hi, lo

    def decide(self, nu):
        if not self.hist:
            self.hist.append(nu)
            return dict(self.RAJAS)
        base = sum(self.hist) / len(self.hist)
        self.hist.append(nu)
        if nu > self.hi * base:
            return dict(self.RAJAS)
        if nu < self.lo * base:
            return dict(self.TAMAS)
        return dict(self.SATTVA)


def pramana_abstain(pairs, covs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    """pairs=[(quality, confidence)] → risk–coverage. Calibrated ⇒ quality rises as coverage drops."""
    return risk_coverage(pairs, covs)


def viveka_select(order_by_conf, n_items, mode="middle"):
    """order_by_conf = item indices sorted ASCENDING by confidence.
    mode: 'middle' = zone of proximal development (validated as the non-harmful choice in v3.1);
          'weakest' = lowest-conf third (v3.1 NEGATIVE — kept for ablation)."""
    n = n_items
    if mode == "weakest":
        return order_by_conf[:max(4, n // 3)]
    if mode == "middle":
        return order_by_conf[n // 3:2 * n // 3] or order_by_conf[:max(4, n // 3)]
    return list(order_by_conf)
