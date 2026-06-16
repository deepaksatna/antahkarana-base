"""citta — the memory organ: saṃskāra (consolidation), smṛti (store + replay), nidrā (sleep).

Backbone-agnostic: saṃskāra operates on any list of (name, trainable-tensor); smṛti is a plain store; nidrā
drives replay through a domain-supplied train callback. Ported faithfully from the validated SamskaraLoRA +
vijñāna-smṛti replay + nidrā sleep in phase8 benchmark_llm / benchmark_unified.

Author - Deepak Soni
"""
from __future__ import annotations
import random
import torch


class Samskara:
    """Fisher-weighted consolidation (anti-forgetting). penalty() anchors params to the consolidated θ*,
    weighted by accumulated importance Ω; consolidate() folds new Fisher in with decay."""

    def __init__(self, named_params, decay=0.7, lam=50.0):
        self.decay, self.lam = decay, lam
        self.named = [(n, p) for n, p in named_params if p.requires_grad]
        self.omega = {n: torch.zeros_like(p) for n, p in self.named}
        self.star = {n: p.detach().clone() for n, p in self.named}

    def penalty(self):
        dev = self.named[0][1].device
        loss = torch.zeros((), device=dev, dtype=torch.float32)
        for n, p in self.named:
            loss = loss + (self.omega[n] * (p.float() - self.star[n].float()) ** 2).sum()
        return self.lam * loss

    @torch.no_grad()
    def consolidate(self, fisher):
        for n, p in self.named:
            self.omega[n] = (1 - self.decay) * self.omega[n] + self.decay * fisher[n]
            self.star[n] = p.detach().clone()


class Smriti:
    """External append-only memory (vijñāna-smṛti). add/sample for replay; curate() = śuddhi purification."""

    def __init__(self, capacity=None):
        self.items = []
        self.capacity = capacity

    def add(self, new):
        self.items += list(new)
        if self.capacity and len(self.items) > self.capacity:
            self.items = self.items[-self.capacity:]

    def sample(self, n, rng=random):
        return rng.sample(self.items, min(n, len(self.items))) if self.items else []

    def curate(self, key, keep_frac):
        """śuddhi: keep the top keep_frac by `key` (drop low-trust/poisoned exemplars)."""
        if not self.items:
            return
        self.items = sorted(self.items, key=key, reverse=True)[:max(1, int(len(self.items) * keep_frac))]

    def __len__(self):
        return len(self.items)


def nidra_sleep(train_fn, smriti, samskara, passes=2, k=64, rng=random):
    """Sleep: replay sampled smṛti through the domain train callback to re-consolidate → recover old skills.
    train_fn(batch, samskara) runs one focused replay-only practice pass."""
    for _ in range(passes):
        if len(smriti) == 0:
            return
        train_fn(smriti.sample(k, rng), samskara)
