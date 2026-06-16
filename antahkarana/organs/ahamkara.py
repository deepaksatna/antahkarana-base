"""ahaṃkāra — the identity / self-boundary organ.

Label-free task-boundary detection from the avidyā novelty signal (validated in E2: entropy ~0.20 on new vs
~0.002 on seen). In the security domain this organ also carries provenance (self vs non-self) and the
svadharma identity anchor; those are domain-supplied extensions of the same boundary abstraction.

Author - Deepak Soni
"""
from __future__ import annotations


def boundary(nu, baseline, factor=1.10):
    """A new task/regime is flagged when novelty ν spikes above the running baseline (label-free).
    With no baseline yet (first task) → True (everything is new at the start)."""
    if not baseline:
        return True
    return nu > factor * baseline
