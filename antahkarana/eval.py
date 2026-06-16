"""Domain-agnostic evaluation primitives used by every domain's gates.

forgetting        — continual-learning forgetting from a task×task score matrix
risk_coverage     — pramāṇa abstention: quality when answering only the most-confident fraction
novelty_auroc     — avidyā separability: do novel-task scores rank above seen-task scores?

Author - Deepak Soni
"""
from __future__ import annotations


def forgetting(matrix):
    """matrix[i][j] = score of task j right after learning task i.
    forgetting = mean over tasks learned before the last of (score-when-learned − final score). Lower = better."""
    T = len(matrix)
    if T < 2:
        return 0.0
    return round(sum(matrix[j][j] - matrix[T - 1][j] for j in range(T - 1)) / (T - 1), 4)


def risk_coverage(pairs, covs=(1.0, 0.9, 0.8, 0.7, 0.5)):
    """pairs = [(quality, confidence), …]. Answer only the top-c by confidence; calibrated ⇒ quality rises as c drops."""
    pairs = sorted(pairs, key=lambda x: -x[1])
    res = {}
    for c in covs:
        k = max(1, int(len(pairs) * c))
        res[str(c)] = round(sum(s for s, _ in pairs[:k]) / k, 4)
    return res


def novelty_auroc(novel_scores, seen_scores):
    """AUROC that avidyā novelty ranks NOVEL-task items above SEEN-task items (label-free OOD separability)."""
    pos, neg = list(novel_scores), list(seen_scores)
    if not pos or not neg:
        return 0.0
    wins = sum(1 for a in pos for b in neg if a > b) + 0.5 * sum(1 for a in pos for b in neg if a == b)
    return round(wins / (len(pos) * len(neg)), 4)
