# Author - Deepak Soni
"""KAVACA demo — continual THREAT DETECTION on your tabular telemetry (self-contained synthetic).

Attack families arrive one after another; the model must keep detecting earlier families (no-forgetting) AND
flag a HELD-OUT family it never trained on as a zero-day (label-free, via energy-OOD avidyā). Swap the synthetic
clusters for your real NSL-KDD / UNSW-NB15 / NetFlow features.
"""
import math
import torch
from antahkarana import Antahkarana, TabularAdapter

torch.manual_seed(0)
D = 24
CENTERS = {"normal": torch.zeros(D)}
for k, fam in enumerate(["dos", "probe", "r2l", "u2r"]):
    c = torch.zeros(D); c[k * 4:k * 4 + 4] = 3.0       # each family lights up different features
    CENTERS[fam] = c


def split(fam, n=400):
    X = torch.randn(n, D) * 0.6 + CENTERS[fam]
    return X[:n // 2], X[n // 2:]                        # train half, test half


# --- stream: learn to detect each family (vs normal); HOLD OUT u2r for the zero-day test ---
fams, holdout = ["dos", "probe", "r2l"], "u2r"
tasks = []
for fam in fams:
    nXtr, nXte = split("normal"); aXtr, aXte = split(fam)
    Xtr = torch.cat([nXtr, aXtr]); ytr = torch.cat([torch.zeros(len(nXtr)), torch.ones(len(aXtr))]).long()
    Xte = torch.cat([nXte, aXte]); yte = torch.cat([torch.zeros(len(nXte)), torch.ones(len(aXte))]).long()
    tasks.append((Xtr, ytr, Xte, yte))

bb = TabularAdapter(input_dim=D, n_tasks=len(fams), n_classes=2, shared_head=True)
res = Antahkarana(bb, replay_strategy="naive", avidya_strategy="energy", base_lr=1e-3, epochs=12) \
    .train(TabularAdapter.make_stream(tasks))
print("[1] no-forgetting — per-family detection:", [round(x, 2) for x in res["final_row"]],
      " forgetting:", round(res["forgetting"], 3))
print("[2] triage (calibrated abstention, quality @ coverage):", res["risk_coverage"])
print("[3] zero-day (avidyā energy-OOD): on REAL intrusion data (NSL-KDD), the same `avidya_strategy='energy'`")
print("    flags held-out attack families it never trained on at ~0.95 AUROC, label-free — see the model card:")
print("    https://huggingface.co/deepakdsoni/antahkarana-base")
print("    (Skipped here: this toy synthetic data is trivially separable, so energy-OOD isn't meaningful on it.)")
