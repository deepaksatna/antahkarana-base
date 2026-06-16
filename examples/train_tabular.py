# Author - Deepak Soni
"""Train Antaḥkaraṇa on YOUR tabular data — a runnable demo (CPU, synthetic drift stream).

Three tasks arrive one after another with a shifting feature distribution (concept drift). A naive model forgets
task 0 after learning task 2; the Antaḥkaraṇa core keeps it. Swap `tasks` for your own (X,y) splits.
"""
import torch
from antahkarana import Antahkarana, TabularAdapter


def synth(shift, n=600, d=20):
    X = torch.randn(n, d); X[:, 0] += shift
    y = (X[:, 0] + 0.5 * X[:, 1] > shift).long()
    return X, y


# --- YOUR DATA: a list of tasks, each (X_train, y_train, X_test, y_test) ---
tasks = []
for s in [0.0, 4.0, -4.0]:
    Xtr, ytr = synth(s); Xte, yte = synth(s)
    tasks.append((Xtr, ytr, Xte, yte))

bb = TabularAdapter(input_dim=20, n_tasks=3, n_classes=2)
stream = TabularAdapter.make_stream(tasks)

print("== naive (no faculties) ==")
naive = Antahkarana(bb, samskara=False, replay=False, sleep=False, base_lr=1e-3, epochs=12)
rn = naive.train(stream)
print("  per-task acc:", [round(x, 3) for x in rn["final_row"]], " forgetting:", rn["forgetting"])

bb2 = TabularAdapter(input_dim=20, n_tasks=3, n_classes=2)
print("== Antaḥkaraṇa core (all faculties) ==")
mind = Antahkarana(bb2, replay_strategy="naive", avidya_strategy="energy", base_lr=1e-3, epochs=12)
rc = mind.train(stream)
print("  per-task acc:", [round(x, 3) for x in rc["final_row"]], " forgetting:", rc["forgetting"])
print("  abstention (quality @ coverage):", rc["risk_coverage"])
