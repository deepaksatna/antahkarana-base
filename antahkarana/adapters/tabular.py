# Author - Deepak Soni
"""TabularAdapter — continual learning over YOUR tabular data (no backbone to bring; an MLP is built in).

Use it for intrusion detection, fraud, churn, sensor streams — anything tabular that arrives as a sequence of
tasks/regimes. You supply (X, y) per task; the Antaḥkaraṇa core handles no-forgetting, novelty/OOD, abstention.
"""
from __future__ import annotations
from collections import defaultdict
import torch
import torch.nn as nn
import torch.nn.functional as F
from ..backbone import BackboneAdapter


class _MLP(nn.Module):
    def __init__(self, in_dim, hidden, n_tasks, n_classes, shared_head):
        super().__init__()
        self.enc = nn.Sequential(nn.LayerNorm(in_dim), nn.Linear(in_dim, hidden), nn.GELU(),
                                 nn.Dropout(0.1), nn.Linear(hidden, hidden), nn.GELU())
        self.shared = shared_head
        self.heads = nn.ModuleList([nn.Linear(hidden, n_classes) for _ in range(1 if shared_head else n_tasks)])

    def forward(self, x, t):
        return self.heads[0 if self.shared else t](self.enc(x))


class TabularAdapter(BackboneAdapter):
    def __init__(self, input_dim, n_tasks, n_classes=2, hidden=256, shared_head=True, device="cpu"):
        self.net = _MLP(input_dim, hidden, n_tasks, n_classes, shared_head).to(device)
        self.dev = device; self.shared = shared_head

    def _h(self, t):
        return 0 if self.shared else t

    def named_trainable(self):
        return [(n, p) for n, p in self.net.named_parameters() if p.requires_grad]

    def train_step(self, batch):
        self.net.train(); g = defaultdict(lambda: ([], []))
        for x, y, t in batch:
            g[t][0].append(x); g[t][1].append(int(y))
        loss = None
        for t, (xs, ys) in g.items():
            X = torch.stack(xs).to(self.dev); Y = torch.tensor(ys).to(self.dev)
            l = F.cross_entropy(self.net(X, self._h(t)), Y)
            loss = l if loss is None else loss + l
        return loss

    @torch.no_grad()
    def eval_task(self, ev):
        self.net.eval(); X = ev["X"].to(self.dev); Y = ev["Y"].to(self.dev)
        return float((self.net(X, self._h(ev["task"])).argmax(1) == Y).float().mean())

    @torch.no_grad()
    def logits(self, inputs):
        return self.net(torch.stack(list(inputs)).to(self.dev), 0).tolist()

    @torch.no_grad()
    def predict_with_confidence(self, inputs):
        X = torch.stack(list(inputs)).to(self.dev); p = F.softmax(self.net(X, 0), 1); c, pr = p.max(1)
        return pr.tolist(), c.tolist()

    @torch.no_grad()
    def confidence_pairs(self, ev):
        X = ev["X"].to(self.dev); Y = ev["Y"].to(self.dev)
        p = F.softmax(self.net(X, self._h(ev["task"])), 1); c, pr = p.max(1)
        return [(float(int(a == b)), float(cc)) for a, b, cc in zip(pr, Y, c)]

    @staticmethod
    def make_stream(tasks):
        """tasks: list of (X_train, y_train, X_test, y_test) per task (arrays/tensors) → Antaḥkaraṇa stream."""
        stream = []
        for t, (Xtr, ytr, Xte, yte) in enumerate(tasks):
            Xtr = torch.as_tensor(Xtr, dtype=torch.float32); Xte = torch.as_tensor(Xte, dtype=torch.float32)
            ytr = torch.as_tensor(ytr).long(); yte = torch.as_tensor(yte).long()
            train = [(Xtr[i], int(ytr[i]), t) for i in range(len(ytr))]
            stream.append({"name": f"task{t}", "train": train,
                           "eval": {"task": t, "X": Xte, "Y": yte},
                           "inputs": [Xtr[i] for i in range(min(64, len(Xtr)))]})
        return stream
