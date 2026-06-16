"""core.py — the Antahkarana runtime: orchestrates manas/buddhi/ahaṃkāra/citta over a BackboneAdapter.

The loop is identical for every domain (language/vision/security/coding); only the adapter changes. This is
the v3.0 unified-mind procedure factored out of benchmark_unified_llm so any backbone reuses it.

  for each task:
    manas.avidyā(task)               → novelty ν
    buddhi.guṇa(ν)                   → plasticity (lr, λ)  [rajas/sattva/tamas, relative baseline]
    train with citta replay + saṃskāra penalty
    citta.consolidate (Fisher) ; citta.smṛti.add
    ahaṃkāra.boundary(ν)             → label-free boundary flag
    citta.nidrā (sleep) when due     → recover old tasks
    eval with buddhi.pramāṇa (risk–coverage abstention)

Author - Deepak Soni
"""
from __future__ import annotations
import gc
import random
import torch
from .organs.manas import avidya
from .organs.buddhi import GunaController
from .organs.ahamkara import boundary
from .organs.citta import Samskara, Smriti, nidra_sleep
from .eval import forgetting, risk_coverage


def _batches(items, bs):
    for i in range(0, len(items), bs):
        yield items[i:i + bs]


def _gc():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class Antahkarana:
    def __init__(self, backbone, epochs=2, bs=8, samskara=True, replay=True, sleep=True,
                 mem_frac=0.34, base_lr=1e-4, sleep_lr=None, replay_strategy="naive", der_alpha=0.5,
                 avidya_strategy="msp", verbose=False):
        self.bb = backbone
        self.verbose = verbose
        self.epochs, self.bs = epochs, bs
        self.use_replay, self.use_sleep = replay, sleep
        self.mem_frac = mem_frac
        self.base_lr = base_lr
        self.sleep_lr = sleep_lr if sleep_lr is not None else base_lr * 0.8
        self.replay_strategy, self.der_alpha = replay_strategy, der_alpha
        self.avidya_strategy = avidya_strategy
        self.guna = GunaController()
        self.smriti = Smriti()
        self.samskara = Samskara(self.bb.named_trainable(), 0.7, 50.0) if samskara else None

    def train(self, stream, **kw):
        """Train continually on YOUR data. Alias for run(). Returns a dict with the task×task accuracy
        matrix, final_row, final_avg, **forgetting**, **risk_coverage** (abstention), recovery (sleep), trajectory."""
        return self.run(stream, **kw)

    # ---- training (core owns optimizer + saṃskāra + replay) ----
    def _opt(self, lr):
        return torch.optim.AdamW([p for _, p in self.bb.named_trainable()], lr=lr)

    def _train(self, items, lr, lam):
        opt = self._opt(lr)
        if self.samskara is not None:
            self.samskara.lam = lam
        step = 0
        for _ in range(self.epochs):
            for batch in _batches(items, self.bs):
                cur = list(batch); der_items = []
                if self.use_replay and len(self.smriti):
                    samp = self.smriti.sample(min(len(batch), self.bs))
                    if self.replay_strategy == "der":
                        der_items = samp                       # DER++: distilled separately, not CE-mixed
                    else:
                        cur = cur + samp                       # naive replay: just CE-mix
                loss = self.bb.train_step(cur)
                if self.samskara is not None:
                    loss = loss + self.samskara.penalty()
                if der_items:
                    loss = loss + self.bb.der_loss(der_items, self.der_alpha)
                loss.backward(); opt.step(); opt.zero_grad()
                del loss
                step += 1
                if step % 16 == 0:
                    _gc()
        del opt
        _gc()

    def _fisher(self, items, n=24):
        nt = self.bb.named_trainable()
        f = {k: torch.zeros_like(p) for k, p in nt}
        cnt = 0
        for batch in _batches(items[:n], 2):
            for _, p in nt:
                p.grad = None
            self.bb.train_step(batch).backward()
            for k, p in nt:
                if p.grad is not None:
                    f[k] += p.grad.detach() ** 2
            cnt += 1
        return {k: v / max(1, cnt) for k, v in f.items()}

    def _sleep_step(self, batch, _samskara):
        # sub-batch the replay sample (like _train) — forwarding the whole sample at once OOMs the backbone
        opt = self._opt(self.sleep_lr)
        for sub in _batches(batch, self.bs):
            loss = self.bb.train_step(sub)                     # backbone normalizes item format (lang slices, vision keeps task)
            if self.samskara is not None:
                loss = loss + self.samskara.penalty()
            loss.backward(); opt.step(); opt.zero_grad()
            del loss
        del opt
        _gc()

    def _eval_all(self, stream, up_to=None):
        """Evaluate tasks (only the first `up_to` = learned; the rest are 0 and unused for forgetting),
        freeing CUDA memory between generations — bounds OOM growth in the long-lived runtime."""
        n = len(stream)
        up_to = n if up_to is None else up_to
        out = []
        for j in range(n):
            out.append(self.bb.eval_task(stream[j]["eval"]) if j < up_to else 0.0)
            _gc()
        return out

    # ---- the continual loop ----
    def run(self, stream, sleep_passes=2):
        T = len(stream)
        M = [[0.0] * T for _ in range(T)]
        traj, recovery = [], None
        for i, task in enumerate(stream):
            nu = avidya(self.bb, task["inputs"], strategy=self.avidya_strategy)
            base = (sum(t["nu"] for t in traj) / len(traj)) if traj else 0.0
            plan = self.guna.decide(nu)
            self._train(task["train"], self.base_lr * plan["lr_mult"], plan["lam"])
            if self.samskara is not None:
                self.samskara.consolidate(self._fisher(task["train"]))
                for _, p in self.bb.named_trainable():
                    p.grad = None
                _gc()
            src = task.get("mem") or task["train"]
            n_mem = max(1, int(len(src) * self.mem_frac))
            mem = random.sample(list(src), min(n_mem, len(src)))   # RANDOM sample (order-agnostic; not train[:frac])
            if self.replay_strategy == "der" and hasattr(self.bb, "capture"):
                mem = self.bb.capture(mem)                     # DER++: store dark knowledge with each exemplar
            self.smriti.add(mem)
            is_b = boundary(nu, base)
            if self.use_sleep and i == T - 1 and len(self.smriti):
                pre = self._eval_all(stream)
                nidra_sleep(self._sleep_step, self.smriti, self.samskara, passes=sleep_passes)
                post = self._eval_all(stream)
                recovery = {"task0_delta": round(post[0] - pre[0], 4),
                            "avg_pre": round(sum(pre) / T, 4), "avg_post": round(sum(post) / T, 4)}
                M[i] = post
            else:
                M[i] = self._eval_all(stream, up_to=i + 1)
            traj.append({"task": task.get("name", str(i)), "nu": round(nu, 4),
                         "guna": plan["state"], "boundary": bool(is_b)})
            _gc()
            if self.verbose and torch.cuda.is_available():
                print(f"  [core] after task {i} ({task.get('name')}): "
                      f"alloc={torch.cuda.memory_allocated()/1e9:.1f}GB "
                      f"reserved={torch.cuda.memory_reserved()/1e9:.1f}GB smriti={len(self.smriti)}", flush=True)
        pairs = []
        for j in range(T):
            pairs += self.bb.confidence_pairs(stream[j]["eval"]); _gc()
        return {"matrix": M, "final_row": M[T - 1], "final_avg": round(sum(M[T - 1]) / T, 4),
                "forgetting": forgetting(M), "risk_coverage": risk_coverage(pairs),
                "recovery": recovery, "trajectory": traj}
