# Author - Deepak Soni
"""CustomAdapter — copy this to plug ANY backbone / modality (audio, graph, multi-modal, robotics…) into the
Antaḥkaraṇa core. Implement these 5 methods over your own encoder; the continual-learning mind is unchanged.
"""
from __future__ import annotations
from ..backbone import BackboneAdapter


class CustomAdapter(BackboneAdapter):
    def __init__(self, your_model):
        self.model = your_model            # your encoder/backbone (frozen base + small trainable part)

    def named_trainable(self):
        """Return [(name, tensor)] of the params that should train (e.g. a LoRA/adapter/head)."""
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def train_step(self, batch):
        """One forward over `batch` (a list of your items) → a scalar loss tensor. The core does backward/step,
        adds the saṃskāra penalty, mixes in replay, and sub-batches for you."""
        raise NotImplementedError

    def eval_task(self, ev):
        """A score in [0,1] on one task's eval set (accuracy / F1 / your metric)."""
        raise NotImplementedError

    def predict_with_confidence(self, inputs):
        """(outputs, confidences) for a list of inputs — feeds novelty (avidyā) and abstention (pramāṇa)."""
        raise NotImplementedError

    def confidence_pairs(self, ev):
        """[(quality, confidence), …] per eval item — feeds the calibrated risk–coverage triage."""
        raise NotImplementedError

    # optional: def logits(self, inputs): ...   # unlocks energy-OOD novelty (stronger zero-day detection)

    @staticmethod
    def make_stream(tasks):
        """Turn YOUR data into the core stream format:
            [{ "name": str, "train": [items…], "eval": <whatever eval_task expects>, "inputs": [items…] }, …]
        """
        raise NotImplementedError
