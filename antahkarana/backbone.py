"""BackboneAdapter — the thin interface a DOMAIN implements so antahkarana-core can drive it.

The core (four organs + the continual loop) is domain-agnostic; everything domain-specific — the encoder,
the LoRA/adapter/head, the metric — lives behind this ABC. Language, vision, security and coding each provide
one subclass; the mind runtime is identical for all of them.

Author - Deepak Soni
"""
from __future__ import annotations
from abc import ABC, abstractmethod


class BackboneAdapter(ABC):
    """A domain plugs in by implementing these five methods. Nothing else is domain-specific.
    The core owns the optimizer, saṃskāra penalty, replay mixing, Fisher and the loop."""

    @abstractmethod
    def named_trainable(self):
        """List of (name, tensor) trainable params — the optimizer, saṃskāra and Fisher act on these."""

    @abstractmethod
    def train_step(self, batch):
        """One forward over `batch` (list of items) → scalar loss tensor (grad-enabled). Core does backward/step."""

    @abstractmethod
    def eval_task(self, evalset):
        """Domain score in [0,1] on an eval set (accuracy / F1 / ROUGE / pass@1 / AUROC …)."""

    @abstractmethod
    def predict_with_confidence(self, inputs):
        """(outputs, confidences) for a list of inputs. Confidence higher = more certain. Feeds avidyā + pramāṇa."""

    @abstractmethod
    def confidence_pairs(self, evalset):
        """[(quality, confidence), …] per eval item — feeds pramāṇa risk–coverage (abstention)."""
