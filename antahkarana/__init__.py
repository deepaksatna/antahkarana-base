# Author - Deepak Soni
"""antahkarana — a trainable continual-learning *architecture* you train on YOUR data.

Pick a ready-made adapter (or write a 5-method `CustomAdapter`), turn your data into a stream of tasks, and
train a model that learns continually **without forgetting**, detects **novelty / zero-days**, **abstains** when
unsure, and **consolidates in sleep**. Four organs (manas / buddhi / ahaṃkāra / citta) — the mind is the same
for every domain; only your thin adapter changes.

    from antahkarana import Antahkarana, TabularAdapter
    bb     = TabularAdapter(input_dim=20, n_tasks=3)      # built-in MLP — bring only your data
    stream = TabularAdapter.make_stream(your_tasks)        # your (X,y) per task
    mind   = Antahkarana(bb, replay_strategy="der", avidya_strategy="energy")
    mind.train(stream)                                     # continual learning on your data
"""
from .core import Antahkarana
from .backbone import BackboneAdapter
from .adapters import TabularAdapter, CustomAdapter   # TextAdapter is lazy via adapters.__getattr__

__version__ = "0.2.0"
__all__ = ["Antahkarana", "BackboneAdapter", "TabularAdapter", "CustomAdapter"]


def __getattr__(name):
    if name == "TextAdapter":
        from .adapters import TextAdapter
        return TextAdapter
    raise AttributeError(name)
