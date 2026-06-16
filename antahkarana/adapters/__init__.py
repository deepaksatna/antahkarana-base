# Author - Deepak Soni
"""Ready-made backbone adapters. Pick one (or copy template.CustomAdapter) and hand the core your data."""
from .tabular import TabularAdapter        # noqa: F401
from .template import CustomAdapter         # noqa: F401


def __getattr__(name):
    # lazy: TextAdapter pulls transformers/peft only when actually requested (pip install antahkarana[text])
    if name == "TextAdapter":
        from .text import TextAdapter
        return TextAdapter
    raise AttributeError(name)
