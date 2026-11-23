"""Shared test setup: make the package importable from the source tree and keep CPU runs small."""
import os
import sys

import pytest

sys.dont_write_bytecode = True
os.environ.setdefault("NUMPY_MADVISE_HUGEPAGE", "0")
HERE = os.path.dirname(os.path.abspath(__file__))
RELEASE = os.path.dirname(HERE)
sys.path.insert(0, RELEASE)


@pytest.fixture(autouse=True)
def _threads():
    import torch
    torch.set_num_threads(2)
