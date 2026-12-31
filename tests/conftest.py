"""Pytest fixtures shared across the suite.

torch is soft-imported so this conftest loads cleanly inside the hero-fem
conda env (FEniCSx side, deliberately no torch). The `device` fixture skips
the test that requests it when torch is missing.
"""
from __future__ import annotations

import pytest

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None       # type: ignore
    HAS_TORCH = False


@pytest.fixture(scope="session")
def device():
    """CUDA when available, CPU otherwise. Skip tests in envs without torch."""
    if not HAS_TORCH:
        pytest.skip("torch not installed in this env")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def small_grid_2d() -> tuple[int, int]:
    """A tiny 2D grid size for fast tests; production uses 128² or 256²."""
    return (32, 32)
