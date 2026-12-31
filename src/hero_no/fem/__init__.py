"""FEniCSx single-physics PDE solvers (W3+).

This subpackage requires `dolfinx >= 0.8` (the `hero-fem` conda env). Win-side
`hero-ml` deliberately does NOT install dolfinx (PETSc/MPI ABI conflicts with
PyTorch), so importing these modules from Win-side will raise ImportError.

Tests for this subpackage are marked `@pytest.mark.fem` and are skipped
when dolfinx is unavailable. Run them inside the hero-fem env:

    mamba run -n hero-fem pytest tests/test_fem_*.py
"""
from __future__ import annotations

try:
    import dolfinx as _dolfinx       # noqa: F401
    HAS_DOLFINX = True
    DOLFINX_VERSION = _dolfinx.__version__
except ImportError:
    HAS_DOLFINX = False
    DOLFINX_VERSION = None


def require_dolfinx() -> None:
    """Raise ImportError with a helpful message if dolfinx isn't installed."""
    if not HAS_DOLFINX:
        raise ImportError(
            "dolfinx is not installed. The FEM subpackage runs in the "
            "`hero-fem` conda env. Activate it with `mamba activate hero-fem` "
            "or use `mamba run -n hero-fem ...`."
        )
