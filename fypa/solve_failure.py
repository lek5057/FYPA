"""A solve that failed after the design loaded (Qt-free).

When the solve runs out of memory the viewer is handed the copper-only view
instead of results, with these metadata keys set so every part of the viewer
(status line, Messages tab, result tabs, solve cache) can say why.
"""

from __future__ import annotations

# Metadata keys: ``SOLVE_FAILED`` is True on a copper view returned in place
# of results; ``SOLVE_ERROR`` is the message shown to the user.
SOLVE_FAILED = "solve_failed"
SOLVE_ERROR = "solve_error"


def out_of_memory_message(exc: BaseException) -> str:
    """The user-facing message for a :class:`MemoryError` from the solve.

    :class:`pdnsolver.solver.SolverOutOfMemory` already carries a full
    message; any other ``MemoryError`` (assembling the matrix, packaging the
    result) gets a general one."""
    from pdnsolver.solver import SolverOutOfMemory

    if isinstance(exc, SolverOutOfMemory) and str(exc):
        return str(exc)
    detail = str(exc).strip()
    return ("The solve ran out of memory"
            + (f" ({detail})" if detail else "")
            + ". Close other programs, coarsen the mesh (a lower Mesh minimum "
              "angle or a larger Mesh maximum edge size in Settings), or "
              "switch off rails you don't need, then solve again.")


def solve_failed(metadata) -> bool:
    """True when ``metadata`` is a copper view returned by a failed solve."""
    return bool((metadata or {}).get(SOLVE_FAILED))


def solve_error(metadata) -> str:
    """The failed solve's message, or ``""``."""
    return str((metadata or {}).get(SOLVE_ERROR) or "")
