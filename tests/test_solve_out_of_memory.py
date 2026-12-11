"""A solve that runs out of memory fails, and the viewer gets the copper view.

The 30-degree board log: PARDISO returned garbage (residual 9.8e26), SuperLU
raised MemoryError, and the solver handed back PARDISO's answer as
"direct-best-effort" - voltages that looked like results but were not. Now
the solve fails with :class:`SolverOutOfMemory` and the solve worker returns
the copper-only view marked ``solve_failed`` with the message.
"""
from __future__ import annotations

import logging
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse

from fypa.design_issues import ERROR, collect_design_issues
from fypa.solve_failure import (
    SOLVE_ERROR, SOLVE_FAILED, out_of_memory_message, solve_error,
    solve_failed,
)
from pdnsolver import solver as S


def _system(n=6):
    L = (scipy.sparse.random(n, n, density=0.5, random_state=3, format="csc")
         + 4.0 * scipy.sparse.eye(n, format="csc"))
    return L.tocsc(), np.arange(1.0, n + 1.0)


class _PardisoError(Exception):
    """Stands in for pypardiso's PyPardisoError (same name, ``.value``)."""

    def __init__(self, value):
        self.value = value


_PardisoError.__name__ = "PyPardisoError"


def _garbage(A, b):
    return np.full(np.shape(b), 1.0e3)


def _no_memory(*a, **k):
    raise MemoryError("Not enough memory to perform factorization.")


# --- solver ------------------------------------------------------------------

def test_out_of_memory_fails_instead_of_best_effort(monkeypatch):
    """PARDISO garbage + SuperLU out of memory: raise, don't return PARDISO's
    answer."""
    monkeypatch.setattr(S, "_HAVE_PARDISO", True)
    monkeypatch.setattr(S, "_configure_mkl_threads", lambda: None)
    monkeypatch.setattr(S, "_pardiso_solve_sym", _garbage)
    monkeypatch.setattr(S, "_pardiso_solve_unsym", _garbage)
    monkeypatch.setattr(S.scipy.sparse.linalg, "splu", _no_memory)
    monkeypatch.setattr(S, "_memory_status", lambda: (1 << 30, 64 << 30))
    L, r = _system()
    with pytest.raises(S.SolverOutOfMemory) as info:
        S._solve_robust(L, r, symmetric=True)
    msg = str(info.value)
    assert isinstance(info.value, MemoryError)
    assert "superlu could not get enough memory" in msg
    assert "pardiso-sym, pardiso gave no usable answer" in msg
    assert "6 unknowns" in msg


def test_superlu_memory_error_with_memory_free_is_its_size_limit(
        monkeypatch):
    """The 11M-unknown board: SuperLU said "not enough memory" while the
    machine was barely used. Say it is SuperLU's size limit, not RAM."""
    monkeypatch.setattr(S, "_HAVE_PARDISO", True)
    monkeypatch.setattr(S, "_configure_mkl_threads", lambda: None)
    monkeypatch.setattr(S, "_pardiso_solve_sym", _garbage)
    monkeypatch.setattr(S, "_pardiso_solve_unsym", _garbage)
    monkeypatch.setattr(S.scipy.sparse.linalg, "splu", _no_memory)
    monkeypatch.setattr(S, "_memory_status", lambda: (100 << 30, 128 << 30))
    L, r = _system()
    with pytest.raises(S.SolverOutOfMemory) as info:
        S._solve_robust(L, r, symmetric=True)
    msg = str(info.value)
    assert "but 100 of 128 GB was still free" in msg
    assert "too large for SuperLU" in msg
    assert "more memory would not help" in msg
    assert "Close other programs" not in msg
    assert "pardiso-sym, pardiso gave no usable answer" in msg


def test_unknown_memory_status_keeps_the_out_of_memory_text():
    msg = S._out_of_memory_text(10, 20, ["superlu"], [], 0.0, 1.0, None)
    assert "ran out of memory" in msg and "Close other programs" in msg


def test_memory_status_reads_this_machine():
    status = S._memory_status()
    assert status is not None
    available, total = status
    assert 0 < available <= total


def test_out_of_memory_without_pardiso(monkeypatch):
    monkeypatch.setattr(S, "_HAVE_PARDISO", False)
    monkeypatch.setattr(S, "_memory_status", lambda: None)
    monkeypatch.setattr(S.scipy.sparse.linalg, "splu", _no_memory)
    L, r = _system()
    with pytest.raises(S.SolverOutOfMemory, match="superlu could not get"):
        S._solve_robust(L, r, symmetric=True)


def test_pardiso_out_of_memory_still_falls_back_to_superlu(monkeypatch):
    """Running out of memory only fails the solve when no method succeeds."""
    def pardiso_oom(A, b):
        raise _PardisoError(-2)
    monkeypatch.setattr(S, "_HAVE_PARDISO", True)
    monkeypatch.setattr(S, "_configure_mkl_threads", lambda: None)
    monkeypatch.setattr(S, "_pardiso_solve_sym", pardiso_oom)
    monkeypatch.setattr(S, "_pardiso_solve_unsym", pardiso_oom)
    L, r = _system()
    v, method, _, res = S._solve_robust(L, r, symmetric=True)
    assert method == "superlu"
    assert np.allclose(L @ v, r)


def test_near_singular_without_out_of_memory_keeps_best_effort(monkeypatch):
    """No memory error: the old board-sized behaviour is unchanged."""
    class Bad:
        def solve(self, b, trans="N"):
            return np.full(np.shape(b), 1.0e3)
    monkeypatch.setattr(S, "_HAVE_PARDISO", False)
    monkeypatch.setattr(S.scipy.sparse.linalg, "splu", lambda A: Bad())
    monkeypatch.setattr(S, "_MINRES_MAX_DOF", 1)
    L, r = _system()
    _, method, _, _ = S._solve_robust(L, r, symmetric=True)
    assert method == "direct-best-effort"


def test_is_out_of_memory():
    assert S._is_out_of_memory(MemoryError())
    assert S._is_out_of_memory(S.SolverOutOfMemory("x"))
    assert S._is_out_of_memory(_PardisoError(-2))
    assert not S._is_out_of_memory(_PardisoError(-4))
    assert not S._is_out_of_memory(RuntimeError("singular"))


# --- the failure as the viewer sees it ---------------------------------------

def test_out_of_memory_message():
    assert out_of_memory_message(S.SolverOutOfMemory("exact text")) == \
        "exact text"
    msg = out_of_memory_message(MemoryError("41.7 MiB"))
    assert msg.startswith("The solve ran out of memory (41.7 MiB).")
    assert "Mesh minimum angle" in msg


def test_solve_failed_is_an_error_on_the_messages_tab():
    md = {SOLVE_FAILED: True, SOLVE_ERROR: "The linear solve ran out of "
          "memory."}
    assert solve_failed(md) and solve_error(md).startswith("The linear")
    issues = [i for i in collect_design_issues(md) if i.kind == "solve-failed"]
    assert len(issues) == 1
    assert issues[0].severity == ERROR
    assert "ran out of memory" in issues[0].message
    assert "without results" in issues[0].message
    assert not solve_failed({}) and solve_error(None) == ""


def _fake_worker(package_stub):
    from fypa.viewer.solve_worker import _SolveWorker, _StageTimer

    emitted = []
    w = SimpleNamespace(
        stage_changed=SimpleNamespace(emit=emitted.append),
        substage_changed=SimpleNamespace(emit=lambda *_: None),
        _settings=SimpleNamespace(thermal_config=lambda: None),
        _adaptive_regulator_gain=False,
        _per_net_geometry_key=lambda loaded: None,
        _use_design_cache=False,
        _write_solve_cache=False,
        _cancel_requested=lambda: False,
        _in_python_packaging=False,
        _package_stub=package_stub,
    )
    w._package_out_of_memory = (
        lambda *a: _SolveWorker._package_out_of_memory(w, *a))
    return w, _StageTimer(logging.getLogger("test")), emitted


def test_worker_returns_the_copper_view_on_out_of_memory(monkeypatch):
    from fypa.altium import loader
    from fypa import solve_subprocess
    from fypa.viewer.solve_worker import _SolveWorker

    def oom(*a, **k):
        raise S.SolverOutOfMemory("The linear solve ran out of memory.")
    monkeypatch.setattr(loader, "solve_problem_adaptive", oom)
    monkeypatch.setattr(solve_subprocess, "load_per_net_geometry",
                        lambda *a, **k: "layers")
    seen = {}

    def package_stub(loaded, timer, **kw):
        seen.update(kw)
        return SimpleNamespace(solver_info={"stub": True}), {}
    w, timer, emitted = _fake_worker(package_stub)
    stub, md = _SolveWorker._solve_and_package_inprocess(
        w, object(), None, timer)
    assert stub.solver_info["stub"]
    assert md[SOLVE_FAILED] is True
    assert md[SOLVE_ERROR] == "The linear solve ran out of memory."
    assert seen["per_net_layers"] == "layers"   # no copper rebuild
    assert "ran out of memory" in seen["stage_message"]
    assert w._in_python_packaging is False


def test_worker_reports_the_error_when_even_the_copper_view_fails(
        monkeypatch):
    from fypa.altium import loader
    from fypa import solve_subprocess
    from fypa.viewer.solve_worker import _SolveWorker

    monkeypatch.setattr(loader, "solve_problem_adaptive", _no_memory)
    monkeypatch.setattr(solve_subprocess, "load_per_net_geometry",
                        lambda *a, **k: None)
    w, timer, _ = _fake_worker(_no_memory)
    with pytest.raises(S.SolverOutOfMemory, match="ran out of memory"):
        _SolveWorker._solve_and_package_inprocess(w, object(), None, timer)
    assert w._in_python_packaging is False
