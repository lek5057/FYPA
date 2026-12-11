"""A mesh worker that dies mid-batch must not fail the solve when the piece
can still be meshed.

A Triangle hard abort (or an OOM / external kill) takes down a worker
process and breaks the whole pool. The solver re-meshes the unfinished
pieces one at a time in a probe subprocess: a clean re-mesh is kept, a
piece that crashes again is retried snapped to a 1 µm grid, and only a
piece that still crashes is raised. The broken pool must also never be
parked for reuse by the next pass or solve.

The fake worker below stands in for Triangle crashing: it ``os._exit``\\ s
on a marked polygon. Pools are forced to ``fork`` so the children inherit
the patched worker.
"""

from __future__ import annotations

import functools
import multiprocessing
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pytest
import shapely.geometry
import shapely.wkb

from pdnsolver import mesh, solver

pytestmark = pytest.mark.skipif(
    sys.platform == "win32", reason="needs the fork start method",
)

_REAL_WORKER = mesh.triangulate_worker
_SWITCHES = "pq20a1Q"

# Set before the pool forks; read inside the worker.
_MODE: dict = {}


def _off_grid(poly) -> bool:
    xy = np.asarray(poly.exterior.coords) * 1000.0
    return bool(np.any(np.abs(xy - np.round(xy)) > 1e-6))


def _fake_worker(poly_wkb, seed_xy, switches, adaptive=None):
    poly = shapely.wkb.loads(poly_wkb)
    marked = poly.bounds[0] >= 99.0
    mode = _MODE.get("mode")
    if marked:
        if mode == "always":
            os._exit(3)
        if mode == "off_grid" and _off_grid(poly):
            os._exit(3)
        if mode == "once":
            flag = Path(_MODE["flag"])
            if not flag.exists():
                flag.touch()
                os._exit(3)
        if mode == "reject_once":
            flag = Path(_MODE["flag"])
            if not flag.exists():
                flag.touch()
                raise mesh.MeshingException("triangle.triangulate failed: oom")
        if mode == "runaway":
            # Stand-in for refinement that ran to the cap: pad the real mesh
            # with unused points past the 200k Steiner limit.
            verts, tris = _REAL_WORKER(poly_wkb, seed_xy, switches, adaptive)
            pad = np.full((250_000, 2), poly.bounds[0])
            return np.vstack([verts, pad]), tris
        if mode == "hang":
            import time
            time.sleep(120)
        if mode == "reject_always":
            raise mesh.MeshingException("triangle.triangulate failed: bad")
    return _REAL_WORKER(poly_wkb, seed_xy, switches, adaptive)


_fake_worker.__module__ = mesh.__name__
_fake_worker.__qualname__ = "triangulate_worker"
_fake_worker.__name__ = "triangulate_worker"


@pytest.fixture
def crashing_pool(monkeypatch, tmp_path):
    monkeypatch.setattr(mesh, "triangulate_worker", _fake_worker)
    monkeypatch.setattr(
        solver, "ProcessPoolExecutor",
        functools.partial(ProcessPoolExecutor,
                          mp_context=multiprocessing.get_context("fork")),
    )
    monkeypatch.setattr(solver, "_MESH_PARALLEL_THRESHOLD", 1)
    monkeypatch.setattr(solver, "_MESH_PARALLEL_MIN_COORDS", 0)
    monkeypatch.setattr(solver, "_MESH_MAX_WORKERS", 2)
    _MODE.clear()
    _MODE["flag"] = str(tmp_path / "crashed-once")
    yield _MODE
    _MODE.clear()


def _pieces(marked_x0: float = 100.0):
    good = [shapely.geometry.box(i * 10.0, 0.0, i * 10.0 + 5.0, 5.0)
            for i in range(3)]
    marked = shapely.geometry.box(marked_x0, 0.0, marked_x0 + 5.0, 5.0)
    return good + [marked]


def _mesh(polys, shared_pool=None, switches=_SWITCHES):
    return solver._mesh_polygons_in_parallel(
        polys, [None] * len(polys), [switches] * len(polys), "test",
        shared_pool=shared_pool,
    )


def _assert_meshed(results, polys):
    assert len(results) == len(polys)
    for (verts, tris), poly in zip(results, polys):
        assert len(tris) > 0
        area = 0.0
        for a, b, c in tris:
            (x0, y0), (x1, y1), (x2, y2) = verts[a], verts[b], verts[c]
            area += abs((x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)) / 2.0
        assert area == pytest.approx(poly.area, rel=1e-3)


def test_a_crash_that_does_not_repeat_keeps_the_re_mesh(crashing_pool):
    crashing_pool["mode"] = "once"
    polys = _pieces()
    _assert_meshed(_mesh(polys), polys)


def test_a_piece_that_keeps_crashing_is_meshed_snapped_to_the_grid(crashing_pool):
    crashing_pool["mode"] = "off_grid"
    polys = _pieces(marked_x0=100.0004)
    _assert_meshed(_mesh(polys), polys)


def test_a_piece_that_cannot_be_meshed_is_named(crashing_pool):
    crashing_pool["mode"] = "always"
    polys = _pieces()
    with pytest.raises(mesh.MeshingException) as info:
        _mesh(polys)
    assert info.value.piece_index == 3


def test_a_piece_triangle_rejects_once_is_retried_on_its_own(crashing_pool):
    # Under memory pressure Triangle reports "Out of memory" as a plain
    # "invalid geometry" failure; alone, after the batch, it meshes.
    crashing_pool["mode"] = "reject_once"
    polys = _pieces()
    _assert_meshed(_mesh(polys), polys)


def test_a_piece_triangle_always_rejects_is_named_and_logged(crashing_pool,
                                                             caplog):
    crashing_pool["mode"] = "reject_always"
    polys = _pieces()
    with pytest.raises(mesh.MeshingException) as info:
        _mesh(polys)
    assert info.value.piece_index == 3
    assert "bad" in str(info.value)
    replay = [r.getMessage() for r in caplog.records
              if "replay data" in r.getMessage()]
    assert len(replay) == 1
    wkb_hex = replay[0].split("wkb=")[1]
    assert shapely.wkb.loads(wkb_hex, hex=True).equals(polys[3])


def test_a_broken_shared_pool_is_not_parked_for_reuse(crashing_pool, monkeypatch):
    monkeypatch.setattr(solver, "_MESH_POOL_PERSIST", True)
    monkeypatch.setattr(solver, "_idle_pool", None)
    crashing_pool["mode"] = "once"
    shared = solver._SharedMeshPool()
    polys = _pieces()
    _assert_meshed(_mesh(polys, shared_pool=shared), polys)
    assert solver._idle_pool is None
    # The next pass gets a fresh, working pool.
    _assert_meshed(_mesh(polys, shared_pool=shared), polys)
    shared.discard()


def test_snap_returns_none_when_nothing_changes():
    on_grid = shapely.geometry.box(0.0, 0.0, 1.0, 1.0)
    assert mesh.snap_polygon_for_retry(on_grid) is None
    off_grid = shapely.geometry.box(0.0, 0.0, 1.0004, 1.0)
    snapped = mesh.snap_polygon_for_retry(off_grid)
    assert snapped is not None
    assert snapped.bounds[2] == pytest.approx(1.0)


def test_cancel_kills_a_worker_stuck_in_triangle(crashing_pool):
    # A running Triangle call cannot be interrupted; cancel must kill the
    # worker so its memory is released instead of waiting for the piece.
    import threading
    import time

    crashing_pool["mode"] = "hang"
    polys = _pieces()
    outcome: dict = {}

    def run():
        try:
            _mesh(polys)
        except BaseException as exc:  # noqa: BLE001 - recorded for the assert
            outcome["exc"] = exc

    thread = threading.Thread(target=run)
    thread.start()
    time.sleep(1.5)
    with solver._active_mesh_pool_lock:
        pool = solver._active_mesh_pool
    workers = list(pool._processes.values())
    t0 = time.monotonic()
    try:
        solver.cancel_active_mesh_pool()
        thread.join(30)
    finally:
        solver._mesh_cancel_event.clear()
    assert not thread.is_alive()
    assert time.monotonic() - t0 < 20
    assert isinstance(outcome.get("exc"), solver.SolveCancelled)
    for proc in workers:
        proc.join(5)
        assert not proc.is_alive()


def test_the_steiner_cap_stops_runaway_refinement(monkeypatch, caplog):
    # Stand-in for Triangle refining without end: a cap far below the
    # points this max-area asks for must stop it and be reported.
    monkeypatch.setattr(mesh, "_STEINER_CAP_FLOOR", 500)
    monkeypatch.setattr(mesh, "_STEINER_CAP_AREA_FACTOR", 0.0)
    monkeypatch.setattr(solver, "_MESH_PARALLEL_THRESHOLD", 100)
    poly = shapely.geometry.box(0.0, 0.0, 10.0, 10.0)
    # a0.001 on 100 mm² asks for ~100k points; the cap allows 620.
    verts, _tris = _mesh([poly], switches="pq20a0.001Q")[0]
    assert len(verts) <= 4 + 30 * 4 + 500
    assert any("point limit" in r.getMessage() for r in caplog.records)


def test_the_steiner_cap_leaves_normal_meshes_alone(monkeypatch, caplog):
    monkeypatch.setattr(solver, "_MESH_PARALLEL_THRESHOLD", 100)
    poly = shapely.geometry.box(0.0, 0.0, 10.0, 10.0)
    with_cap = _mesh([poly])[0]
    vertices, segments, holes = mesh._prepare_polygon_for_triangle_arrays(
        poly, None)
    without = mesh._triangle.triangulate(
        {"vertices": vertices, "segments": segments}, _SWITCHES)
    assert len(with_cap[0]) == len(without["vertices"])
    assert not any("point limit" in r.getMessage() for r in caplog.records)


def test_steiner_cap_parsing():
    assert mesh.steiner_cap_for((0, 0), (1, 1), 4, "pq20Q") is None
    assert mesh.steiner_cap_for((0, 0), (1, 1), 4, "pq20a0.01QS10") is None
    cap = mesh.steiner_cap_for((0, 0), (10, 10), 4, "pq20a1e-2Q")
    assert cap == int(4.0 * 10000 + 30 * 4 + 200_000)


def test_a_runaway_piece_is_re_meshed_snapped(crashing_pool, caplog):
    crashing_pool["mode"] = "runaway"
    polys = _pieces(marked_x0=100.0004)
    seeds = [None, None, None, np.array([[100.0004, 0.0], [102.5, 2.5]])]
    results = solver._mesh_polygons_in_parallel(
        polys, seeds, [_SWITCHES] * len(polys), "test")
    _assert_meshed(results, polys)
    assert len(results[3][0]) < 1000
    messages = [r.getMessage() for r in caplog.records]
    assert any("ran away" in m for m in messages)
    assert any("runaway piece 4 replay data" in m for m in messages)
    assert any("re-meshed cleanly" in m for m in messages)


def test_snapped_seeds_drop_points_on_or_outside_the_outline():
    poly = shapely.geometry.box(0.0, 0.0, 1.0, 1.0)
    seeds = np.array([[0.5, 0.5], [0.5000001, 0.5], [0.0, 0.3],
                      [1.0 - 1e-12, 0.5], [2.0, 2.0]])
    kept = mesh.snap_seeds_for_retry(poly, seeds)
    assert kept is not None
    assert kept.tolist() == [[0.5, 0.5]]
    assert mesh.snap_seeds_for_retry(poly, None) is None


# --- near-miss seeds (runaway refinement) ----------------------------------

# Bottom Layer|GND piece 4153 from a user's board: a 0.813 x 0.305 mm
# rectangle Triangle refined to 300k+ points with the seeds below.
_RUNAWAY_PIECE_WKB = (
    "01030000000100000006000000D122DBF97E725640C976BE9F1AD750408D976E1283"
    "585640C976BE9F1AD750405839B4C8763E5640C976BE9F1AD750405839B4C8763E56"
    "40DD24068195C35040D122DBF97E725640DD24068195C35040D122DBF97E725640C9"
    "76BE9F1AD75040")


@pytest.mark.parametrize("seeds", [
    # 1e-14 mm off the bottom edge.
    [(88.97619999999999, 67.05600000000001)],
    # Two seeds 1.4e-14 mm apart.
    [(89.3826, 67.20840000000001), (89.3826, 67.2084)],
], ids=["seed-on-edge", "near-duplicate-seeds"])
def test_near_miss_seeds_do_not_make_triangle_run_away(seeds):
    poly = shapely.wkb.loads(bytes.fromhex(_RUNAWAY_PIECE_WKB))
    vertices, segments, holes = mesh._prepare_polygon_for_triangle_arrays(
        poly, np.asarray(seeds, dtype=np.float64))
    out_v, _tri = mesh._triangulate_arrays(
        vertices, segments, holes, "pq20a0.000852036Q")
    # ~245 points without seeds; 300k+ before the fix.
    assert out_v.shape[0] < 2000


def test_degenerate_seeds_are_dropped_but_real_ones_kept():
    poly = shapely.geometry.box(0.0, 0.0, 1.0, 1.0)
    ring = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    seeds = np.array([[0.5, 1e-14],          # on the edge
                      [1e-14, 1e-14],        # on a corner
                      [0.3, 0.3],
                      [0.3, 0.3 + 1e-14],    # duplicate of the one above
                      [0.5, 2e-4]])          # 0.2 µm in: real, kept
    kept = mesh._drop_degenerate_seeds(
        seeds, ring, poly.boundary, mesh._MESH_VERTEX_SIMPLIFY_TOL_MM)
    assert kept.tolist() == [[0.3, 0.3], [0.5, 2e-4]]
