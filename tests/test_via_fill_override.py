"""Via fill override per via type.

Altium cannot put an IPC-4761 fill row on a blind or buried via, so the
"auto" fill mode never sees one as filled, and "all" / "none" change the
through vias too. The per-type override (FILL_OVERRIDE_BY_KIND, with
FILL_RESISTIVITY_BY_KIND_OHM_MM) sets one via type filled or unfilled, and
its fill resistivity, on top of the fill mode. With both maps empty every
via is exactly as the fill mode says.
"""
from __future__ import annotations

import dataclasses
import math
from pathlib import Path

import pytest
from shapely.geometry import MultiPolygon, Point

import fypa.altium.loader as L
from fypa.altium.loader import SolveSettings, _fill_for_via
from pdnsolver import problem as P

REPO_ROOT = Path(__file__).resolve().parent.parent
SANDBOX = REPO_ROOT / "ExampleDesigns" / "Sandbox" / "Sandbox.PrjPcb"

KINDS = ("through", "blind", "buried", "micro")
FILLED_COPPER = (10, "Copper")        # IPC-4761 VIa, conductive material
UNFILLED = (0, "")
RHO = 5.0e-3                          # board-wide fill resistivity


@pytest.fixture(autouse=True)
def _restore_module_fill(monkeypatch):
    """apply_to_modules patches module globals; put them back afterwards."""
    for name in ("CONDUCTIVE_FILL_MODE", "CONDUCTIVE_FILL_RESISTIVITY_OHM_MM",
                 "FILL_OVERRIDE_BY_KIND", "FILL_RESISTIVITY_BY_KIND_OHM_MM"):
        monkeypatch.setattr(L, name, getattr(L, name))
    yield


def _fill(data, kind, mode="auto", over=None, rho_by_kind=None):
    return _fill_for_via(*data, kind, mode, RHO, over or {}, rho_by_kind or {})


# --- the decision ------------------------------------------------------------

@pytest.mark.parametrize("mode", ["auto", "all", "none"])
@pytest.mark.parametrize("kind", KINDS + ("pth",))
@pytest.mark.parametrize("data", [FILLED_COPPER, UNFILLED, (9, "Epoxy")])
def test_no_override_is_the_fill_mode(mode, kind, data):
    assert _fill(data, kind, mode) == (
        L._resolve_conductive_fill(*data, mode), RHO)


@pytest.mark.parametrize("mode", ["auto", "all", "none"])
@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("data", [FILLED_COPPER, UNFILLED])
def test_override_beats_the_fill_mode(mode, kind, data):
    assert _fill(data, kind, mode, {kind: "filled"})[0] is True
    assert _fill(data, kind, mode, {kind: "unfilled"})[0] is False


def test_override_touches_only_its_own_kind():
    over = {"blind": "filled", "buried": "filled"}
    assert _fill(UNFILLED, "blind", over=over)[0] is True
    assert _fill(UNFILLED, "buried", over=over)[0] is True
    assert _fill(UNFILLED, "through", over=over)[0] is False
    assert _fill(UNFILLED, "micro", over=over)[0] is False
    assert _fill(FILLED_COPPER, "through", over=over)[0] is True


def test_pth_follows_the_through_entries():
    assert _fill(UNFILLED, "pth", over={"through": "filled"},
                 rho_by_kind={"through": 2e-5}) == (True, 2e-5)
    assert _fill(UNFILLED, "pth", mode="all",
                 over={"through": "unfilled"})[0] is False


def test_resistivity_override_is_per_kind():
    rho_by_kind = {"blind": 1.72e-5}
    assert _fill(FILLED_COPPER, "blind", rho_by_kind=rho_by_kind)[1] == 1.72e-5
    assert _fill(FILLED_COPPER, "through", rho_by_kind=rho_by_kind)[1] == RHO


def test_defaults_read_the_module_globals(monkeypatch):
    monkeypatch.setattr(L, "FILL_OVERRIDE_BY_KIND", {"buried": "filled"})
    monkeypatch.setattr(L, "FILL_RESISTIVITY_BY_KIND_OHM_MM", {"buried": 3e-5})
    assert _fill_for_via(0, "", "buried") == (True, 3e-5)
    assert _fill_for_via(0, "", "blind") == (
        False, L.CONDUCTIVE_FILL_RESISTIVITY_OHM_MM)


# --- cleaning and settings ---------------------------------------------------

def test_clean_drops_unknown_kinds_and_values():
    assert L.clean_fill_overrides(
        {"blind": "filled", "pth": "filled", "buried": "yes",
         "micro": "unfilled"}) == {"blind": "filled", "micro": "unfilled"}
    assert L.clean_fill_overrides(None) == {}
    assert L.clean_fill_resistivities(
        {"blind": "1e-5", "buried": 0.0, "micro": -1, "through": "x",
         "pth": 1.0, "x": 2.0}) == {"blind": 1e-5}
    assert L.clean_fill_resistivities({"blind": math.inf}) == {}


def test_default_settings_have_no_override():
    s = SolveSettings()
    assert s.fill_override_by_kind == {}
    assert s.fill_resistivity_by_kind_ohm_mm == {}
    assert s.conductive_fill_mode == "auto"


def test_apply_to_modules_sets_the_override():
    SolveSettings(fill_override_by_kind={"blind": "filled", "bad": "filled"},
                  fill_resistivity_by_kind_ohm_mm={"blind": 2e-5}
                  ).apply_to_modules()
    assert L.FILL_OVERRIDE_BY_KIND == {"blind": "filled"}
    assert L.FILL_RESISTIVITY_BY_KIND_OHM_MM == {"blind": 2e-5}
    SolveSettings().apply_to_modules()
    assert L.FILL_OVERRIDE_BY_KIND == {}
    assert L.FILL_RESISTIVITY_BY_KIND_OHM_MM == {}


def test_from_metadata_round_trip_and_old_solves():
    phys = {"conductive_fill_mode": "none",
            "fill_override_by_kind": {"buried": "filled", "micro": "unfilled"},
            "fill_resistivity_by_kind_ohm_mm": {"buried": 1.72e-5}}
    s = SolveSettings.from_metadata({"physics_constants": phys})
    assert s.conductive_fill_mode == "none"
    assert s.fill_override_by_kind == {"buried": "filled", "micro": "unfilled"}
    assert s.fill_resistivity_by_kind_ohm_mm == {"buried": 1.72e-5}
    old = SolveSettings.from_metadata(
        {"physics_constants": {"conductive_fill_mode": "all"}})
    assert old.conductive_fill_mode == "all"
    assert old.fill_override_by_kind == {}
    assert old.fill_resistivity_by_kind_ohm_mm == {}


# --- the barrel model --------------------------------------------------------

def _hop(kind, ipc=UNFILLED, **kw):
    """One hop of a 0.3 mm via across 1.5 mm, as _coupling_networks builds it."""
    disc = MultiPolygon([Point(0, 0).buffer(3.0)])
    layers = {(1, 0): P.Layer(shape=disc, name="Top", conductance=1.0),
              (32, 0): P.Layer(shape=disc, name="Bottom", conductance=1.0)}
    site = L._ViaSite(x_mm=0.0, y_mm=0.0, span=(1, 32), net_index=0,
                      drill_diameter_mm=0.3, ipc4761_via_type=ipc[0],
                      fill_material=ipc[1], kind=kind)
    _nets, rec = L._coupling_networks([site], layers, {1: 0.0, 32: 1.5}, **kw)
    return rec[0]


def _expected_r(kind, rho_fill=None):
    t = L._plating_for_kind(kind)
    r_out = 0.15
    r_in = r_out - t
    wall = L.COPPER_RESISTIVITY_OHM_MM * 1.5 / (math.pi * (r_out**2 - r_in**2))
    if rho_fill is None:
        return wall
    rod = rho_fill * 1.5 / (math.pi * r_in**2)
    return wall * rod / (wall + rod)


@pytest.mark.parametrize("kind", KINDS + ("pth",))
def test_no_override_hop_is_unchanged(kind):
    rec = _hop(kind)
    assert rec["is_conductive_fill"] is False
    assert rec["resistance_ohm"] == pytest.approx(_expected_r(kind), rel=1e-12)


def test_blind_override_fills_with_its_own_resistivity():
    rec = _hop("blind", fill_override_by_kind={"blind": "filled"},
               fill_resistivity_by_kind_ohm_mm={"blind": 1.72e-5})
    assert rec["is_conductive_fill"] is True
    assert rec["resistance_ohm"] == pytest.approx(
        _expected_r("blind", 1.72e-5), rel=1e-12)
    assert rec["resistance_ohm"] < 0.5 * _expected_r("blind")


def test_buried_override_uses_the_board_wide_resistivity_when_unset():
    rec = _hop("buried", fill_override_by_kind={"buried": "filled"},
               conductive_fill_resistivity_ohm_mm=RHO)
    assert rec["resistance_ohm"] == pytest.approx(
        _expected_r("buried", RHO), rel=1e-12)


def test_unfilled_override_removes_an_altium_fill():
    filled = _hop("through", FILLED_COPPER)
    forced = _hop("through", FILLED_COPPER,
                  fill_override_by_kind={"through": "unfilled"})
    assert filled["is_conductive_fill"] is True
    assert forced["is_conductive_fill"] is False
    assert forced["resistance_ohm"] == pytest.approx(_expected_r("through"))


def test_coupling_reads_the_module_override(monkeypatch):
    """The Settings-tab path: apply_to_modules, then a plain call."""
    monkeypatch.setattr(L, "FILL_OVERRIDE_BY_KIND", {"micro": "filled"})
    assert _hop("micro")["is_conductive_fill"] is True
    assert _hop("blind")["is_conductive_fill"] is False


# --- the solve metadata (Vias tab) agrees with the solve ---------------------

@pytest.fixture(scope="module")
def loaded():
    pytest.importorskip("altium_monkey")
    if not SANDBOX.exists():
        pytest.skip(f"example design not present: {SANDBOX}")
    return L.load_project(SANDBOX)


def test_metadata_reports_the_override(loaded, monkeypatch):
    from fypa.whatif_vias import AddedVia, apply_added_vias
    via = AddedVia(x_mm=207.4, y_mm=19.0, net="P1V_VIAS", layer_start=1,
                   layer_end=32, diameter_mm=0.6, hole_diameter_mm=0.2)
    out = apply_added_vias(loaded, [dataclasses.replace(via)])[0]
    md = L.build_solve_metadata(out, None)
    assert md["vias"][-1]["via_kind"] == "through"
    assert md["vias"][-1]["is_conductive_fill"] is False
    assert md["physics_constants"]["fill_override_by_kind"] == {}
    monkeypatch.setattr(L, "FILL_OVERRIDE_BY_KIND", {"through": "filled"})
    md = L.build_solve_metadata(out, None)
    assert md["vias"][-1]["is_conductive_fill"] is True
    assert all(p["is_conductive_fill"] for p in md.get("pths", []))
    assert md["physics_constants"]["fill_override_by_kind"] == {
        "through": "filled"}
