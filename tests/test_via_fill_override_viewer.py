"""Via fill override per via type: the viewer side.

The Settings tab's "Fill override by via type" group (build, gather, dirty
outline, reset), the What-if fields for the override, and the Properties
report row. The solver side is in test_via_fill_override.py.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import fypa.altium.loader as L
from fypa import whatif as W
from fypa.altium.loader import SolveSettings

OVER = W.FILL_OVERRIDE_PREFIX
RHO = W.FILL_RESISTIVITY_PREFIX


@pytest.fixture(autouse=True)
def _restore_module_fill(monkeypatch):
    for name in ("CONDUCTIVE_FILL_MODE", "CONDUCTIVE_FILL_RESISTIVITY_OHM_MM",
                 "FILL_OVERRIDE_BY_KIND", "FILL_RESISTIVITY_BY_KIND_OHM_MM"):
        monkeypatch.setattr(L, name, getattr(L, name))
    yield


# --- What-if model -----------------------------------------------------------

def test_every_type_has_an_override_and_a_resistivity_field():
    for kind in L.FILL_OVERRIDE_KINDS:
        assert OVER + kind in W.TUNABLE_KEYS
        assert RHO + kind in W.TUNABLE_KEYS


def test_base_value_reads_the_per_type_maps():
    base = SolveSettings(fill_override_by_kind={"blind": "filled"},
                         fill_resistivity_by_kind_ohm_mm={"blind": 2e-5})
    assert W.base_value(base, OVER + "blind") == "filled"
    assert W.base_value(base, OVER + "buried") == "mode"
    assert W.base_value(base, RHO + "blind") == 2e-5
    assert W.base_value(base, RHO + "buried") == (
        base.conductive_fill_resistivity_ohm_mm)
    assert W.base_value(base, "temperature_c") == base.temperature_c


def test_scenario_merges_onto_the_base_maps():
    base = SolveSettings(conductive_fill_mode="auto",
                         fill_override_by_kind={"blind": "filled",
                                                "micro": "unfilled"},
                         fill_resistivity_by_kind_ohm_mm={"blind": 2e-5})
    s = W.WhatIfScenario(name="hdi", settings_overrides={
        OVER + "buried": "filled", OVER + "micro": "mode",
        RHO + "buried": 1.7e-5})
    out = W.scenario_settings(base, s)
    assert out.fill_override_by_kind == {"blind": "filled", "buried": "filled"}
    assert out.fill_resistivity_by_kind_ohm_mm == {"blind": 2e-5,
                                                   "buried": 1.7e-5}
    # The original settings are untouched, and so is the base.
    assert out.conductive_fill_mode == "auto"
    assert out.conductive_fill_resistivity_ohm_mm == (
        base.conductive_fill_resistivity_ohm_mm)
    assert base.fill_override_by_kind == {"blind": "filled",
                                          "micro": "unfilled"}


def test_scenario_round_trips_and_describes_the_override():
    s = W.WhatIfScenario(name="hdi", settings_overrides={
        OVER + "blind": "filled", RHO + "blind": 1.7e-5})
    back = W.WhatIfScenario.from_dict(s.to_dict())
    assert back.settings_overrides == s.settings_overrides
    lines = W.describe_changes(back, SolveSettings())
    assert "Fill override: blind: Use fill mode \u2192 Filled" in lines
    assert any(ln.startswith("Fill resistivity: blind: 0.005 \u2192 1.7e-05")
               for ln in lines)


# --- Properties report row ---------------------------------------------------

def test_report_summary():
    from fypa.viewer.tabs.properties import _fill_override_summary
    assert _fill_override_summary({}) == "none"
    text = _fill_override_summary({
        "fill_override_by_kind": {"buried": "filled", "through": "unfilled"},
        "fill_resistivity_by_kind_ohm_mm": {"buried": 1.7e-5,
                                            "through": 1.0, "micro": 2e-5}})
    assert text == ("through/PTH not filled &middot; "
                    "buried filled (0.017 m&Omega;&middot;mm) &middot; "
                    "micro fill mode (0.02 m&Omega;&middot;mm)")


# --- Settings tab ------------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    pytest.importorskip("PySide6")
    import os
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _viewer(qapp, settings):
    """A PdnViewer with only the Fill override group built (no board)."""
    from PySide6.QtWidgets import QMainWindow, QVBoxLayout, QWidget

    import fypa.altium_viewer as V
    v = V.PdnViewer.__new__(V.PdnViewer)
    QMainWindow.__init__(v)
    v._solve_settings = settings
    v._via_current_warn_a = 1.0
    v._display_percentile_high = 99.0
    v._settings_dirty = False
    v._settings_launcher_mode = False
    v._refresh_solve_stale_overlay = lambda: None
    host = QWidget()
    QVBoxLayout(host).addWidget(v._build_fill_override_box())
    v._test_host = host          # keep the parentless widget tree alive
    return v


def _dirty(w) -> bool:
    return w.property("dirty") == "true"


def test_group_shows_the_solved_override_and_is_clean(qapp):
    v = _viewer(qapp, SolveSettings(
        fill_override_by_kind={"blind": "filled", "micro": "unfilled"},
        fill_resistivity_by_kind_ohm_mm={"blind": 1.7e-5}))
    assert [v._fill_override_combos[k].currentData()
            for k in L.FILL_OVERRIDE_KINDS] == ["", "filled", "", "unfilled"]
    assert v._fill_override_rho_edits["blind"].text() == "1.7e-05"
    assert v._gather_fill_overrides() == (
        {"blind": "filled", "micro": "unfilled"}, {"blind": 1.7e-5})
    assert v._update_settings_field_styles() is False
    # Forced unfilled: its resistivity is irrelevant, so greyed.
    assert not v._fill_override_rho_edits["micro"].isEnabled()
    assert v._fill_override_rho_edits["blind"].isEnabled()


def test_editing_marks_dirty_and_gathers(qapp):
    v = _viewer(qapp, SolveSettings())
    assert v._gather_fill_overrides() == ({}, {})
    combo = v._fill_override_combos["buried"]
    combo.setCurrentIndex(combo.findData("filled"))
    v._fill_override_rho_edits["buried"].setText("1.7e-5")
    assert _dirty(combo) and _dirty(v._fill_override_rho_edits["buried"])
    assert not _dirty(v._fill_override_combos["blind"])
    assert v._settings_dirty is True
    assert v._gather_fill_overrides() == ({"buried": "filled"},
                                          {"buried": 1.7e-5})
    # Back to the solved values: clean again.
    combo.setCurrentIndex(0)
    v._fill_override_rho_edits["buried"].setText("")
    assert v._update_settings_field_styles() is False


@pytest.mark.parametrize("text", ["0", "-1"])
def test_bad_resistivity_is_refused(qapp, text):
    v = _viewer(qapp, SolveSettings())
    v._fill_override_rho_edits["blind"].setText(text)
    with pytest.raises(ValueError, match="Blind fill resistivity"):
        v._gather_fill_overrides()


def test_reset_clears_every_override(qapp):
    v = _viewer(qapp, SolveSettings(
        fill_override_by_kind={"through": "unfilled", "blind": "filled"},
        fill_resistivity_by_kind_ohm_mm={"blind": 1.7e-5}))
    v._settings_status_label = SimpleNamespace(setText=lambda _t: None)
    v._SETTINGS_FIELDS = ()
    v._on_settings_reset()
    assert v._gather_fill_overrides() == ({}, {})
    assert all(e.isEnabled() for e in v._fill_override_rho_edits.values())


def test_without_the_group_the_solve_maps_are_kept(qapp):
    import fypa.altium_viewer as V
    from PySide6.QtWidgets import QMainWindow
    v = V.PdnViewer.__new__(V.PdnViewer)
    QMainWindow.__init__(v)
    v._solve_settings = SolveSettings(
        fill_override_by_kind={"blind": "filled"})
    assert v._gather_fill_overrides() == ({"blind": "filled"}, {})


# --- What-if dialog ----------------------------------------------------------

def _dialog(scenario=None, base=None):
    from fypa.viewer.whatif_panel import WhatIfDialog
    rows = [{"layer_id": 1, "name": "Top", "copper_thickness_mm": 0.035}]
    return WhatIfDialog(None, scenario or W.WhatIfScenario(name="t"),
                        base or SolveSettings(), rows, [])


def test_dialog_saves_only_changed_override_fields(qapp):
    base = SolveSettings(fill_override_by_kind={"blind": "filled"})
    dlg = _dialog(base=base)
    blind = dlg._edits[OVER + "blind"]
    buried = dlg._edits[OVER + "buried"]
    rho = dlg._edits[RHO + "buried"]
    assert blind.itemText(0) == "Same as base (Filled)"
    assert not any(_dirty(w) for w in (blind, buried, rho))
    buried.setCurrentIndex(buried.findData("filled"))
    rho.setText("1.7e-5")
    blind.setCurrentIndex(blind.findData("filled"))   # same as base
    assert _dirty(buried) and _dirty(rho) and not _dirty(blind)
    dlg._apply()
    assert dlg._scenario.settings_overrides == {
        OVER + "buried": "filled", RHO + "buried": 1.7e-5}


def test_dialog_refuses_a_zero_type_resistivity(qapp):
    dlg = _dialog()
    dlg._edits[RHO + "micro"].setText("0")
    with pytest.raises(ValueError, match="greater than 0"):
        dlg._apply()
