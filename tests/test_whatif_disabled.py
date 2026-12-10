"""Switching parts off in a What-If, and the report of a partial solve
(the What-If / report half of fypa.altium.loader._switched_off)."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from fypa import whatif as W
from fypa.altium.loader import SolveSettings
from fypa.autosetup.manual import switchable_parts
from fypa.report import checks
from fypa.report.collect import _switched_off_text


def _md():
    return {
        "editor_labels": {"EDIT_ab12": "U9"},
        "directives": [
            {"role": "SOURCE", "label": "J1", "designator": "J1"},
            {"role": "REGULATOR", "label": "U375#2", "designator": "U375",
             "disabled_reason": "switched off"},
            {"role": "SINK", "label": "U7", "designator": "U7",
             "disabled_reason": "'P1V8' is switched off"},
            {"role": "SINK", "label": "U9", "designator": "EDIT_ab12",
             "display_name": "FPGA core"},
            {"role": "SERIES", "label": "R5", "designator": "R5"},
            {"role": "AUTO_BRIDGE", "label": "X", "designator": "X"},
        ],
    }


# --- the scenario ---------------------------------------------------------

def test_scenario_round_trips_its_switched_off_parts():
    s = W.WhatIfScenario(name="t", disabled_directives=["U7", "u375#2"])
    assert s.has_changes()
    back = W.WhatIfScenario.from_dict(s.to_dict())
    assert back.disabled_directives == ["U7", "U375#2"]
    assert s.copy_as("c").disabled_directives == ["U7", "u375#2"]
    # Saved before this existed: nothing off, and still no change.
    d = W.WhatIfScenario(name="old").to_dict()
    d.pop("disabled_directives")
    old = W.WhatIfScenario.from_dict(d)
    assert old.disabled_directives == [] and not old.has_changes()


def test_a_scenario_solves_with_the_bases_list_plus_its_own():
    s = W.WhatIfScenario(name="t", disabled_directives=["U7"])
    assert W.scenario_disabled(["j1"], s) == {"J1", "U7"}
    assert W.scenario_disabled(None, W.WhatIfScenario(name="n")) == set()


def test_describe_changes_names_the_switched_off_parts():
    s = W.WhatIfScenario(name="t", disabled_directives=["U7", "EDIT_ab12"])
    lines = W.describe_changes(s, SolveSettings(), [])
    assert lines == ["Switched off: U7, EDIT_ab12"]
    lines = W.describe_changes(s, SolveSettings(), [],
                               {"EDIT_ab12": "FPGA core"})
    assert lines == ["Switched off: U7, FPGA core"]


def test_switchable_parts_keys_editor_rows_by_their_editor_key():
    parts = switchable_parts(_md(), {"EDIT_ab12": "FPGA core"})
    assert parts == [("J1", "J1", "SOURCE"),
                     ("U375#2", "U375#2", "REGULATOR"),
                     ("U7", "U7", "SINK"),
                     ("EDIT_ab12", "FPGA core", "SINK")]
    assert switchable_parts(None) == []


# --- the dialog -----------------------------------------------------------

@pytest.fixture(scope="module")
def qapp():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def _dialog(scenario, base_off=()):
    from fypa.viewer.whatif_panel import WhatIfDialog
    return WhatIfDialog(None, scenario, SolveSettings(), [], [],
                        switchable=switchable_parts(_md()),
                        base_off=set(base_off))


def _item(dlg, key):
    lst = dlg._switch_list
    for i in range(lst.count()):
        if lst.item(i).data(0x0100) == key:                 # Qt.UserRole
            return lst.item(i)
    raise KeyError(key)


def test_dialog_ticks_the_scenarios_parts_and_locks_the_bases(qapp):
    from PySide6.QtCore import Qt
    s = W.WhatIfScenario(name="t", disabled_directives=["U7"])
    dlg = _dialog(s, base_off={"J1"})
    assert _item(dlg, "U7").checkState() == Qt.Checked
    base = _item(dlg, "J1")
    assert base.checkState() == Qt.Checked
    assert not base.flags() & Qt.ItemIsEnabled
    # The base's own off parts are not the scenario's.
    assert dlg.switched_off_keys() == ["U7"]


def test_ticking_a_part_is_a_change_that_can_be_run(qapp):
    from PySide6.QtCore import Qt
    s = W.WhatIfScenario(name="t", status=W.STATUS_OK,
                         summary={"fails": 0}, base_fingerprint="abc")
    dlg = _dialog(s)
    _item(dlg, "U375#2").setCheckState(Qt.Checked)
    dlg.run_requested = True
    dlg._apply()                           # something to run: no error
    assert s.disabled_directives == ["U375#2"]
    assert dlg.inputs_changed and s.status == W.STATUS_NOT_RUN


def test_filter_hides_rows_that_do_not_match(qapp):
    dlg = _dialog(W.WhatIfScenario(name="t"))
    dlg._switch_filter.setText("sink")
    assert _item(dlg, "J1").isHidden()
    assert not _item(dlg, "U7").isHidden()


def test_no_switch_box_without_a_solve(qapp):
    from fypa.viewer.whatif_panel import WhatIfDialog
    s = W.WhatIfScenario(name="t", disabled_directives=["U7"])
    dlg = WhatIfDialog(None, s, SolveSettings(), [], [])
    assert dlg._switch_list is None
    assert dlg.switched_off_keys() == ["U7"]           # kept as it was


# --- the run and the fingerprint ------------------------------------------

def _fp_host(off):
    from fypa.viewer.whatif_panel import _WhatIfMixin
    host = SimpleNamespace(
        _project=SimpleNamespace(disabled_directives=off),
        _whatif_base_pair=lambda: (object(), {"prjpcb_path": "x"}))
    return _WhatIfMixin._whatif_compute_base_fp(host)


def test_base_fingerprint_follows_the_bases_off_list_only_when_set():
    none = _fp_host([])
    assert none == _fp_host(None)          # older what-ifs stay current
    assert none != _fp_host(["U7"])
    assert _fp_host(["u7"]) == _fp_host(["U7"])


# --- the report -----------------------------------------------------------

def test_report_lists_what_was_off_and_why():
    text = _switched_off_text(_md())
    assert text.startswith("Not solved, results exclude them: U375#2")
    assert "off with them: U7 ('P1V8' is switched off)" in text
    assert _switched_off_text({"directives": [{"label": "J1"}]}) == ""


def test_report_warns_that_the_results_are_partial():
    found = [f for f in checks.design_findings(_md(), SimpleNamespace(),
                                               False)
             if f.code == "switched-off"]
    assert len(found) == 1
    assert found[0].severity == checks.WARN
    assert found[0].title == "2 parts switched off for this solve"
    assert "U375#2, U7" in found[0].detail
    assert not [f for f in checks.design_findings(
        {"directives": []}, SimpleNamespace(), False)
        if f.code == "switched-off"]
