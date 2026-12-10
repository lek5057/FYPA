"""Switching sources / regulators / sinks off for a solve.

The project's ``disabled_directives`` list names parts by label (``U7``, or
``U375#2`` for one channel). At each solve build_problem marks them - and
whatever they strand - with ``disabled_reason``: they build no network and
their copper is not meshed, so a solve with rails switched off is quicker.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from fypa.altium.annotations import (
    AnnotationResult,
    RegulatorSpec,
    ResistorSpec,
    SinkSpec,
    SourceSpec,
    TerminalPin,
    TerminalSpec,
)
from fypa.altium.extract import Pt2D
from fypa.altium.loader import (
    SWITCHED_OFF,
    _collect_active_nets,
    _flag_open_loop_rails,
    _flag_switched_off,
    _switched_off,
    format_solve_blockers,
)
from fypa.project_file import ProjectFile

REPO_ROOT = Path(__file__).resolve().parents[1]
SANDBOX = REPO_ROOT / "ExampleDesigns" / "Sandbox"

NETS = [SimpleNamespace(name=n) for n in ("GND", "12V", "3V3", "1V8", "3V3_A")]
GND, V12, V33, V18, V33A = range(5)


def _term(net: int) -> TerminalSpec:
    return TerminalSpec(pins=(TerminalPin(
        pad_designator="1", layer_id=1, net_index=net,
        point=Pt2D(0.0, 0.0)),))


def _src(net: int, des: str = "J1") -> SourceSpec:
    return SourceSpec(designator=des, schdoc_name="s.SchDoc", voltage=12.0,
                      p=_term(net), n=_term(GND))


def _sink(net: int, des: str, ch: int | None = None) -> SinkSpec:
    return SinkSpec(designator=des, schdoc_name="s.SchDoc", current=1.0,
                    p=_term(net), n=_term(GND), channel_index=ch)


def _reg(out_net: int, in_net: int, des: str, ch: int | None = None,
         **kw) -> RegulatorSpec:
    return RegulatorSpec(designator=des, schdoc_name="s.SchDoc", voltage=3.3,
                         gain=1.0, out_p=_term(out_net), out_n=_term(GND),
                         in_p=_term(in_net), in_n=_term(GND),
                         channel_index=ch, **kw)


def _series(a: int, b: int, des: str) -> ResistorSpec:
    return ResistorSpec(designator=des, schdoc_name="s.SchDoc",
                        resistance=0.01, p=_term(a), n=_term(b))


def _tree():
    """12V J1 -> U5 -> 3V3 (load U7, ferrite FB1 -> 3V3_A load U8)
                -> U6 -> 1V8 (load U9)."""
    return [
        _src(V12, "J1"),
        _reg(V33, V12, "U5"),
        _sink(V33, "U7"),
        _series(V33, V33A, "FB1"),
        _sink(V33A, "U8"),
        _reg(V18, V12, "U6"),
        _sink(V18, "U9"),
    ]


def _loaded(directives, off=()):
    return SimpleNamespace(
        extracted=SimpleNamespace(nets=NETS),
        annotations=AnnotationResult(directives=list(directives)),
        disabled_labels=frozenset(s.upper() for s in off),
    )


def _off_by_label(directives, labels) -> dict[str, str]:
    from fypa.altium.loader import directive_label
    return {directive_label(directives[i]): why
            for i, why in _switched_off(directives, NETS, labels).items()}


def test_nothing_listed_switches_nothing_off():
    assert _switched_off(_tree(), NETS, ()) == {}
    assert _switched_off(_tree(), NETS, ["X99"]) == {}


def test_sink_off_alone():
    assert _off_by_label(_tree(), ["u9"]) == {"U9": SWITCHED_OFF} | {
        # U6 now feeds nothing that is on, so it goes too...
        "U6": "nothing on '1V8' is left on"}


def test_regulator_off_takes_its_loads_and_series_parts():
    off = _off_by_label(_tree(), ["U5"])
    assert off["U5"] == SWITCHED_OFF
    assert off["U7"] == "'3V3' is switched off"
    assert "U8" in off       # beyond the ferrite, on the same rail
    assert "FB1" in off      # carries nothing, so its copper can go
    # The other branch stays on.
    assert not {"J1", "U6", "U9"} & off.keys()


def test_source_off_switches_off_the_whole_tree():
    off = _off_by_label(_tree(), ["J1"])
    assert set(off) == {"J1", "U5", "U6", "U7", "U8", "U9", "FB1"}


def test_all_loads_off_switches_the_supplies_off_upwards():
    off = _off_by_label(_tree(), ["U7", "U8", "U9"])
    # Every regulator lost its loads, then the source lost its regulators.
    assert {"U5", "U6", "J1", "FB1"} <= off.keys()


def test_one_channel_of_a_multi_rail_part():
    ds = [_src(V12, "J1"), _reg(V33, V12, "U375", ch=1),
          _reg(V18, V12, "U375", ch=2), _sink(V33, "U7"), _sink(V18, "U9")]
    off = _off_by_label(ds, ["U375#2"])
    assert set(off) == {"U375#2", "U9"}
    # The bare designator means every channel - and then J1 has no load.
    off = _off_by_label(ds, ["U375"])
    assert set(off) == {"U375#1", "U375#2", "U7", "U9", "J1"}


def test_stage_parts_go_off_with_their_regulator():
    ds = [_src(V12, "J1"), _reg(V33, V12, "U5", stage_parts=("Q1",)),
          _series(V12, V33A, "Q1"), _sink(V33, "U7"), _sink(V12, "U2")]
    off = _off_by_label(ds, ["U5"])
    assert off["Q1"] == "its regulator U5 is off"
    assert "U2" not in off and "J1" not in off


def test_open_loop_rail_keeps_its_warning_and_is_not_switched_off():
    # 1V8 has a load but nothing supplies it: that's open loop, not "off".
    ds = [_src(V12, "J1"), _sink(V12, "U2"), _sink(V18, "U9")]
    assert _off_by_label(ds, ["U2"]) == {"U2": SWITCHED_OFF,
                                         "J1": "nothing on '12V' is left on"}
    loaded = _loaded(ds, off=["U2"])
    _flag_switched_off(loaded)
    warnings = _flag_open_loop_rails(loaded)
    assert any("1V8" in w and "no SOURCE" in w for w in warnings)
    u9 = loaded.annotations.directives[2]
    assert u9.solve_excluded and u9.disabled_reason is None


def test_flags_are_reconciled_each_solve():
    loaded = _loaded(_tree(), off=["U5"])
    assert _flag_switched_off(loaded) == 4     # U5, U7, U8, FB1
    assert loaded.annotations.directives[1].disabled_reason == SWITCHED_OFF
    loaded.disabled_labels = frozenset()
    assert _flag_switched_off(loaded) == 0
    assert all(d.disabled_reason is None
               for d in loaded.annotations.directives)


def test_off_rail_copper_leaves_the_active_nets():
    loaded = _loaded(_tree(), off=["U6"])
    _flag_switched_off(loaded)
    active = _collect_active_nets(loaded.annotations.directives, None)
    assert V18 not in active
    assert {GND, V12, V33, V33A} <= active


def test_everything_off_is_reported_as_the_blocker():
    from fypa.altium.loader import LoadedProject
    loaded = _loaded(_tree(), off=["J1"])
    loaded.extracted.enabled_copper_layer_ids = lambda: [1]
    assert LoadedProject.is_solveable.fget(loaded) is False
    text = format_solve_blockers(loaded)
    assert "every supply is switched off" in text


def test_project_file_round_trip(tmp_path):
    proj = ProjectFile(disabled_directives=["U7", "U375#2"])
    path = tmp_path / "p.fypa"
    proj.save(path)
    assert ProjectFile.load(path).disabled_directives == ["U7", "U375#2"]
    # Older files have nothing switched off.
    assert ProjectFile().disabled_directives == []


@pytest.mark.skipif(not (SANDBOX / "Sandbox.PrjPcb").exists(),
                    reason="Sandbox example design not present")
def test_sandbox_switching_a_rail_off_shrinks_the_problem():
    import logging

    from fypa.altium.loader import build_problem, load_project

    logging.disable(logging.WARNING)
    try:
        loaded = load_project(SANDBOX / "Sandbox.PrjPcb")
        full = build_problem(loaded)[0]
        loaded.disabled_labels = frozenset({"J1"})   # source of P1V_1W100L
        part = build_problem(loaded)[0]
    finally:
        logging.disable(logging.NOTSET)
    by_des = {d.designator: d for d in loaded.annotations.directives}
    assert by_des["J1"].disabled_reason == SWITCHED_OFF
    assert by_des["J2"].disabled_reason        # its load went with it
    assert len(part.networks) < len(full.networks)
    assert not any("P1V_1W100L" in L.name for L in part.layers)
    assert any("P1V_1W100L" in L.name for L in full.layers)
