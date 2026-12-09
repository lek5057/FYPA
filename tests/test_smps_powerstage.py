"""Integrated power stage (DrMOS) - ``PDN_ROLE=POWERSTAGE`` on a BUCK host.

A DrMOS carries the high-side and low-side FET of one buck phase in a single
package with three power terminals (VIN, SW, PGND). POWERSTAGE parses it into
an HS and an LS PATH leg, which bind exactly like discrete FET parts.
"""

from __future__ import annotations

import dataclasses

import pytest

from fypa.altium.annotations import (
    PathSpec,
    RegulatorSpec,
    ResistorSpec,
    parse_annotations,
)
from fypa.altium.extract import RawNet, RawSchComponent

from tests.test_smps_external_path import _minimal_proj, _pad, _pcb

# Nets: 0=GND 1=VIN 2=SW 3=VOUT 4=VCC 5=BOOT 6=PGND_ISO
_GND, _VIN, _SW, _VOUT, _VCC, _BOOT, _PGND_ISO = range(7)
_NETS = tuple(RawNet(n) for n in
              ("GND", "VIN", "SW", "VOUT", "VCC", "BOOT", "PGND_ISO"))

_HS_R, _LS_R, _DCR = 1.2e-3, 0.6e-3, 0.25e-3


def _sch(des: str, params: dict, pins: tuple[str, ...]) -> RawSchComponent:
    return RawSchComponent(designator=des, schdoc_name="Pwr.SchDoc",
                           parameters=params, pin_designators=pins)


def _controller(topology: str = "BUCK") -> RawSchComponent:
    return _sch("U2", {
        "PDN_ROLE": "REGULATOR",
        "PDN_REGULATOR_TYPE": "SMPS",
        "PDN_REGULATOR_EFFICIENCY": "1",
        "PDN_V": "1.2" if topology == "BUCK" else "24",
        "PDN_SMPS_TOPOLOGY": topology,
        "PDN_IN_P_NET": "VIN", "PDN_IN_N_NET": "GND",
        "PDN_OUT_P_NET": "VOUT", "PDN_OUT_N_NET": "GND",
        "PDN_SW1_NET": "SW",
    }, ("1", "2", "3", "4"))


def _drmos_params(**overrides) -> dict:
    params = {
        "PDN_ROLE": "POWERSTAGE",
        "PDN_HS_R": "1.2m",
        "PDN_LS_R": "0.6m",
        "PDN_VIN_NET": "VIN",
        "PDN_SW_NET": "SW",
        "PDN_PGND_NET": "GND",
    }
    params.update(overrides)
    return {k: v for k, v in params.items() if v is not None}


def _drmos_buck(*, drmos: dict | None = None, topology: str = "BUCK",
                pgnd_net: int = _GND):
    """J1 12 V ->  U2 controller, Q1 DrMOS (VIN/SW/PGND + VCC, BOOT, PHASE
    pads), L1 SW -> VOUT, LOAD on VOUT.

    Q1 pads: 1,2 VIN | 3,4 SW | 5,6 PGND | 7 VCC | 8 BOOT | 9 PHASE (SW)."""
    sch = (
        _sch("J1", {"PDN_ROLE": "SOURCE", "PDN_V": "12",
                    "PDN_P_NET": "VIN", "PDN_N_NET": "GND"}, ("1", "2")),
        _controller(topology),
        _sch("Q1", drmos if drmos is not None else _drmos_params(),
             tuple(str(i) for i in range(1, 10))),
        _sch("L1", {"PDN_ROLE": "PATH", "PDN_R": "0.25m"}, ("1", "2")),
        _sch("LOAD", {"PDN_ROLE": "SINK", "PDN_I": "10A",
                      "PDN_P_NET": "VOUT", "PDN_N_NET": "GND"}, ("1", "2")),
    )
    pcb = tuple(_pcb(d, i) for i, d in enumerate(["J1", "U2", "Q1", "L1", "LOAD"]))
    q1_nets = (_VIN, _VIN, _SW, _SW, pgnd_net, pgnd_net, _VCC, _BOOT, _SW)
    pads = (
        _pad(0, "1", _VIN), _pad(0, "2", _GND),
        _pad(1, "1", _VIN), _pad(1, "2", _GND),
        _pad(1, "3", _VOUT), _pad(1, "4", _GND),
        *(_pad(2, str(i), net) for i, net in enumerate(q1_nets, start=1)),
        _pad(3, "1", _SW), _pad(3, "2", _VOUT),
        _pad(4, "1", _VOUT), _pad(4, "2", _GND),
    )
    return _minimal_proj(nets=_NETS, sch_components=sch,
                         pcb_components=pcb, pads=pads)


def _discrete_buck():
    """The same stage built from discrete HS / LS FET PATH parts."""
    sch = (
        _sch("J1", {"PDN_ROLE": "SOURCE", "PDN_V": "12",
                    "PDN_P_NET": "VIN", "PDN_N_NET": "GND"}, ("1", "2")),
        _controller(),
        _sch("Q_HS", {"PDN_ROLE": "PATH", "PDN_R": "1.2m",
                      "PDN_P_NET": "VIN", "PDN_N_NET": "SW"}, ("1", "2")),
        _sch("Q_LS", {"PDN_ROLE": "PATH", "PDN_R": "0.6m",
                      "PDN_P_NET": "GND", "PDN_N_NET": "SW"}, ("1", "2")),
        _sch("L1", {"PDN_ROLE": "PATH", "PDN_R": "0.25m"}, ("1", "2")),
        _sch("LOAD", {"PDN_ROLE": "SINK", "PDN_I": "10A",
                      "PDN_P_NET": "VOUT", "PDN_N_NET": "GND"}, ("1", "2")),
    )
    pcb = tuple(_pcb(d, i) for i, d in
                enumerate(["J1", "U2", "Q_HS", "Q_LS", "L1", "LOAD"]))
    pads = (
        _pad(0, "1", _VIN), _pad(0, "2", _GND),
        _pad(1, "1", _VIN), _pad(1, "2", _GND),
        _pad(1, "3", _VOUT), _pad(1, "4", _GND),
        _pad(2, "1", _VIN), _pad(2, "2", _SW),
        _pad(3, "1", _GND), _pad(3, "2", _SW),
        _pad(4, "1", _SW), _pad(4, "2", _VOUT),
        _pad(5, "1", _VOUT), _pad(5, "2", _GND),
    )
    return _minimal_proj(nets=_NETS, sch_components=sch,
                         pcb_components=pcb, pads=pads)


def _pad_names(term) -> set[str]:
    return {p.pad_designator for p in term.pins}


def _nets(term) -> set[int]:
    return {p.net_index for p in term.pins}


def _regulator(result) -> RegulatorSpec:
    return next(d for d in result.directives if isinstance(d, RegulatorSpec))


# ---------------------------------------------------------------------------
# Single phase
# ---------------------------------------------------------------------------


def test_powerstage_binds_as_hs_bridge_and_ls_leg():
    result = parse_annotations(_drmos_buck(), enabled_layers=[1])
    assert result.ok, result.errors
    assert not any(isinstance(d, PathSpec) for d in result.directives)

    reg = _regulator(result)
    assert reg.gain == pytest.approx(1.2 / 12.0)
    # The inductor is the cut, exactly as with discrete FETs.
    assert reg.cut_resistance == pytest.approx(_DCR)

    (ls,) = reg.switch_path_legs
    assert ls.kind == "ls_in"
    assert ls.designator == "Q1"
    assert ls.resistance == pytest.approx(_LS_R)
    assert ls.coeff == pytest.approx(1.0 - reg.gain)
    # A buck's LS freewheels: current flows from PGND up into SW.
    assert _nets(ls.p) == {_GND}
    assert _nets(ls.n) == {_SW}

    (hs,) = [d for d in result.directives
             if isinstance(d, ResistorSpec) and d.designator == "Q1"]
    assert hs.resistance == pytest.approx(_HS_R)
    assert _nets(hs.p) == {_VIN}
    assert _nets(hs.n) == {_SW}
    # Vin is sensed at the DrMOS VIN pads, past the HS input copper.
    assert _nets(reg.vin_sense_p) == {_VIN}
    assert _pad_names(reg.vin_sense_p) == {"1", "2"}


def test_powerstage_ignores_driver_pads():
    """VCC / BOOT pads belong to no leg; the PHASE pad sits on SW."""
    result = parse_annotations(_drmos_buck(), enabled_layers=[1])
    assert result.ok, result.errors
    reg = _regulator(result)
    (ls,) = reg.switch_path_legs
    hs = next(d for d in result.directives
              if isinstance(d, ResistorSpec) and d.designator == "Q1")
    used = (_pad_names(hs.p) | _pad_names(hs.n)
            | _pad_names(ls.p) | _pad_names(ls.n))
    assert used.isdisjoint({"7", "8"})
    assert _pad_names(ls.p) == {"5", "6"}
    assert _pad_names(hs.n) == {"3", "4", "9"}


def test_powerstage_sw_pins_restrict_the_switch_pads():
    proj = _drmos_buck(drmos=_drmos_params(PDN_SW_PINS="3,4"))
    result = parse_annotations(proj, enabled_layers=[1])
    assert result.ok, result.errors
    (ls,) = _regulator(result).switch_path_legs
    hs = next(d for d in result.directives
              if isinstance(d, ResistorSpec) and d.designator == "Q1")
    assert _pad_names(hs.n) == {"3", "4"}
    assert _pad_names(ls.n) == {"3", "4"}


def test_powerstage_matches_discrete_fets():
    """A DrMOS and the same two FETs as separate PATH parts bind to the
    same model: same gain, cut, HS bridge and LS leg."""
    drmos = parse_annotations(_drmos_buck(), enabled_layers=[1])
    discrete = parse_annotations(_discrete_buck(), enabled_layers=[1])
    assert drmos.ok, drmos.errors
    assert discrete.ok, discrete.errors

    reg_a, reg_b = _regulator(drmos), _regulator(discrete)
    assert reg_a.gain == pytest.approx(reg_b.gain)
    assert reg_a.cut_resistance == pytest.approx(reg_b.cut_resistance)
    assert _nets(reg_a.in_p) == _nets(reg_b.in_p)
    assert _nets(reg_a.out_p) == _nets(reg_b.out_p)

    (leg_a,), (leg_b,) = reg_a.switch_path_legs, reg_b.switch_path_legs
    assert leg_a.kind == leg_b.kind
    assert leg_a.coeff == pytest.approx(leg_b.coeff)
    assert leg_a.resistance == pytest.approx(leg_b.resistance)
    assert (_nets(leg_a.p), _nets(leg_a.n)) == (_nets(leg_b.p), _nets(leg_b.n))

    hs_a = next(d for d in drmos.directives
                if isinstance(d, ResistorSpec) and d.designator == "Q1")
    hs_b = next(d for d in discrete.directives
                if isinstance(d, ResistorSpec) and d.designator == "Q_HS")
    assert hs_a.resistance == pytest.approx(hs_b.resistance)
    assert (_nets(hs_a.p), _nets(hs_a.n)) == (_nets(hs_b.p), _nets(hs_b.n))


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


def _no_half_stage(result) -> None:
    """A rejected POWERSTAGE leaves neither leg behind."""
    assert not any(isinstance(d, PathSpec) for d in result.directives)
    assert not any(isinstance(d, ResistorSpec) and d.designator == "Q1"
                   for d in result.directives)
    assert not _regulator(result).switch_path_legs


def test_powerstage_missing_ls_r_is_an_error():
    proj = _drmos_buck(drmos=_drmos_params(PDN_LS_R=None))
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("PDN_LS_R" in e for e in result.errors), result.errors
    _no_half_stage(result)


def test_powerstage_non_positive_ls_r_is_an_error():
    proj = _drmos_buck(drmos=_drmos_params(PDN_LS_R="0"))
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("PDN_LS_R must be positive" in e for e in result.errors), \
        result.errors
    _no_half_stage(result)


def test_powerstage_missing_hs_r_is_an_error():
    proj = _drmos_buck(drmos=_drmos_params(PDN_HS_R=None))
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("PDN_HS_R" in e for e in result.errors), result.errors
    _no_half_stage(result)


@pytest.mark.parametrize("net_key", ["PDN_VIN_NET", "PDN_PGND_NET"])
def test_powerstage_missing_net_is_an_error(net_key):
    proj = _drmos_buck(drmos=_drmos_params(**{net_key: None}))
    result = parse_annotations(proj, enabled_layers=[1])
    assert any(net_key in e for e in result.errors), result.errors
    _no_half_stage(result)


def test_powerstage_requires_a_buck_host():
    proj = _drmos_buck(topology="BOOST")
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("only supported on a BUCK host" in e for e in result.errors), \
        result.errors


def test_powerstage_pgnd_off_host_ground_is_an_error():
    """An LS leg whose PGND is not the host's ground must not fall back to a
    resistive bridge - that would short the switch node."""
    proj = _drmos_buck(drmos=_drmos_params(PDN_PGND_NET="PGND_ISO"),
                       pgnd_net=_PGND_ISO)
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("POWERSTAGE on Q1 (LS)" in e and "PDN_PGND_NET" in e
               for e in result.errors), result.errors
    assert not any(isinstance(d, ResistorSpec) and d.designator == "Q1"
                   and _PGND_ISO in _nets(d.p) | _nets(d.n)
                   for d in result.directives)


# ---------------------------------------------------------------------------
# Multiphase: one controller, N power stages + N inductors
# ---------------------------------------------------------------------------

# Nets: 0=GND 1=VIN 2=VOUT 3=VCC, then one switch node per phase from 4.
_MP_GND, _MP_VIN, _MP_VOUT, _MP_VCC = range(4)
_PHASES = ("SW_A", "SW_B", "SW_C")


def _mp_sw(k: int) -> int:
    return 4 + k


def _multiphase_buck(
    *,
    sw1_net: str = "SW_A,SW_B,SW_C",
    topology: str = "BUCK",
    inductors: tuple[int, ...] = (0, 1, 2),
    hs_only_phase: int | None = None,
    stages: int = 3,
):
    """J1 12 V ->  U2 controller; per phase k: DrMOS Qk (1 VIN, 2 SW_k,
    3 PGND, 4 VCC) and inductor Lk (SW_k -> VOUT); LOAD 30 A on VOUT.

    *inductors* lists the phase of each inductor (a phase may be missing or
    doubled), *stages* how many power stages are placed. *hs_only_phase*
    replaces that phase's DrMOS by a discrete HS
    FET PATH part with no low side."""
    sch = [
        _sch("J1", {"PDN_ROLE": "SOURCE", "PDN_V": "12",
                    "PDN_P_NET": "VIN", "PDN_N_NET": "GND"}, ("1", "2")),
        _sch("U2", {
            "PDN_ROLE": "REGULATOR", "PDN_REGULATOR_TYPE": "SMPS",
            "PDN_REGULATOR_EFFICIENCY": "1", "PDN_V": "1.2",
            "PDN_SMPS_TOPOLOGY": topology,
            "PDN_IN_P_NET": "VIN", "PDN_IN_N_NET": "GND",
            "PDN_OUT_P_NET": "VOUT", "PDN_OUT_N_NET": "GND",
            "PDN_SW1_NET": sw1_net,
        }, ("1", "2", "3", "4")),
        _sch("LOAD", {"PDN_ROLE": "SINK", "PDN_I": "30A",
                      "PDN_P_NET": "VOUT", "PDN_N_NET": "GND"}, ("1", "2")),
    ]
    pcb = [_pcb("J1", 0), _pcb("U2", 1), _pcb("LOAD", 2)]
    pads = [
        _pad(0, "1", _MP_VIN), _pad(0, "2", _MP_GND),
        _pad(1, "1", _MP_VIN), _pad(1, "2", _MP_GND),
        _pad(1, "3", _MP_VOUT), _pad(1, "4", _MP_GND),
        _pad(2, "1", _MP_VOUT), _pad(2, "2", _MP_GND),
    ]
    for k, sw in enumerate(_PHASES[:stages]):
        ci = len(pcb)
        if k == hs_only_phase:
            sch.append(_sch(f"Q{k + 1}", {
                "PDN_ROLE": "PATH", "PDN_R": "1.2m",
                "PDN_P_NET": "VIN", "PDN_N_NET": sw}, ("1", "2")))
            pads += [_pad(ci, "1", _MP_VIN), _pad(ci, "2", _mp_sw(k))]
        else:
            sch.append(_sch(f"Q{k + 1}", _drmos_params(PDN_SW_NET=sw),
                            ("1", "2", "3", "4")))
            pads += [_pad(ci, "1", _MP_VIN), _pad(ci, "2", _mp_sw(k)),
                     _pad(ci, "3", _MP_GND), _pad(ci, "4", _MP_VCC)]
        pcb.append(_pcb(f"Q{k + 1}", ci))
    for j, k in enumerate(inductors):
        ci = len(pcb)
        des = f"L{j + 1}"
        sch.append(_sch(des, {"PDN_ROLE": "PATH", "PDN_R": "0.25m"},
                        ("1", "2")))
        pads += [_pad(ci, "1", _mp_sw(k)), _pad(ci, "2", _MP_VOUT)]
        pcb.append(_pcb(des, ci))
    nets = tuple(RawNet(n) for n in ("GND", "VIN", "VOUT", "VCC", *_PHASES))
    return _minimal_proj(nets=nets, sch_components=tuple(sch),
                         pcb_components=tuple(pcb), pads=tuple(pads))


def test_multiphase_binds_master_cut_and_phase_legs():
    result = parse_annotations(_multiphase_buck(), enabled_layers=[1])
    assert result.ok, result.errors
    reg = _regulator(result)
    assert reg.sw_phase_nets == _PHASES
    assert reg.sw1_net == "SW_A"
    gain = 1.2 / 12.0
    assert reg.gain == pytest.approx(gain)

    # The master phase's inductor (L1, on SW_A) carries the element.
    assert reg.cut_resistance == pytest.approx(_DCR)
    assert _nets(reg.in_p) == {_mp_sw(0)}
    assert _nets(reg.out_p) == {_MP_VOUT}

    ls = [leg for leg in reg.switch_path_legs if leg.kind == "ls_in"]
    phase = [leg for leg in reg.switch_path_legs if leg.kind == "phase"]
    assert sorted(leg.designator for leg in ls) == ["Q1", "Q2", "Q3"]
    assert all(leg.coeff == pytest.approx(1.0 - gain) for leg in ls)
    assert sorted(leg.designator for leg in phase) == ["L2", "L3"]
    for leg in phase:
        assert leg.coeff == 1.0
        assert leg.resistance == pytest.approx(_DCR)
        assert _nets(leg.n) == {_MP_VOUT}
    assert {next(iter(_nets(leg.p))) for leg in phase} == {_mp_sw(1),
                                                           _mp_sw(2)}

    hs = [d for d in result.directives if isinstance(d, ResistorSpec)
          and d.designator.startswith("Q")]
    assert len(hs) == 3
    # Vin sense at the master phase's DrMOS.
    assert _nets(reg.vin_sense_p) == {_MP_VIN}
    assert {p.component_designator for p in reg.vin_sense_p.pins} == {"Q1"}
    assert not any("low-side" in w for w in result.warnings)


def test_multiphase_phase_without_inductor_is_an_error():
    result = parse_annotations(_multiphase_buck(inductors=(0, 1)),
                               enabled_layers=[1])
    assert any("phase SW_C has no inductor" in e for e in result.errors), \
        result.errors
    assert _regulator(result).cut_resistance is None


def test_multiphase_two_inductors_on_one_phase_is_an_error():
    result = parse_annotations(_multiphase_buck(inductors=(0, 1, 1, 2)),
                               enabled_layers=[1])
    assert any("phase SW_B of host U2 already has" in e
               for e in result.errors), result.errors


def test_single_phase_second_cut_still_rejected():
    result = parse_annotations(
        _multiphase_buck(sw1_net="SW_A", inductors=(0, 0)),
        enabled_layers=[1])
    assert any("only one output-side part per stage" in e
               for e in result.errors), result.errors


def test_multiphase_needs_buck_topology():
    result = parse_annotations(_multiphase_buck(topology="BOOST"),
                               enabled_layers=[1])
    assert any("multiphase switch nodes need PDN_SMPS_TOPOLOGY=BUCK" in e
               for e in result.errors), result.errors


def test_multiphase_duplicate_switch_node_is_an_error():
    result = parse_annotations(_multiphase_buck(sw1_net="SW_A,SW_B,sw_a"),
                               enabled_layers=[1])
    assert any("names a switch node more than once" in e
               for e in result.errors), result.errors


def test_multiphase_phase_without_low_side_warns():
    result = parse_annotations(_multiphase_buck(hs_only_phase=2),
                               enabled_layers=[1])
    assert result.ok, result.errors
    assert any("phase SW_C has no low-side leg" in w
               for w in result.warnings), result.warnings


def test_multiphase_lumped_solve_shares_current_equally():
    """Stamp the bound 2-phase model as a lumped circuit and solve it: each
    phase carries I_out / 2, each HS G x I_out / 2, each LS (1 - G) x I_out
    / 2, and the input draws G x I_out."""
    import numpy as np
    import scipy.sparse as sp

    from fypa.altium.annotations import regulator_input_gain
    from pdnsolver import problem as pp
    from pdnsolver.solver import setup_ground_node, stamp_network_into_system

    result = parse_annotations(
        _multiphase_buck(sw1_net="SW_A,SW_B", inductors=(0, 1), stages=2),
        enabled_layers=[1])
    assert result.ok, result.errors
    reg = _regulator(result)
    gain = reg.gain
    i_load = 20.0

    vin, gnd, sw_a, sw_b, vout = (pp.NodeID() for _ in range(5))
    sw_node = {_mp_sw(0): sw_a, _mp_sw(1): sw_b}
    src = pp.VoltageSource(p=vin, n=gnd, voltage=12.0)
    legs = []
    for leg in reg.switch_path_legs:
        if leg.kind == "ls_in":
            legs.append((gnd, sw_node[next(iter(_nets(leg.n)))], leg.coeff))
        else:
            legs.append((sw_node[next(iter(_nets(leg.p)))], vout, leg.coeff))
    element = pp.VoltageRegulator(
        v_p=vout, v_n=gnd, s_f=sw_a, s_t=gnd, voltage=reg.voltage,
        gain=gain, input_gain=regulator_input_gain(reg),
        switch_legs=tuple(legs),
    )
    hs_r = {sw_a: _HS_R, sw_b: _HS_R}
    elements = [src, element,
                pp.CurrentSource(f=vout, t=gnd, current=i_load)]
    elements += [pp.Resistor(a=vin, b=sw, resistance=r)
                 for sw, r in hs_r.items()]

    nodes = [vin, gnd, sw_a, sw_b, vout]
    idx = {n: i for i, n in enumerate(nodes)}
    extra = {src: len(nodes), element: len(nodes) + 1}
    n_total = len(nodes) + len(extra) + 1

    class _Indexer:
        node_to_global_index = idx
        extra_source_to_global_index = extra

    rows: list = []
    cols: list = []
    vals: list = []
    rhs = np.zeros(n_total)
    stamp_network_into_system(pp.Network(connections=[], elements=elements),
                              _Indexer(), rows, cols, vals, rhs)
    setup_ground_node(idx[gnd], n_total, rows, cols, vals, rhs)
    mat = sp.coo_matrix((vals, (rows, cols)),
                        shape=(n_total, n_total)).toarray()
    x = np.linalg.solve(mat, rhs)

    i_v = x[extra[element]]
    assert i_v == pytest.approx(i_load / 2)
    assert x[idx[vout]] == pytest.approx(1.2)
    for sw in (sw_a, sw_b):
        i_hs = (x[idx[vin]] - x[idx[sw]]) / _HS_R
        assert i_hs == pytest.approx(gain * i_load / 2, rel=1e-9)
    assert abs(x[extra[src]]) == pytest.approx(gain * i_load, rel=1e-9)


def test_adaptive_gain_retune_keeps_phase_legs_at_one():
    from types import SimpleNamespace

    from fypa.altium.loader import _replace_regulator_gains

    result = parse_annotations(_multiphase_buck(), enabled_layers=[1])
    assert result.ok, result.errors
    reg = _regulator(result)
    loaded = SimpleNamespace(annotations=result)
    _replace_regulator_gains(loaded, {(reg.designator, reg.channel_index): 0.12})
    new = _regulator(loaded.annotations)
    assert new.gain == pytest.approx(0.12)
    for leg in new.switch_path_legs:
        if leg.kind == "phase":
            assert leg.coeff == 1.0
        else:
            assert leg.coeff == pytest.approx(1.0 - 0.12)


# ---------------------------------------------------------------------------
# A PWM controller with no pin on VIN / VOUT (Session 4)
# ---------------------------------------------------------------------------
# A multiphase PWM controller drives DrMOS parts through PWM lines: it runs
# from its own VCC rail and senses VOUT on a separate net, so it has no pad
# on PDN_IN_P_NET / PDN_OUT_P_NET. The stage places those points instead.

_CTRL = 1  # the controller's PCB component index in every fixture here


def _rewire_controller(proj, remap: dict[int, int]):
    """Move the controller's pads from the nets in *remap* to other nets."""
    pads = tuple(
        dataclasses.replace(p, net_index=remap.get(p.net_index, p.net_index))
        if p.component_index == _CTRL else p
        for p in proj.pads
    )
    return dataclasses.replace(proj, pads=pads)


def _unannotate(proj, *designators: str):
    sch = tuple(
        dataclasses.replace(c, parameters={})
        if c.designator in designators else c
        for c in proj.sch_components
    )
    return dataclasses.replace(proj, sch_components=sch)


def _set_controller_params(proj, **params):
    """Set (or, with None, remove) parameters on controller U2."""
    def _edit(c):
        merged = {**c.parameters, **params}
        return dataclasses.replace(
            c, parameters={k: v for k, v in merged.items() if v is not None})
    sch = tuple(_edit(c) if c.designator == "U2" else c
                for c in proj.sch_components)
    return dataclasses.replace(proj, sch_components=sch)


def _stage_shape(result) -> tuple:
    """Everything the solve sees of a bound stage."""
    reg = _regulator(result)
    legs = tuple(sorted(
        (leg.designator, leg.kind, leg.coeff, frozenset(_nets(leg.p)),
         frozenset(_nets(leg.n)))
        for leg in reg.switch_path_legs))
    bridges = tuple(sorted(
        (d.designator, d.resistance) for d in result.directives
        if isinstance(d, ResistorSpec)))
    return (reg.gain, reg.cut_resistance, _nets(reg.in_p), _nets(reg.out_p),
            {(p.component_designator, p.pad_designator)
             for p in reg.vin_sense_p.pins}, legs, bridges)


def test_pinless_controller_binds_like_a_pinned_one():
    pinned = parse_annotations(_drmos_buck(), enabled_layers=[1])
    pinless = parse_annotations(
        _rewire_controller(_drmos_buck(), {_VIN: _VCC, _VOUT: _BOOT}),
        enabled_layers=[1])
    assert pinless.ok, pinless.errors
    assert _stage_shape(pinless) == _stage_shape(pinned)
    reg = _regulator(pinless)
    assert _nets(reg.in_p) == {_SW}
    assert _nets(reg.out_p) == {_VOUT}
    assert {p.component_designator for p in reg.vin_sense_p.pins} == {"Q1"}
    assert sum("taken from the external switch stage" in i
               for i in pinless.infos) == 2


def test_pinless_multiphase_controller_binds_like_a_pinned_one():
    pinned = parse_annotations(_multiphase_buck(), enabled_layers=[1])
    pinless = parse_annotations(
        _rewire_controller(_multiphase_buck(),
                           {_MP_VIN: _MP_VCC, _MP_VOUT: _MP_VCC}),
        enabled_layers=[1])
    assert pinless.ok, pinless.errors
    assert _stage_shape(pinless) == _stage_shape(pinned)


def test_pinless_controller_without_a_stage_is_refused():
    proj = _unannotate(
        _rewire_controller(_drmos_buck(), {_VIN: _VCC}), "Q1", "L1")
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("has no pin on PDN_IN_P_NET='VIN'" in e
               and "no external switch stage was bound" in e
               for e in result.errors), result.errors
    assert not any(isinstance(d, RegulatorSpec) for d in result.directives)


def test_pinless_controller_without_a_high_side_is_an_error():
    proj = _unannotate(
        _rewire_controller(_discrete_buck(), {_VIN: _VCC}), "Q_HS")
    result = parse_annotations(proj, enabled_layers=[1])
    assert any("no high-side part" in e for e in result.errors), \
        result.errors
    assert not any(isinstance(d, RegulatorSpec) for d in result.directives)


def test_controller_without_a_switch_stage_still_needs_its_pins():
    """No PDN_SW1_NET: an ordinary regulator, whose pins are the element."""
    proj = _unannotate(
        _rewire_controller(_drmos_buck(), {_VIN: _VCC}), "Q1", "L1")
    result = parse_annotations(
        _set_controller_params(proj, PDN_SW1_NET=None), enabled_layers=[1])
    assert any("component U2 has no pad on net 'VIN'" in e
               for e in result.errors), result.errors


def test_pinless_controller_unknown_net_keeps_the_original_error():
    proj = _rewire_controller(_drmos_buck(), {_VIN: _VCC})
    result = parse_annotations(
        _set_controller_params(proj, PDN_IN_P_NET="NO_SUCH_NET"),
        enabled_layers=[1])
    assert any("NO_SUCH_NET" in e for e in result.errors), result.errors
    assert not any("taken from the external switch stage" in i
                   for i in result.infos)


# ---------------------------------------------------------------------------
# No PathSpec ever reaches the solver
# ---------------------------------------------------------------------------
# The loader has no element for a PathSpec ("TypeError: Unknown directive
# type: PathSpec"), so every failure to bind must drop it, with an error.

@pytest.mark.parametrize("make", [
    # The controller is not a REGULATOR at all (unannotated).
    lambda: _set_controller_params(_drmos_buck(), PDN_ROLE=None),
    # The controller fails to parse (no PDN_V).
    lambda: _set_controller_params(_drmos_buck(), PDN_V=None),
    # The controller has a pin missing and no SW1_NET to excuse it.
    lambda: _set_controller_params(
        _rewire_controller(_drmos_buck(), {_VIN: _VCC}), PDN_SW1_NET=None),
    lambda: _drmos_buck(topology="BOOST"),
    lambda: _multiphase_buck(inductors=(0, 1)),
])
def test_unbound_stage_parts_never_reach_the_solver(make):
    result = parse_annotations(make(), enabled_layers=[1])
    assert result.errors
    assert not any(isinstance(d, PathSpec) for d in result.directives)



# ---------------------------------------------------------------------------
# Topology map: an external-FET stage is drawn as its regulator block
# ---------------------------------------------------------------------------
# After binding, the regulator's IN_P sits on the master switch node, the
# high sides are SERIES bridges VIN -> SW_k and the other phases live inside
# the regulator, so the map drew U2 fed from SW_A with SW_B / SW_C dead-ending.

def _stage_metadata(proj):
    from fypa.altium.loader import LoadedProject, build_solve_metadata

    result = parse_annotations(proj, enabled_layers=[1])
    assert result.ok, result.errors
    return build_solve_metadata(LoadedProject(proj, result), None)


def _map_ports(md) -> dict[str, str]:
    from fypa.topology import build_topology_model
    from fypa.topology.report import topology_wiring_report

    model = build_topology_model(md, layout="rows")
    return {p["ref"]: p["net"]
            for p in topology_wiring_report(model)["ports"]}


def _md_regulator(md) -> dict:
    return next(d for d in md["directives"] if d["role"] == "REGULATOR")


def test_metadata_exports_the_stage_per_phase():
    reg = _md_regulator(_stage_metadata(_multiphase_buck()))
    stage = reg["external_stage"]
    assert stage["phases"] == [
        {"sw_net": "SW_A", "parts": ["Q1", "L1"]},
        {"sw_net": "SW_B", "parts": ["Q2", "L2"]},
        {"sw_net": "SW_C", "parts": ["Q3", "L3"]},
    ]
    assert stage["sw_nets"] == ["SW_A", "SW_B", "SW_C"]
    assert {p["net"] for p in stage["in_terminal"]["pins"]} == {"VIN"}
    # The solve metadata other tabs read is unchanged: IN_P is the switch node.
    assert {p["net"] for p in reg["terminals"]["IN_P"]["pins"]} == {"SW_A"}


def test_multiphase_stage_is_one_regulator_block_on_the_map():
    from fypa.topology.metadata.tooltips import directive_tooltip_lines
    from fypa.topology.rows import directive_value_text

    md = _stage_metadata(_multiphase_buck())
    ports = _map_ports(md)
    assert ports["U2.IN_P"] == "VIN"
    assert ports["U2.OUT_P"] == "VOUT"
    assert not any(net.startswith("SW_") for net in ports.values())
    assert not any(ref.startswith("Q") for ref in ports)
    reg = _md_regulator(md)
    assert directive_value_text(reg).startswith("BUCK 3-phase")
    assert "3 phases: Q1/L1, Q2/L2, Q3/L3" in directive_tooltip_lines(reg)


@pytest.mark.parametrize("make, parts", [
    (_drmos_buck, "Q1, L1"),
    (_discrete_buck, "Q_HS, Q_LS, L1"),
])
def test_single_phase_stage_is_one_regulator_block_on_the_map(make, parts):
    from fypa.topology.metadata.tooltips import directive_tooltip_lines

    md = _stage_metadata(make())
    ports = _map_ports(md)
    assert ports["U2.IN_P"] == "VIN"
    assert "SW" not in ports.values()
    assert f"stage: {parts}" in directive_tooltip_lines(_md_regulator(md))


def test_fold_leaves_metadata_without_a_stage_alone():
    from fypa.topology.metadata.stages import fold_external_stages

    md = {"directives": [{"role": "RESISTOR", "designator": "R1",
                          "terminals": {}}],
          "net_canonical": {}, "annotation_errors": []}
    assert fold_external_stages(md) is md


# ---------------------------------------------------------------------------
# One controller, two output rails (PDN1_ / PDN2_), one DrMOS per rail
# ---------------------------------------------------------------------------

# Nets: 0=GND 1=VIN 2=SW1 3=V1 4=SW2 5=V2 6=VCC
_DR_NETS = tuple(RawNet(n) for n in ("GND", "VIN", "SW1", "V1", "SW2", "V2", "VCC"))
_D_GND, _D_VIN, _D_SW1, _D_V1, _D_SW2, _D_V2, _D_VCC = range(7)


def _rail(i: int, volts: str, sw: str, out: str) -> dict:
    return {f"PDN{i}_ROLE": "REGULATOR", f"PDN{i}_REGULATOR_TYPE": "SMPS",
            f"PDN{i}_REGULATOR_EFFICIENCY": "0.9", f"PDN{i}_V": volts,
            f"PDN{i}_SMPS_TOPOLOGY": "BUCK",
            f"PDN{i}_IN_P_NET": "VIN", f"PDN{i}_IN_N_NET": "GND",
            f"PDN{i}_OUT_P_NET": out, f"PDN{i}_OUT_N_NET": "GND",
            f"PDN{i}_SW1_NET": sw}


def _dual_rail_buck(q1_host: str | None = None, q2_host: str | None = None,
                    *, pinned: bool = True, u1_extra: dict | None = None):
    """U1 runs two bucks: rail 1 (Q1, L1, SW1 -> V1 1.2 V) and rail 2
    (Q2, L2, SW2 -> V2 3.3 V). ``pinned=False``: U1 has no pin on V1 / V2."""
    def drmos(sw: str, host: str | None) -> dict:
        return _drmos_params(PDN_SW_NET=sw, PDN_SMPS_HOST=host)

    sch = (
        _sch("J1", {"PDN_ROLE": "SOURCE", "PDN_V": "12",
                    "PDN_P_NET": "VIN", "PDN_N_NET": "GND"}, ("1", "2")),
        _sch("U1", {**_rail(1, "1.2", "SW1", "V1"), **_rail(2, "3.3", "SW2", "V2"),
                    **(u1_extra or {})},
             tuple(str(i) for i in range(1, 7))),
        _sch("Q1", drmos("SW1", q1_host), ("1", "2", "3")),
        _sch("Q2", drmos("SW2", q2_host), ("1", "2", "3")),
        _sch("L1", {"PDN_ROLE": "PATH", "PDN_R": "0.25m"}, ("1", "2")),
        _sch("L2", {"PDN_ROLE": "PATH", "PDN_R": "0.25m"}, ("1", "2")),
        _sch("LD1", {"PDN_ROLE": "SINK", "PDN_I": "10A",
                     "PDN_P_NET": "V1", "PDN_N_NET": "GND"}, ("1", "2")),
        _sch("LD2", {"PDN_ROLE": "SINK", "PDN_I": "5A",
                     "PDN_P_NET": "V2", "PDN_N_NET": "GND"}, ("1", "2")),
    )
    names = ["J1", "U1", "Q1", "Q2", "L1", "L2", "LD1", "LD2"]
    pcb = tuple(_pcb(d, i) for i, d in enumerate(names))
    u1 = ((_D_VIN, _D_GND, _D_V1, _D_V2, _D_SW1, _D_SW2) if pinned
          else (_D_VIN, _D_GND, _D_VCC, _D_VCC, _D_SW1, _D_SW2))
    pads = (
        _pad(0, "1", _D_VIN), _pad(0, "2", _D_GND),
        *(_pad(1, str(i), net) for i, net in enumerate(u1, start=1)),
        _pad(2, "1", _D_VIN), _pad(2, "2", _D_SW1), _pad(2, "3", _D_GND),
        _pad(3, "1", _D_VIN), _pad(3, "2", _D_SW2), _pad(3, "3", _D_GND),
        _pad(4, "1", _D_SW1), _pad(4, "2", _D_V1),
        _pad(5, "1", _D_SW2), _pad(5, "2", _D_V2),
        _pad(6, "1", _D_V1), _pad(6, "2", _D_GND),
        _pad(7, "1", _D_V2), _pad(7, "2", _D_GND),
    )
    return _minimal_proj(nets=_DR_NETS, sch_components=sch,
                         pcb_components=pcb, pads=pads)


def _stages_by_rail(result) -> dict[int | None, tuple[str, ...]]:
    return {d.channel_index: tuple(d.stage_parts) for d in result.directives
            if isinstance(d, RegulatorSpec)}


@pytest.mark.parametrize("pinned", [True, False])
@pytest.mark.parametrize("q1_host, q2_host", [
    (None, None),          # bound by switch node
    ("U1", "U1"),          # the part names every rail; the switch node picks
    ("U1#1", "U1#2"),      # the channel named outright
    ("u1#1", " U1#2 "),    # case and spaces as typed in Altium
])
def test_dual_rail_controller_binds_each_drmos_to_its_rail(
        q1_host, q2_host, pinned):
    result = parse_annotations(_dual_rail_buck(q1_host, q2_host, pinned=pinned),
                               enabled_layers=[1])
    assert result.ok, result.errors
    assert _stages_by_rail(result) == {1: ("Q1", "L1"), 2: ("Q2", "L2")}


def test_dual_rail_host_naming_the_wrong_rail_is_an_error():
    """Q1 sits on SW1 (rail 1) but names rail 2: refuse, never bind it to a
    switch node that is not its own."""
    result = parse_annotations(_dual_rail_buck("U1#2", None), enabled_layers=[1])
    assert not result.ok
    assert any("Q1" in e for e in result.errors), result.errors
    assert "Q1" not in _stages_by_rail(result).get(2, ())


def test_dual_rail_host_naming_a_missing_channel_is_an_error():
    result = parse_annotations(_dual_rail_buck("U1#3", None), enabled_layers=[1])
    assert any("PDN_SMPS_HOST='U1#3' does not match any REGULATOR" in e
               for e in result.errors), result.errors


def test_host_rail_skipped_by_its_own_error_says_so():
    """Rail 1 fails its own parse (sense part not on V1). Q1 names U1#1
    correctly, so its error points at rail 1's error, not at the name."""
    result = parse_annotations(
        _dual_rail_buck("U1#1", "U1#2", u1_extra={"PDN1_SENSE_DES": "LD2"}),
        enabled_layers=[1])
    assert any(e.startswith("REGULATOR on U1#1") for e in result.errors)
    q1 = [e for e in result.errors if "PDN_SMPS_HOST='U1#1'" in e]
    assert q1 and all("skipped by its own error" in e for e in q1), q1
    assert not any("does not match" in e for e in q1)
    assert _stages_by_rail(result) == {2: ("Q2", "L2")}


def test_dual_rail_stages_stay_apart_on_the_map():
    md = _stage_metadata(_dual_rail_buck())
    ports = _map_ports(md)
    assert ports["U1.OUT_P1"] == "V1"
    assert ports["U1.OUT_P2"] == "V2"
    assert not any(net.startswith("SW") for net in ports.values())
    phases = {d["channel_index"]: d["external_stage"]["phases"]
              for d in md["directives"] if d["role"] == "REGULATOR"}
    assert phases == {1: [{"sw_net": "SW1", "parts": ["Q1", "L1"]}],
                      2: [{"sw_net": "SW2", "parts": ["Q2", "L2"]}]}
