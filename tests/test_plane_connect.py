"""How a through feature joins a same-net internal plane: Relief, Direct or
No Connect.

The plane sheet is built by FYPA (Altium planes are negative copper), and it
used to thermal-relieve every same-net via and pad whatever the PlaneConnect
rules said, so a Direct-connect via fed the plane through four spokes. Altium
stores the style its rules resolve to on every via and through pad; the
sheet now follows it.

Sizes follow Altium's plane padstack (as its own IPC-2581 export draws it):
a through feature has no pad on a negative plane, so the relief starts at
the drill hole + the PlaneConnect Expansion and the anti-pad is the drill
hole + the plane clearance.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import shapely.geometry as sg

from fypa.altium import extract as X
from fypa.altium.extract import (
    PLANE_DIRECT,
    PLANE_NO_CONNECT,
    PLANE_RELIEF,
    ExtractedProject,
    Pt2D,
    RawNet,
    RawStackupLayer,
    RawVia,
)
from fypa.altium_geometry import build_net_layer_shapes, clear_net_layer_bucket_cache

GND, SIG = 0, 1
PLANE = 39
REPO_ROOT = Path(__file__).resolve().parent.parent
SANDBOX = REPO_ROOT / "ExampleDesigns" / "Sandbox" / "Sandbox.PrjPcb"
PAD_R, GAP = 0.3, 0.2
HOLE_R, EXP, CLR = 0.15, 0.2, 0.25


def _rect(x0, y0, x1, y1):
    return tuple(Pt2D(x, y) for x, y in ((x0, y0), (x1, y0), (x1, y1), (x0, y1)))


def _proj(*vias, **overrides) -> ExtractedProject:
    stackup = (
        RawStackupLayer(layer_id=1, name="Top", copper_thickness_mm=0.035,
                        dielectric_thickness_mm=0.2, next_layer_id=PLANE,
                        is_plane=False, plane_net_name=None, mech_enabled=True),
        RawStackupLayer(layer_id=PLANE, name="GND", copper_thickness_mm=0.035,
                        dielectric_thickness_mm=0.2, next_layer_id=32,
                        is_plane=True, plane_net_name="GND", mech_enabled=True),
        RawStackupLayer(layer_id=32, name="Bottom", copper_thickness_mm=0.035,
                        dielectric_thickness_mm=0.0, next_layer_id=0,
                        is_plane=False, plane_net_name=None, mech_enabled=True),
    )
    base = {
        "prjpcb_path": Path("s.PrjPcb"), "pcbdoc_path": Path("s.PcbDoc"),
        "tracks": (), "arcs": (), "pads": (), "regions": (),
        "shape_based_regions": (), "fills": (), "pcb_components": (),
        "nets": (RawNet("GND"), RawNet("SIG")),
        "stackup": stackup, "sch_components": (),
        "board_outline": _rect(0, 0, 20, 10),
        "vias": tuple(vias),
        "plane_clearance_mm": CLR, "plane_relief_air_gap_mm": GAP,
        "plane_relief_expansion_mm": EXP,
        "plane_relief_conductor_width_mm": 0.15, "plane_relief_entries": 4,
    }
    base.update(overrides)
    return ExtractedProject(**base)


def _via(x, style, net=GND, pad_r=PAD_R, **kw):
    return RawVia(Pt2D(x, 5), 2 * pad_r, 2 * HOLE_R, 1, 32, net,
                  plane_connect_style=style, **kw)


def _plane(proj):
    clear_net_layer_bucket_cache()
    shapes = build_net_layer_shapes(proj, proj.enabled_copper_layer_ids(),
                                    include_vias=True)
    return shapes.get((PLANE, GND), sg.MultiPolygon())


def _ring_copper(plane, x) -> float:
    """Copper fraction of the relief air-gap ring around the via at (x, 5):
    from the drill hole + expansion out by the air gap."""
    return _annulus_copper(plane, x, HOLE_R + EXP, HOLE_R + EXP + GAP)


def _annulus_copper(plane, x, r_in, r_out) -> float:
    c = sg.Point(x, 5)
    ring = c.buffer(r_out, quad_segs=64).difference(c.buffer(r_in, quad_segs=64))
    return plane.intersection(ring).area / ring.area


def _clearance_copper(plane, x, clearance=CLR) -> float:
    """Copper inside the anti-pad (just inside it: its polygon facets cut
    ~0.02 mm in)."""
    hole = sg.Point(x, 5).buffer(HOLE_R + clearance - 0.02)
    return plane.intersection(hole).area


# --- plane geometry ------------------------------------------------------------

def test_each_style_on_one_plane():
    plane = _plane(_proj(_via(3, PLANE_DIRECT), _via(8, PLANE_RELIEF),
                         _via(13, PLANE_NO_CONNECT)))
    assert _ring_copper(plane, 3) == pytest.approx(1.0)
    assert 0.1 < _ring_copper(plane, 8) < 0.6           # four spokes
    # Inside the relief the plane copper reaches the barrel.
    assert _annulus_copper(plane, 8, HOLE_R, HOLE_R + EXP - 0.01) == (
        pytest.approx(1.0))
    assert _clearance_copper(plane, 13) == 0.0
    # Direct and relief vias land on plane copper; the no-connect via has no
    # copper (not even its own disc) on the plane, so nothing couples to it.
    assert plane.covers(sg.Point(3, 5)) and plane.covers(sg.Point(8, 5))
    assert not plane.intersects(sg.Point(13, 5))


def test_unknown_style_uses_the_board_fallback():
    vias = (_via(3, None), _via(8, None))
    assert _ring_copper(_plane(_proj(*vias)), 3) < 0.6
    direct = _plane(_proj(*vias, plane_via_connect_style=PLANE_DIRECT))
    assert _ring_copper(direct, 3) == pytest.approx(1.0)
    assert _ring_copper(direct, 8) == pytest.approx(1.0)


def test_foreign_via_gets_the_clearance_whatever_its_style():
    plane = _plane(_proj(_via(10, PLANE_DIRECT, net=SIG)))
    assert _clearance_copper(plane, 10) == 0.0
    # The anti-pad is the drill hole + clearance, not the pad + clearance.
    assert _annulus_copper(plane, 10, HOLE_R + CLR + 0.02, PAD_R + CLR) == (
        pytest.approx(1.0))


def test_no_pad_or_via_copper_on_a_plane():
    """A via pad bigger than the relief must not bridge its air gap, and a
    foreign via leaves no island of its own net inside the anti-pad."""
    big = _plane(_proj(_via(8, PLANE_RELIEF, pad_r=1.0)))
    assert 0.1 < _ring_copper(big, 8) < 0.6
    clear_net_layer_bucket_cache()
    proj = _proj(_via(10, PLANE_RELIEF, net=SIG))
    shapes = build_net_layer_shapes(proj, proj.enabled_copper_layer_ids(),
                                    include_vias=True)
    assert (PLANE, SIG) not in shapes
    assert (1, SIG) in shapes and (32, SIG) in shapes


def test_via_own_expansion_and_clearance():
    plane = _plane(_proj(_via(5, PLANE_RELIEF, plane_relief_expansion_mm=0.5),
                         _via(12, PLANE_DIRECT, net=SIG,
                              plane_clearance_mm=0.6)))
    assert _annulus_copper(plane, 5, HOLE_R + 0.5 + 0.02,
                           HOLE_R + 0.5 + GAP - 0.02) < 0.6
    assert _annulus_copper(plane, 5, HOLE_R, HOLE_R + 0.48) == (
        pytest.approx(1.0))
    assert _clearance_copper(plane, 12, 0.6) == 0.0


def test_slot_drill_footprint():
    from fypa.altium_geometry import _drill_footprint
    slot = SimpleNamespace(hole_shape=2, hole_mm=0.5, slot_length_mm=1.5,
                           slot_rotation_deg=90.0, rotation_deg=0.0,
                           center=Pt2D(2.0, 3.0))
    minx, miny, maxx, maxy = _drill_footprint(slot, False, None).bounds
    assert (maxx - minx, maxy - miny) == (pytest.approx(0.5, abs=1e-6),
                                          pytest.approx(1.5, abs=1e-6))
    assert ((minx + maxx) / 2, (miny + maxy) / 2) == (
        pytest.approx(2.0), pytest.approx(3.0))


def test_via_relief_sizes_come_from_the_via_rule():
    wide = _plane(_proj(_via(8, PLANE_RELIEF),
                        plane_via_relief=(GAP, 0.3, 4)))
    narrow = _plane(_proj(_via(8, PLANE_RELIEF)))
    assert _ring_copper(wide, 8) > 1.5 * _ring_copper(narrow, 8)


def test_all_relief_board_is_unchanged():
    """No style anywhere (or all Relief): the sheet the old code built."""
    a = _plane(_proj(_via(3, None), _via(8, None)))
    b = _plane(_proj(_via(3, PLANE_RELIEF), _via(8, PLANE_RELIEF)))
    assert a.symmetric_difference(b).area == pytest.approx(0.0, abs=1e-12)


def test_connection_counts_and_report_row():
    from fypa.altium_geometry import plane_via_connection_counts
    from fypa.viewer.tabs.properties import _plane_connection_summary
    proj = _proj(_via(3, PLANE_DIRECT), _via(8, PLANE_RELIEF),
                 _via(11, PLANE_RELIEF), _via(13, PLANE_NO_CONNECT),
                 _via(16, PLANE_DIRECT, net=SIG))     # not the plane's net
    counts = plane_via_connection_counts(proj)
    assert counts == {"direct": 1, "relief": 2, "no_connect": 1}
    assert _plane_connection_summary(counts) == (
        "direct 1 &middot; relief 2 &middot; no connect 1")
    assert _plane_connection_summary(None) == "-"
    assert _plane_connection_summary(
        {"direct": 0, "relief": 0, "no_connect": 0}) == "-"


# --- reading the rules and records ----------------------------------------------

@pytest.mark.parametrize(("value", "code"), [
    ("Relief", PLANE_RELIEF), ("Direct", PLANE_DIRECT),
    ("NoConnect", PLANE_NO_CONNECT), ("No Connect", PLANE_NO_CONNECT),
    (0, PLANE_NO_CONNECT), (1, PLANE_RELIEF), (2, PLANE_DIRECT),
    (3, None), ("bogus", None), (None, None)])
def test_style_codes(value, code):
    assert X._plane_style_code(value) == code


def _cs(style, gap="10mil", width="10mil", entries="4"):
    return SimpleNamespace(connect_style=style, relief_air_gap=gap,
                           relief_conductor_width=width,
                           relief_entries=entries)


def _rule(priority, scope, **settings):
    return SimpleNamespace(
        rule_kind="PlaneConnect", enabled=True, priority=priority,
        scope1=SimpleNamespace(is_all=scope == "All"),
        scope1_expression=scope, connect_settings=settings)


def test_rules_in_priority_order():
    pcb = SimpleNamespace(rules=[
        _rule(2, "All", DEFAULT=_cs("Relief", "12mil", "8mil", "2")),
        _rule(1, "(AsMM(ViaDiameter) = 1.27)", DEFAULT=_cs("Direct")),
    ])
    r = X._extract_plane_rules(pcb)
    # The scoped Direct rule is resolved per via by Altium; the fallback is
    # the All rule, and the relief sizes are the relief rule's.
    assert (r["pad_style"], r["via_style"]) == (PLANE_RELIEF, PLANE_RELIEF)
    assert r["via_relief"] == pytest.approx((0.3048, 0.2032, 2))
    assert (r["air_gap_mm"], r["conductor_mm"], r["entries"]) == pytest.approx(
        (0.3048, 0.2032, 2))


def test_via_block_of_an_all_rule():
    pcb = SimpleNamespace(rules=[_rule(
        1, "All", DEFAULT=_cs("Relief"), VIA=_cs("Direct"))])
    r = X._extract_plane_rules(pcb)
    assert (r["pad_style"], r["via_style"]) == (PLANE_RELIEF, PLANE_DIRECT)


def test_no_rules_is_altium_default():
    r = X._extract_plane_rules(SimpleNamespace(rules=[]))
    assert (r["pad_style"], r["via_style"]) == (PLANE_RELIEF, PLANE_RELIEF)
    assert r["via_relief"] == pytest.approx((0.254, 0.254, 4))


def _pad(valid, style=2):
    return SimpleNamespace(
        plane_connection_style=style, cache_plane_connection_valid=valid,
        cache_relief_air_gap=120000, cache_relief_air_gap_valid=valid,
        cache_relief_conductor_width=80000,
        cache_relief_conductor_width_valid=valid,
        cache_relief_entries=2, cache_relief_entries_valid=valid)


def test_expansion_and_clearance_are_read():
    via = SimpleNamespace(power_plane_relief_expansion=150000,
                          power_plane_clearance=0)
    assert X._positive_iu_mm(via.power_plane_relief_expansion) == (
        pytest.approx(0.381))
    assert X._positive_iu_mm(via.power_plane_clearance) is None
    pad = _pad(1)
    pad.cache_power_plane_relief_expansion = 100000
    pad.cache_power_plane_relief_expansion_valid = 1
    pad.cache_power_plane_clearance = 120000
    got = X._pad_plane_connect(pad)
    assert got["plane_relief_expansion_mm"] == pytest.approx(0.254)
    assert got["plane_clearance_mm"] == pytest.approx(0.3048)
    pad.cache_power_plane_relief_expansion_valid = 0
    assert "plane_relief_expansion_mm" not in X._pad_plane_connect(pad)


def test_pad_cache_is_used_only_when_valid():
    assert X._pad_plane_connect(_pad(1)) == {
        "plane_connect_style": PLANE_DIRECT,
        "plane_relief": pytest.approx((0.3048, 0.2032, 2))}
    assert X._pad_plane_connect(_pad(2))["plane_connect_style"] == PLANE_DIRECT
    assert X._pad_plane_connect(_pad(0)) == {}


# --- the Sandbox example (rule PlaneConnect_DC: 1.27 mm vias Direct) ------------

@pytest.fixture(scope="module")
def sandbox():
    pytest.importorskip("altium_monkey")
    if not SANDBOX.exists():
        pytest.skip(f"example design not present: {SANDBOX}")
    from fypa.altium.loader import load_project
    return load_project(SANDBOX)


def test_sandbox_direct_vias_are_solid_in_the_gnd_plane(sandbox):
    e = sandbox.extracted
    direct = [v for v in e.vias if v.plane_connect_style == PLANE_DIRECT]
    assert len(direct) == 2
    assert all(abs(v.diameter_mm - 1.27) < 1e-6 for v in direct)
    assert all(v.plane_connect_style == PLANE_RELIEF for v in e.vias
               if v not in direct)
    gnd = [i for i, n in enumerate(e.nets) if n.name == "GND"][0]
    lid = [s.layer_id for s in e.stackup
           if s.is_plane and s.plane_net_name == "GND"][0]
    clear_net_layer_bucket_cache()
    plane = build_net_layer_shapes(e, e.enabled_copper_layer_ids(),
                                   include_vias=True)[(lid, gnd)]
    for v in direct:
        c = sg.Point(v.center.x, v.center.y)
        r = v.diameter_mm / 2
        ring = c.buffer(r + e.plane_relief_air_gap_mm).difference(c.buffer(r))
        assert plane.intersection(ring).area == pytest.approx(ring.area,
                                                              rel=1e-6)


def test_sandbox_relief_pads_match_altium_sizes(sandbox):
    """GND through pads, 0.2 mm hole, Expansion 20 mil, air gap 10 mil: the
    gap ring runs from r = 0.1 + 0.508 to 0.1 + 0.508 + 0.254 mm, and the
    plane is solid between the barrel and the ring."""
    e = sandbox.extracted
    gnd = [i for i, n in enumerate(e.nets) if n.name == "GND"][0]
    lid = [s.layer_id for s in e.stackup
           if s.is_plane and s.plane_net_name == "GND"][0]
    relief = [p for p in e.pads if p.is_through_hole and p.net_index == gnd]
    assert len(relief) == 22
    assert all(p.plane_connect_style == PLANE_RELIEF for p in relief)
    clear_net_layer_bucket_cache()
    plane = build_net_layer_shapes(e, e.enabled_copper_layer_ids(),
                                   include_vias=True)[(lid, gnd)]
    for v in relief:
        assert v.plane_relief_expansion_mm == pytest.approx(0.508)
        c = sg.Point(v.center.x, v.center.y)
        r0 = v.hole_mm / 2 + 0.508
        inner = c.buffer(r0 - 0.01).difference(c.buffer(v.hole_mm / 2))
        gap = c.buffer(r0 + 0.254 - 0.01).difference(c.buffer(r0 + 0.01))
        assert plane.intersection(inner).area == pytest.approx(inner.area,
                                                               rel=1e-3)
        assert 0.1 < plane.intersection(gap).area / gap.area < 0.6


def _solve_via_currents(force_relief: bool) -> tuple[dict, dict]:
    """Solve the Sandbox (optionally with its Direct vias forced back to
    Relief, the model before PlaneConnect was read) and return
    ``({(x, y): via current}, plane_via_connections)``."""
    import dataclasses

    from fypa import cli
    from fypa.altium.loader import load_project
    from fypa.solution_sampling import SolutionSampler, compute_via_rows

    clear_net_layer_bucket_cache()
    loaded = load_project(SANDBOX)
    if force_relief:
        e = loaded.extracted
        loaded.extracted = dataclasses.replace(e, vias=tuple(
            dataclasses.replace(v, plane_connect_style=PLANE_RELIEF)
            if v.plane_connect_style == PLANE_DIRECT else v for v in e.vias))
    args = SimpleNamespace(mesh_angle=20.0, mesh_size=0.6,
                           adaptive_regulator_gain=False)
    sol, md = cli._solve_loaded(loaded, args)
    clear_net_layer_bucket_cache()
    rows = compute_via_rows(SolutionSampler(sol, md))
    return ({(round(r["x_mm"], 2), round(r["y_mm"], 2)): abs(r["current"])
             for r in rows}, md["plane_via_connections"])


def test_sandbox_solve_direct_vias_take_more_plane_current(sandbox):
    """End to end: a Direct join is a lower resistance into the plane than
    the four relief spokes, so the two Direct GND vias carry more of the
    GND return than they did under the old (all-relief) model, while the
    relief vias on the P1V rails are unchanged."""
    direct, joins = _solve_via_currents(force_relief=False)
    relief, old_joins = _solve_via_currents(force_relief=True)
    assert joins == {"direct": 2, "relief": 0, "no_connect": 0}
    assert old_joins == {"direct": 0, "relief": 2, "no_connect": 0}
    gnd_vias = [(round(v.center.x, 2), round(v.center.y, 2))
                for v in sandbox.extracted.vias
                if v.plane_connect_style == PLANE_DIRECT]
    assert len(gnd_vias) == 2
    for key in gnd_vias:
        assert direct[key] > 1.1 * relief[key], key
    for key in set(direct) - set(gnd_vias):
        assert direct[key] == pytest.approx(relief[key], rel=1e-4), key
