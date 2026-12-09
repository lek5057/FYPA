"""SMPS stage binding - connect PATH and FREEWHEEL elements to REGULATOR hosts.

Called by :func:`fypa.altium.annotations.parse_annotations` after the main
parse loop to replace :class:`PathSpec` directives with :class:`ResistorSpec`
(high-side bridges) and :class:`SwitchPathLeg` entries on the host
:class:`RegulatorSpec`, and each :class:`FreewheelSpec` (a non-synchronous
buck's catch diode) with a ``"freewheel"`` :class:`SwitchPathLeg`.
"""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import replace

from fypa.altium.annotations import (
    AnnotationResult,
    FreewheelSpec,
    PathSpec,
    RegulatorSpec,
    ResistorSpec,
    SwitchPathLeg,
    TerminalSpec,
    _append_error_once,
    _channel_label,
    _net_indices_by_name,
)
from fypa.altium.extract import ExtractedProject, NO_NET

log = logging.getLogger(__name__)

# Topologies that support external-FET PATH binding.
_BINDABLE_TOPOLOGIES: frozenset[str] = frozenset(
    {
        "BUCK",
        "BOOST",
        "BUCKBOOST",
    }
)


# ---------------------------------------------------------------------------
# Net helpers
# ---------------------------------------------------------------------------


def _net_index_set(
    proj: ExtractedProject,
    net_name: str | None,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """Resolve a net name to the set of remapped net indices."""
    if not net_name:
        return frozenset()
    indices = _net_indices_by_name(proj, net_name.strip())
    if net_remap:
        indices = [net_remap.get(i, i) for i in indices]
    return frozenset(i for i in indices if i != NO_NET)


def _terminal_net_indices(
    term: TerminalSpec,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """Net indices reachable from *term*'s pins (after remap)."""
    out: set[int] = set()
    for pin in term.pins:
        idx = pin.net_index
        if net_remap:
            idx = net_remap.get(idx, idx)
        if idx != NO_NET:
            out.add(idx)
    return frozenset(out)


def _port_net_indices(
    term: TerminalSpec,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """Net indices of a regulator terminal. A deferred terminal (an external
    stage's controller with no pin on IN_P / OUT_P) has no pads yet, only
    the net its annotation named."""
    if term.is_empty:
        return _net_index_set(proj, term.requested_net, net_remap)
    return _terminal_net_indices(term, net_remap)


def _spec_pad_net_indices(
    spec: PathSpec | ResistorSpec,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """All net indices a two-terminal spec's pads sit on (after remap)."""
    return _terminal_net_indices(spec.p, net_remap) | _terminal_net_indices(
        spec.n,
        net_remap,
    )


def _sw1_names(reg: RegulatorSpec) -> tuple[str, ...]:
    """Every phase's SW1 switch-node name, master first (one for a
    single-phase stage, none when SW1_NET is unset)."""
    if reg.sw_phase_nets:
        return reg.sw_phase_nets
    return (reg.sw1_net,) if reg.sw1_net else ()


def _split_at_out_p(
    spec: PathSpec,
    out_p_nets: frozenset[int],
    net_remap: dict[int, int] | None,
) -> tuple[TerminalSpec, TerminalSpec]:
    """``(switch-node side, OUT_P side)`` terminals of a cut part."""
    if _terminal_net_indices(spec.p, net_remap) & out_p_nets:
        return spec.n, spec.p
    return spec.p, spec.n


# ---------------------------------------------------------------------------
# Host identification
# ---------------------------------------------------------------------------


def _regulator_stage_nets(
    reg: RegulatorSpec,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """Non-GND net indices declared by a regulator's terminals and SW nets.

    Used for host matching: a PATH part's pad nets must intersect these.
    GND (index 0 by convention, but we filter any net whose *name* is a
    common ground label) is excluded so ground planes don't cause false
    matches.
    """
    gnd_names = frozenset({"GND", "AGND", "DGND", "PGND", "VSS", "AVSS"})
    nets: set[int] = set()
    for term in (reg.out_p, reg.out_n, reg.in_p, reg.in_n):
        nets |= _port_net_indices(term, proj, net_remap)
    for sw_name in (*_sw1_names(reg), reg.sw2_net):
        nets |= _net_index_set(proj, sw_name, net_remap)
    # Filter ground nets by name.
    filtered: set[int] = set()
    for ni in nets:
        if 0 <= ni < len(proj.nets):
            name = proj.nets[ni].name.strip().upper()
            if name not in gnd_names:
                filtered.add(ni)
        else:
            filtered.add(ni)
    return frozenset(filtered)


def _regulator_sw_nets(
    reg: RegulatorSpec,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
) -> frozenset[int]:
    """Net indices of a regulator's declared switch nodes."""
    nets: set[int] = set()
    for sw_name in (*_sw1_names(reg), reg.sw2_net):
        nets |= _net_index_set(proj, sw_name, net_remap)
    return frozenset(nets)


def _named_hosts(
    name: str, regulators: list[RegulatorSpec],
) -> list[RegulatorSpec]:
    """Regulators a ``PDN_SMPS_HOST`` value names.

    ``U1#2`` is channel 2 of U1 - the label FYPA uses in its messages, and
    the only way to point at one rail of a multi-rail controller. A bare
    ``U1`` names every channel on U1; the caller narrows that by switch
    node."""
    key = name.strip().upper()
    by_label = [r for r in regulators
                if _channel_label(r.designator, r.channel_index).upper() == key]
    if by_label:
        return by_label
    return [r for r in regulators if r.designator.upper() == key]


def _channel_choices(regs: list[RegulatorSpec]) -> str:
    return ", ".join(_channel_label(r.designator, r.channel_index)
                     for r in regs)


def _no_host(
    diag: str, name: str, regulators: list[RegulatorSpec],
    result: AnnotationResult,
) -> str:
    """The error for a PDN_SMPS_HOST that names no loaded regulator.

    A rail that failed its own parse is missing from ``regulators`` even
    though its name is right; listing only the loaded ones then reads as a
    typo. Its own error is already in ``result``, so point at that."""
    label = re.escape(name.strip())
    own = re.compile(rf"^REGULATOR on {label}(#\d+)?[ :]", re.IGNORECASE)
    if any(own.match(e) for e in result.errors):
        return (f"{diag}: PDN_SMPS_HOST={name!r} names a REGULATOR that was "
                f"skipped by its own error (REGULATOR on {name.strip()}, "
                f"above) - fix that and this binds")
    known = ("the board has no REGULATOR" if not regulators
             else "REGULATORs here: " + _channel_choices(regulators))
    return (f"{diag}: PDN_SMPS_HOST={name!r} does not match any "
            f"REGULATOR designator ({known})")


def _find_host_regulator(
    path: PathSpec,
    regulators: list[RegulatorSpec],
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
    result: AnnotationResult,
) -> RegulatorSpec | None:
    """Find the unique REGULATOR host for a PATH element."""
    pad_nets = _spec_pad_net_indices(path, net_remap)
    diag = path.label

    if path.smps_host:
        candidates = _named_hosts(path.smps_host, regulators)
        if not candidates:
            _append_error_once(
                result,
                _no_host(diag, path.smps_host, regulators, result),
            )
            return None
        if len(candidates) > 1:
            # A multi-rail controller: every rail is a channel of one part.
            # The part's switch node picks the rail, as it does unnamed.
            on_sw = [r for r in candidates
                     if pad_nets & _regulator_sw_nets(r, proj, net_remap)]
            if len(on_sw) == 1:
                return on_sw[0]
            _append_error_once(
                result,
                f"{diag}: PDN_SMPS_HOST={path.smps_host!r} matches multiple "
                f"REGULATOR channels ({_channel_choices(candidates)}) and the "
                f"part's switch node does not pick one - name the channel, "
                f"e.g. PDN_SMPS_HOST={_channel_label(candidates[0].designator, candidates[0].channel_index)}",
            )
            return None
        host = candidates[0]
        # A named host must not pull in a part that sits on another
        # regulator's switch node and not its own: its high-side leg would
        # otherwise bind as an input bridge of the wrong stage.
        if not pad_nets & _regulator_sw_nets(host, proj, net_remap):
            elsewhere = [r for r in regulators if r is not host
                         and pad_nets & _regulator_sw_nets(r, proj, net_remap)]
            if elsewhere:
                _append_error_once(
                    result,
                    f"{diag}: PDN_SMPS_HOST={path.smps_host!r} names "
                    f"{_channel_choices([host])}, but the part sits on the "
                    f"switch node of {_channel_choices(elsewhere)} - fix "
                    f"PDN_SMPS_HOST or remove it",
                )
                return None
        return host

    # Only a regulator that declares a switch stage can host a PATH part.
    # Without this, any second regulator hanging off the same input rail -
    # an LDO, an internal-FET SMPS - matches on VIN alone and makes every
    # high-side part "ambiguous", which is most boards.
    hosts = [
        r for r in regulators
        if r.sw1_net or r.sw2_net or r.smps_topology
    ]
    if not hosts:
        _append_error_once(
            result,
            f"{diag}: could not bind to a REGULATOR host - no REGULATOR "
            f"declares a switch stage (set PDN_SW1_NET and "
            f"PDN_SMPS_TOPOLOGY on the controller)",
        )
        return None

    # A switch node names exactly one stage; the IN/OUT rails are shared, so
    # they are only a fallback for parts with no pad on a switch node.
    matches = [
        r for r in hosts
        if pad_nets & _regulator_sw_nets(r, proj, net_remap)
    ]
    if not matches:
        matches = [
            r for r in hosts
            if pad_nets & _regulator_stage_nets(r, proj, net_remap)
        ]
    if not matches:
        _append_error_once(
            result,
            f"{diag}: could not bind to a REGULATOR host - none of the "
            f"declared regulators share a non-GND net with this part's pads",
        )
        return None
    if len(matches) > 1:
        host_names = ", ".join(m.designator for m in matches)
        _append_error_once(
            result,
            f"{diag}: ambiguous host - pads touch nets from multiple "
            f"regulators ({host_names}); set PDN_SMPS_HOST to disambiguate",
        )
        return None
    return matches[0]


# ---------------------------------------------------------------------------
# Phase / leg classification
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# SW1↔SW2 chain walk (shunt + inductor)
# ---------------------------------------------------------------------------


def _classify_path(
    path: PathSpec,
    reg: RegulatorSpec,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
) -> str:
    """Classify a bound PATH element's role in the stage.

    The regulator element replaces the one PATH part that carries the full
    output current *and* blocks the DC path from IN to OUT - the **cut**. That
    is always the part with a terminal on OUT_P: the inductor in a buck, the
    high-side FET in a boost, the output-side high-side FET in a buck-boost.
    Picking it this way is what lets the element be a plain conductor there
    (it draws ``i_v``, not ``gain·i_v``), with the conversion ratio carried by
    the low-side legs instead.

    Everything else is either a **low-side leg** - it reaches a ground net
    from a switch node, and carries a topology-dependent fraction of ``i_v``
    - or a plain resistive **bridge** whose current KCL settles on its own.
    A boost's inductor and a sense shunt in the inductor chain are both just
    bridges; nothing needs to tell them apart.

    Returns one of ``"cut"`` / ``"ls_in"`` / ``"ls_out"`` / ``"bridge"`` /
    ``"unknown"``.
    """
    all_nets = (
        _terminal_net_indices(path.p, net_remap)
        | _terminal_net_indices(path.n, net_remap)
    )

    in_p_nets = _port_net_indices(reg.in_p, proj, net_remap)
    in_n_nets = _terminal_net_indices(reg.in_n, net_remap)
    out_p_nets = _port_net_indices(reg.out_p, proj, net_remap)
    out_n_nets = _terminal_net_indices(reg.out_n, net_remap)
    sw1_nets = frozenset().union(
        *(_net_index_set(proj, name, net_remap) for name in _sw1_names(reg)))
    sw2_nets = _net_index_set(proj, reg.sw2_net, net_remap)
    gnd_nets = in_n_nets | out_n_nets
    sw_nets = sw1_nets | sw2_nets

    # The cut. Checked first: when a buck aliases SW2_NET to OUT_P its
    # inductor matches the switch-node tests below as well.
    if all_nets & out_p_nets and all_nets & sw_nets:
        return "cut"

    # A switch node down to a ground net. Which side of the inductor that
    # switch node sits on decides the coefficient, and with only one switch
    # node the net names cannot say: a buck switches on the input side
    # (VIN-HS-SW-L-OUT) and a boost on the output side (VIN-L-SW-HS-OUT).
    # Only the topology distinguishes them. A SW2_NET aliased onto OUT_P or
    # IN_P is an annotation convenience, not a second switch node.
    real_sw2 = sw2_nets - out_p_nets - in_p_nets
    if all_nets & gnd_nets and all_nets & sw_nets:
        if real_sw2:
            return "ls_out" if all_nets & real_sw2 else "ls_in"
        topo = reg.smps_topology or ""
        if topo == "BOOST" or (topo == "BUCKBOOST" and reg.gain >= 1.0):
            return "ls_out"
        return "ls_in"

    # Any other annotated two-terminal part touching the stage is copper the
    # solve should see. Being permissive here is deliberate: the alternative
    # is dropping a conductor the user explicitly annotated.
    stage_nets = in_p_nets | out_p_nets | gnd_nets | sw_nets
    if all_nets & stage_nets and len(all_nets) >= 2:
        return "bridge"

    return "unknown"


def _orient_leg(
    path: PathSpec,
    gnd_nets: frozenset[int],
    net_remap: dict[int, int] | None,
    *,
    from_ground: bool,
) -> tuple[TerminalSpec, TerminalSpec]:
    """Return ``(p, n)`` for a leg carrying current from *p* to *n*.

    A buck's low-side FET freewheels: current flows out of the ground plane,
    through the FET, into the switch node (``from_ground=True``). A boost's
    low-side FET is the opposite - it pulls the inductor current down into
    the ground plane.
    """
    p_on_gnd = bool(_terminal_net_indices(path.p, net_remap) & gnd_nets)
    gnd_term, sw_term = (path.p, path.n) if p_on_gnd else (path.n, path.p)
    return (gnd_term, sw_term) if from_ground else (sw_term, gnd_term)


# ---------------------------------------------------------------------------
# Coefficient computation
# ---------------------------------------------------------------------------


def _compute_ls_coeffs(
    topology: str,
    gain: float,
) -> tuple[float, float]:
    """Return ``(ls_in_coeff, ls_out_coeff)`` for the given topology + gain.

    Coefficients are multiplied by i_v (output current) in the MNA stamp.
    """
    if topology == "BUCK":
        return (max(0.0, 1.0 - gain), 0.0)
    if topology == "BOOST":
        return (0.0, max(0.0, gain - 1.0))
    # BUCKBOOST: use boost coefficients when G >= 1, else buck.
    if gain >= 1.0:
        return (0.0, max(0.0, gain - 1.0))
    return (max(0.0, 1.0 - gain), 0.0)


def _assign_phase_cuts(
    cuts: list[PathSpec],
    phase_nets: list[frozenset[int]],
    host: RegulatorSpec,
    net_remap: dict[int, int] | None,
    result: AnnotationResult,
) -> list[PathSpec] | None:
    """One cut part per phase, master first; ``None`` (after reporting why)
    when the stage cannot be built.

    A single-phase stage keeps its first cut and reports any extra one. A
    multiphase stage needs exactly one cut - its inductor - on each listed
    switch node; a phase left without one would leave that phase's FETs
    driving nothing, so the whole stage is refused rather than solved."""
    if len(phase_nets) <= 1:
        for extra in cuts[1:]:
            _append_error_once(
                result,
                f"{extra.label}: host {host.designator} already has "
                f"{cuts[0].designator} between a switch node and OUT_P - only "
                f"one output-side part per stage is supported (list one "
                f"switch node per phase in PDN_SW1_NET for a multiphase buck)",
            )
        return [cuts[0]]

    names = _sw1_names(host)
    assigned: list[PathSpec | None] = [None] * len(phase_nets)
    ok = True
    for cut in cuts:
        pad_nets = _spec_pad_net_indices(cut, net_remap)
        hits = [k for k, nets in enumerate(phase_nets) if pad_nets & nets]
        if len(hits) != 1:
            where = "none" if not hits else ", ".join(names[k] for k in hits)
            _append_error_once(
                result,
                f"{cut.label}: joins OUT_P of host {host.designator} but its "
                f"switch-node pads are on {where} of the phases listed in "
                f"PDN_SW1_NET ({', '.join(names)}) - expected exactly one",
            )
            ok = False
            continue
        k = hits[0]
        prior = assigned[k]
        if prior is not None:
            _append_error_once(
                result,
                f"{cut.label}: phase {names[k]} of host {host.designator} "
                f"already has {prior.designator} to OUT_P - one "
                f"inductor per phase is supported",
            )
            ok = False
            continue
        assigned[k] = cut
    for k, cut in enumerate(assigned):
        if cut is None:
            _append_error_once(
                result,
                f"REGULATOR on {host.designator}: phase {names[k]} has no "
                f"inductor - annotate the part from {names[k]} to OUT_P with "
                f"PDN_ROLE=PATH",
            )
            ok = False
    return [c for c in assigned if c is not None] if ok else None


def _stage_display(
    host: RegulatorSpec,
    grouped: list[tuple[PathSpec, str]],
    proj: ExtractedProject,
    net_remap: dict[int, int] | None,
) -> dict:
    """``stage_parts`` / ``stage_phases`` for a bound stage: its parts, and
    per switch node (master first) the parts with a pad on it. Display only
    - the topology map draws the stage as the regulator block."""
    parts = tuple(dict.fromkeys(p.designator for p, _role in grouped))
    phases = []
    for name in _sw1_names(host):
        nets = _net_index_set(proj, name, net_remap)
        on = tuple(dict.fromkeys(
            p.designator for p, _role in grouped
            if _spec_pad_net_indices(p, net_remap) & nets))
        phases.append((name, on))
    return {"stage_parts": parts, "stage_phases": tuple(phases)}


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------


def finalize_smps_stages(
    result: AnnotationResult,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None = None,
) -> None:
    """Bind external-FET stages to their controllers (see
    :func:`_bind_external_stages`), then refuse any controller still left
    with a deferred IN_P / OUT_P: one with no pin on that net whose stage
    did not bind, so the regulator would have nowhere to connect."""
    _bind_external_stages(result, proj, net_remap)
    kept: list = []
    for d in result.directives:
        if isinstance(d, RegulatorSpec) and (d.in_p.is_empty
                                             or d.out_p.is_empty):
            missing = " / ".join(
                f"PDN_{port}_P_NET={term.requested_net!r}"
                for port, term in (("IN", d.in_p), ("OUT", d.out_p))
                if term.is_empty
            )
            _append_error_once(
                result,
                f"REGULATOR on {d.designator}: has no pin on {missing} and "
                f"no external switch stage was bound to it - annotate the "
                f"DrMOS (PDN_ROLE=POWERSTAGE) or FETs and the inductor "
                f"(PDN_ROLE=PATH) on its PDN_SW1_NET, or name a net the "
                f"controller has a pin on",
            )
            continue
        kept.append(d)
    result.directives = kept


def _bind_external_stages(
    result: AnnotationResult,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None = None,
) -> None:
    """Bind PATH elements to REGULATOR hosts, mutating *result.directives*.

    * The **cut** - the PATH part joining a switch node to OUT_P - is
      replaced by the regulator element itself: its resistance becomes
      ``cut_resistance`` and its two pads become the host's in_p / out_p.
      Because that part carries the full output current, the element is a
      plain conductor across it and draws ``i_v``, not ``gain·i_v``.
    * PATH elements reaching a ground net from a switch node become
      :class:`SwitchPathLeg` entries on the host :class:`RegulatorSpec`
      (``switch_path_legs``), carrying the rest of the switch-node current.
    * Every other bound PATH element becomes a :class:`ResistorSpec` so the
      downstream net-merge and rail_groups logic handles it as an ordinary
      series bridge; KCL settles its current on its own.
    * Vin-sense terminals are propagated from hs_in's P-side (or the
      regulator's original in_p if no hs_in exists).
    """
    paths: list[PathSpec] = [d for d in result.directives if isinstance(d, PathSpec)]
    if not paths:
        return

    regulators: list[RegulatorSpec] = [d for d in result.directives if isinstance(d, RegulatorSpec)]
    if not regulators:
        for p in paths:
            _append_error_once(
                result,
                f"{p.label}: could not bind to a REGULATOR host "
                f"- no REGULATOR directives found",
            )
        # Unbound PATH parts never reach the solver: it has no element for
        # them (every other failure below drops them in the rebuild too).
        result.directives = [d for d in result.directives
                             if not isinstance(d, PathSpec)]
        return

    # Group paths by host regulator.
    host_map: dict[str, RegulatorSpec] = {}
    path_groups: dict[str, list[tuple[PathSpec, str]]] = defaultdict(list)
    bound_path_ids: set[int] = set()

    for p in paths:
        host = _find_host_regulator(p, regulators, proj, net_remap, result)
        if host is None:
            continue
        topo = host.smps_topology
        if topo is None and not (host.sw1_net or host.sw2_net):
            _append_error_once(
                result,
                f"{p.label}: host {host.designator} has no "
                f"PDN_SMPS_TOPOLOGY and no SW nets - cannot bind",
            )
            continue
        if topo and topo == "INVERTER":
            # Not a warning: every bound PATH is dropped from the directive
            # list, so "skipping" would solve a board with the phase FETs
            # missing and no indication of why the phase net floats.
            _append_error_once(
                result,
                f"{p.label}: host {host.designator} uses INVERTER "
                f"topology - external-FET binding is not supported for "
                f"INVERTER, so this part cannot be modelled; remove the PATH "
                f"annotation or model the stage as BUCK / BOOST / BUCKBOOST",
            )
            continue
        if topo and topo not in _BINDABLE_TOPOLOGIES:
            _append_error_once(
                result,
                f"{p.label}: host {host.designator} has "
                f"unsupported SMPS_TOPOLOGY={topo!r}",
            )
            continue
        if p.stage_leg and topo != "BUCK":
            # A DrMOS's VIN pin is the input of a step-down phase; on a boost
            # or buck-boost it would sit on the output side, which nothing
            # here models or tests yet.
            _append_error_once(
                result,
                f"{p.label}: host {host.designator} has "
                f"PDN_SMPS_TOPOLOGY={topo!r} - POWERSTAGE parts are only "
                f"supported on a BUCK host; annotate the FETs as separate "
                f"PATH parts instead",
            )
            continue
        role = _classify_path(p, host, proj, net_remap)
        if p.stage_leg == "LS" and role not in ("ls_in", "ls_out"):
            # Otherwise the LS leg falls through to "bridge": a resistor
            # from the switch node to a net the host does not call ground,
            # which shorts the phase instead of switching it.
            _append_error_once(
                result,
                f"{p.label}: PDN_PGND_NET is not the ground (PDN_IN_N_NET / "
                f"PDN_OUT_N_NET) of host {host.designator}, or PDN_SW_NET is "
                f"not one of its switch nodes - the low-side leg cannot be "
                f"modelled",
            )
            continue
        host_key = f"{host.designator}#{host.channel_index}"
        host_map[host_key] = host
        path_groups[host_key].append((p, role))
        bound_path_ids.add(id(p))

    # A bound part that matches none of the host's stage nets: report it
    # rather than quietly dropping copper the user annotated.
    for host_key, grouped in list(path_groups.items()):
        host = host_map[host_key]
        kept: list[tuple[PathSpec, str]] = []
        for path, role in grouped:
            if role == "unknown":
                _append_error_once(
                    result,
                    f"{path.label}: could not classify pad nets "
                    f"against host {host.designator}'s stage nets "
                    f"(IN/OUT/SW) - check net names or set PDN_P_NET / "
                    f"PDN_N_NET explicitly",
                )
                bound_path_ids.discard(id(path))
            else:
                kept.append((path, role))
        path_groups[host_key] = kept

    # Drop host groups that lost every path.
    path_groups = {k: v for k, v in path_groups.items() if v}

    # Build replacement directives.
    new_directives: list = []
    replaced_reg_ids: set[int] = set()

    for host_key, grouped in path_groups.items():
        host = host_map[host_key]
        topo = host.smps_topology
        if topo is None:
            _append_error_once(
                result,
                f"REGULATOR on {host.designator}: PATH parts are bound to it "
                f"but PDN_SMPS_TOPOLOGY is not set - set it to one of "
                f"{', '.join(sorted(_BINDABLE_TOPOLOGIES))} so the switch-leg "
                f"currents can be derived",
            )
            continue
        ls_in_coeff, ls_out_coeff = _compute_ls_coeffs(topo, host.gain)
        gnd_nets = (
            _terminal_net_indices(host.in_n, net_remap)
            | _terminal_net_indices(host.out_n, net_remap)
        )
        in_p_nets = _port_net_indices(host.in_p, proj, net_remap)
        out_p_nets = _port_net_indices(host.out_p, proj, net_remap)

        bridges: list[ResistorSpec] = []
        ls_legs: list[SwitchPathLeg] = []
        cuts: list[PathSpec] = []
        hs_in_candidates: list[PathSpec] = []

        for path, role in grouped:
            if role == "cut":
                cuts.append(path)
            elif role in ("ls_in", "ls_out"):
                coeff = ls_in_coeff if role == "ls_in" else ls_out_coeff
                if coeff <= 0.0:
                    result.warnings.append(
                        f"{path.label}: {role} leg coefficient is "
                        f"zero for {topo} at gain {host.gain:.3f}, so the part "
                        f"carries no averaged current and is left out of the "
                        f"model entirely - its copper is not solved and any "
                        f"PDN_R on it is ignored"
                    )
                    continue
                p_term, n_term = _orient_leg(
                    path,
                    gnd_nets,
                    net_remap,
                    from_ground=(role == "ls_in"),
                )
                ls_legs.append(
                    SwitchPathLeg(
                        designator=path.designator,
                        kind=role,
                        resistance=path.resistance,
                        p=p_term,
                        n=n_term,
                        coeff=coeff,
                    )
                )
            else:
                bridges.append(
                    ResistorSpec(
                        designator=path.designator,
                        schdoc_name=path.schdoc_name,
                        resistance=path.resistance,
                        p=path.p,
                        n=path.n,
                        channel_index=path.channel_index,
                    )
                )
                if _spec_pad_net_indices(path, net_remap) & in_p_nets:
                    hs_in_candidates.append(path)

        if not cuts:
            _append_error_once(
                result,
                f"REGULATOR on {host.designator}: no PATH part joins a switch "
                f"node to OUT_P, so nothing cuts the DC path from IN to OUT "
                f"- annotate the inductor (buck) or the output-side high-side "
                f"FET (boost) with PDN_ROLE=PATH",
            )
            continue

        phase_nets = [_net_index_set(proj, name, net_remap)
                      for name in _sw1_names(host)]
        phase_cuts = _assign_phase_cuts(cuts, phase_nets, host, net_remap,
                                         result)
        if phase_cuts is None:
            continue
        cut_path = phase_cuts[0]

        # Multiphase: every other phase's inductor carries the same current
        # as the master's (the controller balances the phases), so it is a
        # "phase" leg of coeff 1.0, from its switch node to OUT_P. Its HS
        # bridge and LS leg were built above like the master's.
        for phase_cut in phase_cuts[1:]:
            sw_term, out_term = _split_at_out_p(phase_cut, out_p_nets,
                                                net_remap)
            ls_legs.append(SwitchPathLeg(
                designator=phase_cut.designator,
                kind="phase",
                resistance=phase_cut.resistance,
                p=sw_term,
                n=out_term,
                coeff=1.0,
            ))
        if len(phase_nets) > 1:
            for k, nets in enumerate(phase_nets):
                if not any((_terminal_net_indices(leg.p, net_remap)
                            | _terminal_net_indices(leg.n, net_remap)) & nets
                           for leg in ls_legs if leg.kind == "ls_in"):
                    result.warnings.append(
                        f"REGULATOR on {host.designator}: phase "
                        f"{_sw1_names(host)[k]} has no low-side leg, so its "
                        f"high-side carries the whole phase current - "
                        f"annotate its low-side FET or POWERSTAGE"
                    )

        # Vin sense at the master phase's HS input pad (any HS if none).
        master_nets = phase_nets[0] if phase_nets else frozenset()
        hs_in_spec = next(
            (p for p in hs_in_candidates
             if _spec_pad_net_indices(p, net_remap) & master_nets),
            hs_in_candidates[0] if hs_in_candidates else None,
        )

        # The cut element replaces the regulator's own IN_P / OUT_P: OUT_P
        # moves to its output-side pad, IN_P to its switch-node-side pad. The
        # element is then a conductor across that part, carrying i_v.
        updated_in_p, updated_out_p = _split_at_out_p(cut_path, out_p_nets,
                                                      net_remap)

        # Vin sense: the IN_P-side pad of the high-side input bridge, so the
        # sensed voltage includes that part's drop.
        if hs_in_spec is not None:
            if _terminal_net_indices(hs_in_spec.p, net_remap) & in_p_nets:
                vin_sense_p = hs_in_spec.p
            else:
                vin_sense_p = hs_in_spec.n
        elif host.in_p.is_empty:
            _append_error_once(
                result,
                f"REGULATOR on {host.designator}: has no pin on PDN_IN_P_NET="
                f"{host.in_p.requested_net!r} and no high-side part (VIN to a "
                f"switch node) is bound to it, so its input cannot be placed "
                f"- annotate the high-side FET or POWERSTAGE",
            )
            continue
        else:
            vin_sense_p = host.in_p
        vin_sense_n = host.in_n

        updated_reg = replace(
            host,
            in_p=updated_in_p,
            out_p=updated_out_p,
            switch_path_legs=tuple(ls_legs),
            vin_sense_p=vin_sense_p,
            vin_sense_n=vin_sense_n,
            cut_resistance=cut_path.resistance,
            **_stage_display(host, grouped, proj, net_remap),
        )
        replaced_reg_ids.add(id(host))

        new_directives.extend(bridges)
        new_directives.append(updated_reg)

    # Rebuild the directive list: keep non-PATH/non-replaced-regulator as-is,
    # replace bound regulators, drop bound PATHs.
    rebuilt: list = []
    for d in result.directives:
        if isinstance(d, PathSpec):
            if id(d) in bound_path_ids:
                continue  # consumed by binding
            # Unbound PATH - already errored; drop from directives.
            continue
        if isinstance(d, RegulatorSpec) and id(d) in replaced_reg_ids:
            continue  # replaced by updated version in new_directives
        rebuilt.append(d)
    rebuilt.extend(new_directives)
    result.directives = rebuilt


# ---------------------------------------------------------------------------
# Non-synchronous buck: the freewheel diode
# ---------------------------------------------------------------------------


def freewheel_coeff(duty: float) -> float:
    """The freewheel leg's current as a multiple of the regulator's own
    current ``i_v``. The element carries the switch pins' share D x I_out,
    the diode (1 - D) x I_out = (1 - D) / D x i_v."""
    return (1.0 - duty) / duty


def _freewheel_host(
    fw: FreewheelSpec,
    regulators: list[RegulatorSpec],
    net_remap: dict[int, int] | None,
    result: AnnotationResult,
) -> RegulatorSpec | None:
    """The regulator a freewheel diode belongs to: its ``PDN_SMPS_HOST``
    channel whose switch node (OUT_P) the cathode sits on."""
    diag = f"FREEWHEEL on {fw.designator}"
    cathode = _terminal_net_indices(fw.n, net_remap)
    pool = regulators
    if fw.smps_host:
        pool = _named_hosts(fw.smps_host, regulators)
        if not pool:
            _append_error_once(
                result,
                _no_host(diag, fw.smps_host, regulators, result) + " - the "
                "diode is left out and the "
                "regulator's switch pins carry the whole output current",
            )
            return None
    matches = [r for r in pool
               if cathode & _terminal_net_indices(r.out_p, net_remap)]
    if len(matches) != 1:
        why = ("its cathode is not on the switch node (OUT_P) of "
               + (fw.smps_host or "any REGULATOR")) if not matches else (
            "its cathode is on the switch node of several REGULATOR "
            "channels (" + _channel_choices(matches) + ")")
        _append_error_once(
            result,
            f"{diag}: {why} - the diode is left out and the regulator's "
            f"switch pins carry the whole output current",
        )
        return None
    return matches[0]


def finalize_freewheel_diodes(
    result: AnnotationResult,
    proj: ExtractedProject,
    net_remap: dict[int, int] | None = None,
) -> None:
    """Bind each FREEWHEEL diode to its regulator, mutating *result.directives*.

    A non-synchronous buck's switch conducts D = Vout / Vin of the period;
    for the rest the inductor current comes up through the freewheel diode,
    from its anode (ground) into the switch node. Averaged over a period the
    switch pins deliver D x I_out and the diode (1 - D) x I_out. The host's
    element keeps its terminals (it forces the switch node at its pins), so
    its own current ``i_v`` becomes the switch pins' share; the diode is a
    ``"freewheel"`` :class:`SwitchPathLeg` carrying ``(1 - D) / D x i_v``
    from anode to cathode, and ``freewheel_duty`` makes the input draw
    ``gain / D x i_v`` = ``gain x I_out``, the input current it drew before.

    A diode that cannot be bound is reported and dropped, which leaves its
    regulator exactly as it is without one.
    """
    diodes = [d for d in result.directives if isinstance(d, FreewheelSpec)]
    if not diodes:
        return
    regulators = [d for d in result.directives if isinstance(d, RegulatorSpec)]
    updated: dict[int, RegulatorSpec] = {}
    for fw in diodes:
        diag = f"FREEWHEEL on {fw.designator}"
        original = _freewheel_host(fw, regulators, net_remap, result)
        if original is None:
            continue
        host = updated.get(id(original), original)
        if host.regulator_type != "SMPS":
            _append_error_once(
                result,
                f"{diag}: host {host.designator} is not a switching "
                f"regulator (PDN_REGULATOR_TYPE=SMPS) - the diode is left out",
            )
            continue
        if host.cut_resistance is not None or any(
                leg.kind != "freewheel" for leg in host.switch_path_legs):
            _append_error_once(
                result,
                f"{diag}: host {host.designator} is an external-FET stage "
                f"(PDN_ROLE=PATH parts), which models its own low side - "
                f"the diode is left out",
            )
            continue
        if host.freewheel_duty is not None:
            _append_error_once(
                result,
                f"{diag}: host {host.designator} already has a freewheel "
                f"diode - only one per regulator is supported; this one is "
                f"left out",
            )
            continue
        leg = SwitchPathLeg(
            designator=fw.designator,
            kind="freewheel",
            resistance=fw.resistance,
            p=fw.p,
            n=fw.n,
            coeff=freewheel_coeff(fw.duty),
        )
        updated[id(original)] = replace(
            host,
            switch_path_legs=host.switch_path_legs + (leg,),
            freewheel_duty=fw.duty,
        )
        log.info(
            "%s: freewheel diode of %s, D=%.4g - the switch pins carry D of "
            "the output current, the diode %.4g",
            diag, host.designator, fw.duty, 1.0 - fw.duty,
        )
    result.directives = [
        updated.get(id(d), d) for d in result.directives
        if not isinstance(d, FreewheelSpec)
    ]
