"""Fold external-FET switch stages into their regulator for the topology map.

After stage binding (:func:`fypa.altium.smps_stage.finalize_smps_stages`) a
regulator's IN_P sits on its master switch node, its high-side FETs (a DrMOS's
HS leg, a boost's inductor) are SERIES bridges from the input rail to a switch
node, and the other phases' inductors and every low side are legs inside the
regulator. Drawn as is, the map shows the regulator fed from SW_A and the other
phases dead-ending. As a power flow diagram the stage is one block, input rail
to output rail - the way an internal-FET regulator is drawn - so this:

* points the regulator's IN_P at the stage's input rail (``in_terminal``, the
  input-side pads of the master high side);
* drops the stage's own SERIES bridges that touch a switch node.

The regulator's tooltip lists the parts per phase (see
:mod:`fypa.topology.metadata.tooltips`). Only the topology's copy of the
metadata changes; the solve metadata other tabs read is left alone.
"""

from __future__ import annotations

import copy

from fypa.topology.metadata_schema import TopologyMetadata


def _pin_nets(directive: dict) -> set[str]:
    return {
        str(pin.get("net", "")).upper()
        for term in (directive.get("terminals") or {}).values()
        if term
        for pin in (term.get("pins") or [])
    }


def fold_external_stages(metadata: TopologyMetadata) -> TopologyMetadata:
    """Return *metadata* with every external-FET stage folded into its
    regulator; *metadata* itself when there is none."""
    directives = list(metadata.get("directives") or [])
    stages = [d for d in directives
              if d.get("role") == "REGULATOR" and d.get("external_stage")]
    if not stages:
        return metadata
    hidden: set[str] = set()
    folded: dict[int, dict] = {}
    for reg in stages:
        stage = reg.get("external_stage") or {}
        parts = {str(p).upper() for p in stage.get("parts") or []}
        sw_nets = {str(n).upper() for n in stage.get("sw_nets") or []}
        for d in directives:
            if (d.get("role") == "RESISTOR"
                    and str(d.get("designator", "")).upper() in parts
                    and _pin_nets(d) & sw_nets):
                hidden.add(str(d.get("designator", "")).upper())
        in_term = stage.get("in_terminal")
        if in_term:
            new = dict(reg)
            new["terminals"] = dict(reg.get("terminals") or {})
            new["terminals"]["IN_P"] = copy.deepcopy(in_term)
            folded[id(reg)] = new
    out = dict(metadata)
    out["directives"] = [
        folded.get(id(d), d) for d in directives
        if not (d.get("role") == "RESISTOR"
                and str(d.get("designator", "")).upper() in hidden)
    ]
    return out
