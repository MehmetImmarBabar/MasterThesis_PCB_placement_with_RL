"""Startup-only role inference. Scores express rule confidence, not probabilities.

Optional schematic properties: placement_role, placement_input_nets,
placement_output_nets, placement_switching_nets (comma-separated exact net names).
Unknown/contradictory roles stay unresolved rather than guessing a topology.
"""
import re
from collections import defaultdict
from pin_role_library import classify_pin, device_profile


def normalize(value):
    return re.sub(r"[^A-Z0-9]", "", str(value).split("/")[-1].upper())


def detect_roles(G):
    ground = {"GND", "AGND", "PGND", "GNDPWR", "0V", "0"}
    labels = {"input": {"VIN", "VINPUT", "INPUT", "VBUS"},
              "output": {"VOUT", "OUTPUT"},
              "switching": {"SW", "LX", "PH", "PHASE"}}
    nets = defaultdict(set)
    classes, pins, components, pin_roles = {}, {}, {}, {}
    for ref, data in G.nodes(data=True):
        prefix = re.match(r"[A-Za-z]+", ref)
        prefix = prefix.group().upper() if prefix else ""
        cls = {"J": "connector", "P": "connector", "U": "ic", "Q": "switch",
               "L": "inductor", "D": "diode", "C": "capacitor", "R": "resistor"}.get(prefix, "unknown")
        if "connector" in data.get("footprint_full", "").lower():
            cls = "connector"
        classes[ref] = cls
        profile, profile_pins = device_profile(data.get("value", ""))
        pin_roles[ref] = {net: {p: classify_pin(p, profile_pins) for p in names.split("|") if p}
                          for net, names in data.get("net_pin_roles", {}).items()}
        pins[ref] = {r for mapping in pin_roles[ref].values() for r in mapping.values()}
        role, confidence, evidence = cls, 0.6, ["component type/reference prefix"]
        if cls == "ic" and "gate_drive" in pins[ref] and pins[ref] & {"current_sense", "feedback", "compensation"}:
            role, confidence, evidence = "controller", 0.9, ["gate-drive and sense/feedback pins"]
        elif cls == "ic" and "power_input" in pins[ref] and pins[ref] & {"switch_node", "ambiguous_output"}:
            role, confidence, evidence = "integrated_regulator", 0.85, ["input-supply and switching/output pins"]
        elif cls == "ic" and {"power_input", "power_output"} <= pins[ref]:
            role, confidence, evidence = "regulator", 0.75, ["supply/output pins; implementation unresolved"]
        if cls == "ic" and profile:
            role, confidence, evidence = profile["component_role"], 0.95, [f"device profile {profile['id']}", profile["source"]]
        override = data.get("placement_role", "").strip().lower()
        if override:
            allowed = {"input", "output", "controller", "integrated_regulator", "switch",
                       "inductor", "diode", "capacitor", "resistor", "connector", "ic", "unknown",
                       "linear_regulator", "regulator"}
            if override not in allowed:
                raise ValueError(f"{ref}: unsupported placement_role {override!r}")
            role, confidence, evidence = override, 1.0, ["explicit placement_role"]
        components[ref] = dict(role=role, confidence=confidence, evidence=evidence,
                               pin_roles=pin_roles[ref],
                               device_profile=profile["id"] if profile else None)
        for net in data.get("nets", []):
            if normalize(net) not in ground:
                nets[net].add(ref)

    candidates = defaultdict(dict)
    explicit = set()

    def offer(net, role, score, reason):
        if net in nets and score > candidates[net].get(role, (0, []))[0]:
            candidates[net][role] = (score, [reason])

    for net, refs in nets.items():
        for role, names in labels.items():
            if normalize(net) in names:
                offer(net, role, 0.85, "net label")
        kinds = {classes[r] for r in refs}
        if {"inductor", "diode", "switch"} <= kinds:
            offer(net, "switching", 0.9, "shared inductor/diode/switch junction")
        for ref in refs:
            names = set(pin_roles[ref].get(net, {}).values())
            if classes[ref] == "ic" and "switch_node" in names:
                offer(net, "switching", 0.9, "IC switching pin")
            if classes[ref] == "ic" and "ambiguous_output" in names and "inductor" in kinds:
                offer(net, "switching", 0.85, "IC OUT connected to inductor")
            if classes[ref] == "ic" and "power_input" in names:
                offer(net, "input", 0.8, "IC input-supply pin")
            if classes[ref] == "ic" and "power_output" in names:
                offer(net, "output", 0.85, "IC output rail pin")
            if classes[ref] == "connector":
                value = normalize(G.nodes[ref].get("value", ""))
                role = components[ref]["role"]
                for side in ("input", "output"):
                    if role == side or value == side.upper():
                        offer(net, side, 0.95 if role != side else 1.0, f"{ref} connector role/label")
                        if role == side:
                            explicit.add(net)

    for ref, data in G.nodes(data=True):
        for side in labels:
            for net in filter(None, (s.strip() for s in data.get(f"placement_{side}_nets", "").split(","))):
                if net not in nets:
                    raise ValueError(f"{ref}: placement_{side}_nets references unknown/non-power net {net!r}")
                offer(net, side, 1.0, f"{ref} explicit net override")
                explicit.add(net)

    def resolve():
        result = {}
        for net, choices in candidates.items():
            active = {r: v for r, v in choices.items() if net not in explicit or v[0] == 1.0}
            if len(active) == 1:
                role, (score, why) = next(iter(active.items()))
                result[net] = dict(role=role, confidence=score, evidence=why)
            else:
                result[net] = dict(role="ambiguous", confidence=0.0,
                                   evidence=[f"conflicting roles: {', '.join(sorted(active))}"])
        return result

    resolved = resolve()
    # A switching node can reach the output through an inductor (buck) or
    # rectifier (boost). Never relabel an already identified input rail.
    for ref, data in G.nodes(data=True):
        if classes[ref] not in {"inductor", "diode"}:
            continue
        connected = [n for n in data.get("nets", []) if n in nets]
        if len(connected) == 2 and any(resolved.get(n, {}).get("role") == "switching" for n in connected):
            for net in connected:
                if net not in resolved:
                    offer(net, "output", 0.7, f"via {classes[ref]} {ref} from switching node; verify topology")
    resolved = resolve()
    for ref, info in components.items():
        sides = {resolved[n]["role"] for n in G.nodes[ref].get("nets", []) if n in resolved}
        info["side"] = ("ambiguous" if "ambiguous" in sides or {"input", "output"} <= sides
                        else "input" if "input" in sides
                        else "output" if "output" in sides else "unknown")
    warnings = [f"No confident {s} rail detected; annotate placement_{s}_nets."
                for s in ("input", "output") if not any(d["role"] == s and d["confidence"] >= 0.8 for d in resolved.values())]
    unknown = {ref: sorted({p for mapping in pin_roles[ref].values() for p, role in mapping.items()
                            if role == "unknown" or role.startswith("ambiguous_")})
               for ref in G if classes[ref] == "ic"}
    unknown = {ref: names for ref, names in unknown.items() if names}
    warnings.extend(f"{ref}: unresolved pin names {', '.join(names)}; add a reviewed device profile."
                    for ref, names in unknown.items())
    return {"components": components, "nets": resolved, "unresolved_pins": unknown, "warnings": warnings}
