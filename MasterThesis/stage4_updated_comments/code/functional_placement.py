"""Conservative, startup-only functional relationships from pin roles and nets.

Targets are soft pad-distance objectives, not routing or thermal guarantees.
Only short resistor paths are followed; traversal stops at power/ground rails.
"""
from collections import defaultdict
from role_detection import normalize


FUNCTION_WEIGHTS = {"decoupling": 6.0, "gate_drive": 5.0, "current_sense": 5.0,
                    "feedback": 3.0, "compensation": 4.0, "power_path": 3.0}
FUNCTION_TARGETS_MM = {"decoupling": 2.0, "gate_drive": 4.0, "current_sense": 3.0,
                       "feedback": 4.0, "compensation": 3.0, "power_path": 5.0}


def build_relationships(G):
    report = G.graph.get("role_detection", {})
    rails = {n for n, info in report.get("nets", {}).items()
             if info["role"] in {"input", "output", "switching"}}
    net_refs = defaultdict(set)
    for ref, data in G.nodes(data=True):
        for net in data.get("nets", []):
            net_refs[net].add(ref)

    def ground(net):
        return normalize(net) in {"GND", "AGND", "PGND", "DGND", "SGND", "GNDPWR", "0V", "0"}

    def kind(ref):
        role = report.get("components", {}).get(ref, {}).get("role", "unknown")
        return role

    links = {}

    def add(source, target, function, source_net, target_net, via=()):
        if source == target:
            return
        key = source, target, function, source_net, target_net
        if key not in links or len(via) < len(links[key]["via"]):
            links[key] = dict(source=source, target=target, function=function,
                              source_net=source_net, target_net=target_net, via=list(via),
                              weight=FUNCTION_WEIGHTS[function], target_mm=FUNCTION_TARGETS_MM[function])

    for source, info in report.get("components", {}).items():
        if info["role"] not in {"controller", "integrated_regulator", "linear_regulator", "regulator"}:
            continue
        for net, names in info.get("pin_roles", {}).items():
            roles = set(names.values())
            if ground(net):
                continue
            functions = roles & {"gate_drive", "current_sense", "feedback", "compensation"}
            if "bias_supply" in roles:
                for target in sorted(net_refs[net] - {source}):
                    if kind(target) == "capacitor" and any(ground(n) for n in G.nodes[target].get("nets", [])):
                        add(source, target, "decoupling", net, net)
            for function in sorted(functions):
                # Feedback directly tied to a power rail is not a reason to
                # group every component on that rail around the controller.
                if net in rails:
                    continue
                queue = [(net, ())]
                visited = set()
                while queue:
                    current_net, via = queue.pop(0)
                    if current_net in visited:
                        continue
                    visited.add(current_net)
                    for target in sorted(net_refs[current_net] - {source} - set(via)):
                        target_kind = kind(target)
                        if target_kind in {"capacitor", "resistor"} or (function == "gate_drive" and target_kind == "switch"):
                            add(source, target, function, net, current_net, via)
                        # Never walk through capacitors, ground or power rails.
                        if target_kind == "resistor" and len(via) < 2:
                            for next_net in G.nodes[target].get("nets", []):
                                if next_net != current_net and not ground(next_net) and next_net not in rails:
                                    queue.append((next_net, (*via, target)))

    # Actual shared nets within the annotated commutation group, not a complete
    # clique of unrelated pads. Ground paths are deliberately not guessed here.
    for net, refs in sorted(net_refs.items()):
        if ground(net):
            continue
        members = sorted(r for r in refs if G.nodes[r].get("loop_group") == "SW")
        for i, source in enumerate(members):
            for target in members[i + 1:]:
                add(source, target, "power_path", net, net)
    return list(links.values())
