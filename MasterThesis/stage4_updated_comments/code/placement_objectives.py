"""Versioned, dimensionless electrical objective shared by training/evaluation.

Geometry validity is a prerequisite for selecting/exporting a layout. The
electrical weights are experimental preferences, not electrical sign-off rules.
"""
import math

OBJECTIVE_VERSION = "electrical_delta_v1"
QUALITY_WEIGHTS = {"functional": 0.65, "pad_length": 0.15,
                   "switch_area": 0.10, "crossings": 0.05, "io_side": 0.05}
QUALITY_REWARD_SCALE = 10.0


def electrical_quality(env):
    diagonal = max(math.hypot(env.board_w, env.board_h), 1e-6)
    total_link_weight = sum(link["weight"] for link in env.functional_links)
    functional = env.functional_total_cost() / max(total_link_weight, 1.0)
    pad_total = 0.0
    full_edge_weight = 0.0
    for source, target, edge in env.G.edges(data=True):
        weight = float(edge.get("weight", 1))
        for net in edge.get("nets", []):
            if net == "_sw_proximity":
                continue
            # Only meaningful pad relationships contribute to the denominator.
            if not env._pads_for_net(source, net) or not env._pads_for_net(target, net):
                continue
            full_edge_weight += weight
            if source in env.positions and target in env.positions:
                distance = env._pad_distance_for_net(source, target, net)
                if distance is not None:
                    pad_total += weight * distance
    # Fixed full-graph denominator prevents a new edge from reducing the
    # crossing cost just by changing its normalization.
    edge_count = env.G.number_of_edges()
    crossings = env._ratsnest_crossing_count() / max(edge_count * (edge_count - 1) / 2, 1)
    points = [env.positions[r] for r in env.sw_loop if r in env.positions]
    area = 0.0
    if len(points) >= 2:
        xs, ys = zip(*points)
        area = (max(xs) - min(xs)) * (max(ys) - min(ys))
    # Use identified connector groups, not the controller's geometric centre.
    inputs = [env.positions[r] for r in env.connector_refs & env.input_refs if r in env.positions]
    outputs = [env.positions[r] for r in env.connector_refs & env.output_refs if r in env.positions]
    io_total = 0
    io_count = len((env.input_refs | env.output_refs) - env.connector_refs)
    has_io = bool(env.connector_refs & env.input_refs) and bool(env.connector_refs & env.output_refs)
    if inputs and outputs:
        a = tuple(sum(p[i] for p in inputs) / len(inputs) for i in (0, 1))
        b = tuple(sum(p[i] for p in outputs) / len(outputs) for i in (0, 1))
        for side, refs in (("input", env.input_refs), ("output", env.output_refs)):
            for ref in refs - env.connector_refs:
                if ref not in env.positions:
                    continue
                x, y = env.positions[ref]
                da, db = math.hypot(x - a[0], y - a[1]), math.hypot(x - b[0], y - b[1])
                io_total += (da > db) if side == "input" else (db > da)
    values = dict(functional=functional, pad_length=pad_total / max(full_edge_weight * diagonal, 1e-6),
                  switch_area=area / max(env.board_w * env.board_h, 1e-6),
                  crossings=crossings, io_side=io_total / max(io_count, 1))
    # Do not dilute recognized objectives with absent relationships.
    active = {name: weight for name, weight in QUALITY_WEIGHTS.items()
              if not (name == "functional" and not total_link_weight)
              and not (name == "pad_length" and not full_edge_weight)
              and not (name == "switch_area" and len(env.sw_loop) < 2)
              and not (name == "io_side" and not has_io)}
    normalization = sum(active.values()) or 1.0
    contributions = {name: active.get(name, 0) * value / normalization for name, value in values.items()}
    return dict(version=OBJECTIVE_VERSION, cost=sum(contributions.values()),
                terms=values, weighted_terms=contributions)
