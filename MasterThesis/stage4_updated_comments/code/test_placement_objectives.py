import math
from types import SimpleNamespace
import unittest
import networkx as nx
from placement_objectives import electrical_quality, QUALITY_REWARD_SCALE
from rl_env import PCBPlacementEnv


class ObjectiveTests(unittest.TestCase):
    def env(self):
        e = SimpleNamespace(board_w=40, board_h=40, positions={}, rotations={},
                            components=["A", "B", "C"], n_components=3,
                            sizes={r: (1, 1) for r in "ABC"},
                            sw_loop=[], connector_refs=set(), input_refs=set(), output_refs=set(),
                            functional_links=[{"weight": 1}], G=nx.Graph())
        e.G.add_edge("A", "B", weight=1, nets=["n"])
        e._pads_for_net = lambda ref, net: [{}]
        e._pad_distance_for_net = lambda a, b, net: math.dist(e.positions[a], e.positions[b])
        e._ratsnest_crossing_count = lambda: 0
        e._valid_resolved_position = lambda *args: True
        e.functional_total_cost = lambda: math.log1p(math.dist(e.positions['A'], e.positions['B']) / 2) if {'A','B'} <= e.positions.keys() else 0
        return e

    def test_reward_sum_equals_final_cost_with_no_repeated_charges(self):
        e = self.env()
        rewards = []
        for ref, point in (("A", (2, 2)), ("B", (10, 2)), ("C", (20, 20))):
            e.positions[ref] = point
            rewards.append(PCBPlacementEnv._compute_reward(e, ref, *point, 1, 1, 0))
        cost = electrical_quality(e)["cost"]
        self.assertAlmostEqual(sum(rewards), 1 - QUALITY_REWARD_SCALE * cost)
        # Adding an unrelated component doesn't charge the same connections again.
        self.assertAlmostEqual(rewards[-1], 1)

    def test_nearer_support_has_lower_electrical_cost(self):
        e = self.env()
        e.positions = {"A": (1, 1), "B": (3, 1)}
        near = electrical_quality(e)["cost"]
        e.positions["B"] = (25, 1)
        self.assertLess(near, electrical_quality(e)["cost"])

    def test_weights_explicit_and_contributions_sum(self):
        e = self.env()
        e.positions = {"A": (1, 1), "B": (10, 1)}
        result = electrical_quality(e)
        self.assertAlmostEqual(result["cost"], sum(result["weighted_terms"].values()))
        self.assertGreater(result["weighted_terms"]["functional"], result["weighted_terms"]["pad_length"])

    def test_terminal_invalidity_is_penalized(self):
        e = self.env()
        e.positions = {"A": (1, 1), "B": (3, 1), "C": (5, 5)}
        e._valid_resolved_position = lambda ref, *args: ref != "C"
        result = PCBPlacementEnv._compute_reward(e, "C", 5, 5, 1, 1, 0)
        self.assertAlmostEqual(result, -QUALITY_REWARD_SCALE * electrical_quality(e)["cost"] - 10)


if __name__ == "__main__":
    unittest.main()
