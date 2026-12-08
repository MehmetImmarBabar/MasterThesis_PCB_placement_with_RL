import unittest
import networkx as nx
import numpy as np
from functional_placement import build_relationships
from rl_env import PCBPlacementEnv, candidate_score_feature


class FunctionalTests(unittest.TestCase):
    def test_candidate_features_preserve_large_cost_differences(self):
        self.assertGreater(np.float32(candidate_score_feature(-20)), np.float32(candidate_score_feature(-30)))
        self.assertGreater(candidate_score_feature(-100), -1)

    def test_short_signal_paths_and_no_rail_flooding(self):
        g = nx.Graph()
        nodes = {"U": ("controller", ["gate", "bias", "fb"]),
                 "RG": ("resistor", ["gate", "mosgate"]),
                 "Q": ("switch", ["mosgate", "SW", "GND"]),
                 "CD": ("capacitor", ["bias", "GND"]),
                 "RF": ("resistor", ["fb", "VOUT"]),
                 "CO": ("capacitor", ["VOUT", "GND"]),
                 "TP": ("unknown", ["gate"])}
        for ref, (_, nets) in nodes.items():
            g.add_node(ref, nets=nets)
        components = {r: {"role": role} for r, (role, _) in nodes.items()}
        components["U"]["pin_roles"] = {"gate": {"GATE": "gate_drive"},
                                           "bias": {"VCC": "bias_supply"}, "fb": {"FB": "feedback"}}
        g.graph["role_detection"] = {"components": components, "nets": {"VOUT": {"role": "output"}}}
        links = build_relationships(g)
        self.assertEqual({link["target"] for link in links}, {"RG", "Q", "CD", "RF"})
        gate = next(link for link in links if link["target"] == "Q")
        self.assertEqual(gate["via"], ["RG"])
        self.assertEqual(gate["target_net"], "mosgate")

    def env(self):
        e = PCBPlacementEnv.__new__(PCBPlacementEnv)
        e.G = nx.Graph()
        e.G.add_node("U", pads=[{"net": "g", "x_offset": 0, "y_offset": 0}])
        e.G.add_node("C", pads=[{"net": "g", "x_offset": 1, "y_offset": 0}])
        e.positions, e.rotations = {"U": (0, 0)}, {"U": 0}
        link = dict(source="U", target="C", source_net="g", target_net="g", function="decoupling", weight=6, target_mm=2)
        e.functional_links = [link]
        e._functional_by_ref = {"U": [link], "C": [link]}
        e._functional_pad_offsets = {}
        e.board_w = e.board_h = 100
        e.sw_loop, e.ic_refs = [], {"U"}
        e.connector_refs = set()
        e.sizes = {"U": (2, 2), "C": (2, 2)}
        e.offsets = {}
        e.grid_cols = e.grid_rows = 100
        e.grid_step = 1.0
        return e

    def test_pad_distance_rotation_and_preference(self):
        e = self.env()
        choices = np.array([[4, 0, 0], [4, 0, 180], [15, 0, 180]], dtype=float)
        distances = e._functional_distances("C", choices, e.functional_links[0])
        np.testing.assert_allclose(distances, [5, 3, 14])
        costs = e._functional_candidate_costs("C", choices)
        self.assertLess(costs[1], costs[0])
        self.assertLess(costs[0], costs[2])

    def test_batch_and_scalar_scores_agree(self):
        e = self.env()
        choices = np.array([[4, 3, 0], [4, 3, 90], [4, 3, 180], [4, 3, 270]], dtype=float)
        actual = e._candidate_scores_batch("C", choices)
        expected = [e._candidate_score_hint("C", x, y, int(r)) for x, y, r in choices]
        np.testing.assert_allclose(actual, expected)

    def test_no_blanket_ic_edge_preference(self):
        e = self.env()
        e.positions = {}
        choices = np.array([[2, 2, 0], [50, 50, 180]], dtype=float)
        np.testing.assert_allclose(e._candidate_scores_batch("U", choices), [0, 0])

    def test_local_pool_keeps_nearby_and_global_choices(self):
        e = self.env()
        choices = np.asarray([(x, y, r) for x in range(1, 31) for y in range(1, 31)
                              for r in (0, 90, 180, 270)], dtype=float)
        local, global_choices = e._local_candidate_pool("C", choices)
        self.assertGreaterEqual(len(local), 112)
        self.assertLessEqual(len(local), 384)
        self.assertGreater(len(global_choices), 0)
        self.assertEqual(set(global_choices[:, 2]), {0, 90, 180, 270})
        self.assertLess(np.mean(np.hypot(local[:, 0], local[:, 1])),
                        np.mean(np.hypot(global_choices[:, 0], global_choices[:, 1])))
        self.assertIsNone(e._local_candidate_pool("U", choices))

    def test_controller_space_penalty_prefers_room_for_support(self):
        e = self.env()
        e.positions = {"BLOCK": (20, 20)}
        e.sizes["BLOCK"] = (10, 10)
        choices = np.asarray([[20, 20, 0], [60, 60, 0]], dtype=float)
        costs = e._support_space_costs("U", choices)
        self.assertGreater(costs[0], costs[1])
        e.positions["C"] = (2, 2)
        np.testing.assert_allclose(e._support_space_costs("U", choices), [0, 0])

    def test_vector_crossings_match_scalar_oracle(self):
        rng = np.random.default_rng(42)
        for count in (0, 2, 8, 20):
            e = PCBPlacementEnv.__new__(PCBPlacementEnv)
            e.G = nx.gnp_random_graph(count, 0.4, seed=3)
            e.positions = {node: tuple(rng.normal(size=2)) for node in e.G}
            if count > 2:
                e.positions[0] = e.positions[1]  # zero-length and touching cases
            segments = e._ratsnest_segments()
            expected = sum(not {a, b}.intersection((c, d)) and e._segments_intersect(p, q, r, s)
                           for i, (a, b, p, q) in enumerate(segments)
                           for c, d, r, s in segments[i + 1:])
            self.assertEqual(e._ratsnest_crossing_count(), expected)


if __name__ == "__main__":
    unittest.main()
