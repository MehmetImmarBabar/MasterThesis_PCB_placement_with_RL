import contextlib
import io
import unittest
import numpy as np
from graph import build_graph
from placement_utils import layout_is_valid
from refinement_env import GreedyRefinementEnv


class RefinementTests(unittest.TestCase):
    def env(self, move_radii=(1.,2.,4.),dynamic_nodes=False):
        data = {"board": {"width_mm": 30, "height_mm": 30}, "components": {}}
        for ref, value, footprint in (("J1", "Input", "Connector:Test"),
                                      ("R1", "1k", "Resistor:R"), ("C1", "1u", "Capacitor:C")):
            data["components"][ref] = dict(value=value, footprint=footprint,
                footprint_full=footprint, footprint_lib=footprint.split(":")[0],
                loop_group=None, nets={"VIN": "1", "GND": "2"},
                courtyard=dict(width=2, height=2, x_offset=0, y_offset=0),
                pads=[dict(number="1", net="VIN", x_offset=0, y_offset=0)])
        baseline = dict(positions={"J1": (1.5, 15), "R1": (10, 10), "C1": (16, 10)},
                        rotations={"J1": 270, "R1": 0, "C1": 0}, connector_edges={"J1": "left"})
        with contextlib.redirect_stdout(io.StringIO()):
            return GreedyRefinementEnv(build_graph(data), data, baseline, sweeps=2,move_radii=move_radii,dynamic_nodes=dynamic_nodes)

    def test_fine_moves_preserve_action_count_and_geometry(self):
        e=self.env((.25,.5,1.))
        self.assertEqual(e.action_space.n,28)
        self.assertEqual(e.operations[1],(-.25,-.25,0))
        for action in range(28):
            e.reset()
            e.step(action)
            self.assertTrue(layout_is_valid(e))
        with self.assertRaises(ValueError):
            self.env((0.,.5,1.))

    def test_noop_preserves_layout_and_observation(self):
        e = self.env()
        initial = e.snapshot()
        obs, reward, _, _, _ = e.step(0)
        self.assertEqual(e.snapshot(), initial)
        self.assertAlmostEqual(reward, 0)
        self.assertTrue(e.observation_space.contains(obs))

    def test_all_operators_preserve_validity_and_connectors(self):
        e = self.env()
        rejected = 0
        for action in range(e.action_space.n):
            e.reset()
            connector = e.positions["J1"], e.rotations["J1"]
            _, _, _, _, info = e.step(action)
            rejected += info["rejected"]
            self.assertTrue(layout_is_valid(e))
            self.assertEqual((e.positions["J1"], e.rotations["J1"]), connector)
        self.assertGreater(rejected, 0)

    def test_best_state_cannot_be_worse_and_reset_restores_baseline(self):
        e = self.env()
        initial = e.snapshot()
        rng = np.random.default_rng(3)
        for _ in range(e.horizon):
            _, _, done, _, _ = e.step(int(rng.integers(e.action_space.n)))
        self.assertTrue(done)
        self.assertLessEqual(e.best_cost, e.baseline_cost)
        e.reset()
        self.assertEqual(e.snapshot(), initial)

    def test_greedy_local_choice_is_nonworsening(self):
        e = self.env()
        before = e.last_quality["cost"]
        action = e.greedy_action()
        e.step(action)
        self.assertLessEqual(e.last_quality["cost"], before + 1e-12)


if __name__ == "__main__":
    unittest.main()
