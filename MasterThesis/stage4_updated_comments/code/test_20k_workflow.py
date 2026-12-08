"""Regression tests for the bounded experiment workflow."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
import networkx as nx
from placement_utils import randomized_valid_layout
from ppo_full_placement import GNNPPOCallback
from rl_env import PCBPlacementEnv


class WorkflowTests(unittest.TestCase):
    def test_step_preserves_valid_connector_corner_rotation(self):
        env = PCBPlacementEnv.__new__(PCBPlacementEnv)
        env.components = ["J1"]
        env.n_components = 1
        env.current_step = 0
        env.sizes = {"J1": (11.37, 11.01)}
        env.offsets = {"J1": (2.545, -0.305)}
        env.board_w, env.board_h = 41.25, 34.75
        env.positions, env.rotations, env._connector_edge = {}, {}, {}
        env.connector_refs = {"J1"}
        env.candidates = [(5.7, 3.14, 270, 0.0)]
        env.episode_reward, env.placement_log = 0, []
        env._compute_reward = lambda *args: 0.0
        env._get_obs = lambda: None
        env.step(0)
        self.assertEqual(env.rotations["J1"], 270)
        self.assertEqual(env._connector_edge["J1"], "left")
        self.assertTrue(env._valid_resolved_position("J1", 5.7, 3.14, *env.sizes["J1"], 270))

    def test_zero_repair_budget_preserves_raw_state(self):
        positions, rotations, edges = {"A": (1.0, 1.0)}, {"A": 0}, {}
        env = SimpleNamespace(positions=positions.copy(), rotations=rotations.copy(),
                              _connector_edge=edges.copy(), components=["A"],
                              sizes={"A": (1, 1)}, connector_refs=set(), ic_refs=set())
        self.assertFalse(randomized_valid_layout(env, "test", verbose=False, max_seconds=0))
        self.assertEqual(env.positions, positions)
        self.assertEqual(env.rotations, rotations)

    def test_metrics_use_completed_episode_and_restore_active_state(self):
        active_positions, active_rotations = {}, {}
        env = SimpleNamespace(positions=active_positions, rotations=active_rotations,
                              last_positions={"A": (1, 1), "B": (1, 1)},
                              last_rotations={"A": 0, "B": 0},
                              components=["A", "B"], sizes={}, sw_loop=[], G=nx.Graph())
        env._has_overlap = lambda *args: len(env.positions) == 2
        env._valid_resolved_position = lambda *args: not env._has_overlap()
        callback = GNNPPOCallback(env)
        callback._record_episode()
        self.assertEqual(callback.valid_episodes, [False])
        self.assertEqual(callback.overlap_episodes, [True])
        self.assertIs(env.positions, active_positions)
        self.assertIs(env.rotations, active_rotations)

    def test_checkpoint_only_after_interval_and_atomic_completion(self):
        with TemporaryDirectory(prefix="stage4_checkpoint_test_") as directory:
            callback = GNNPPOCallback(SimpleNamespace(), checkpoint_dir=Path(directory))
            callback.model = SimpleNamespace(save=lambda path: Path(path).write_bytes(b"model"))
            callback.num_timesteps = 4999
            callback._on_rollout_start()
            self.assertFalse(list(Path(directory).iterdir()))
            callback.num_timesteps = 5000
            callback._on_rollout_start()
            self.assertEqual([p.name for p in Path(directory).iterdir()], ["checkpoint_5000.zip"])
            callback._on_rollout_start()
            self.assertEqual(len(list(Path(directory).iterdir())), 1)


if __name__ == "__main__":
    unittest.main()
