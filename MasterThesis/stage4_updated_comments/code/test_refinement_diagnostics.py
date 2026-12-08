import unittest
import numpy as np
import test_refinement_env
from diagnose_refinement import probe_actions
from placement_objectives import QUALITY_REWARD_SCALE


class DiagnosticTests(unittest.TestCase):
    def test_probe_restores_state_and_matches_step_reward(self):
        env = test_refinement_env.RefinementTests().env()
        state = env.snapshot()
        before = env.last_quality.copy()
        gains = probe_actions(env)
        self.assertEqual(state,env.snapshot())
        self.assertEqual(before,env.last_quality)
        self.assertEqual(gains[0],0)
        for action in np.flatnonzero(np.logical_not(env.rejected)):
            env.reset()
            _,reward,_,_,_ = env.step(int(action))
            self.assertAlmostEqual(reward,QUALITY_REWARD_SCALE*gains[action])
