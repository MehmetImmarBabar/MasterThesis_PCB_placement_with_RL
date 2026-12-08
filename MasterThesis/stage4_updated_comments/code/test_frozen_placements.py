import unittest
import torch
import test_refinement_env
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from evaluate_frozen_placements import choose_action,run_trajectory


class FrozenTests(unittest.TestCase):
    def test_untrained_shared_prior_chooses_same_move_as_heuristic(self):
        env=test_refinement_env.RefinementTests().env((.25,.5,1.))
        obs,_=env.reset()
        model=CandidateMoveRanker(env.observation_space,env.n_components,PCBNoMessageExtractor)
        model.eval().requires_grad_(False)
        before={k:v.clone() for k,v in model.state_dict().items()}
        self.assertEqual(choose_action(env,obs,'heuristic'),choose_action(env,obs,'learned',model))
        for key,value in model.state_dict().items():
            torch.testing.assert_close(value,before[key])

    def test_complete_greedy_trace_and_best_snapshot(self):
        env=test_refinement_env.RefinementTests().env((.25,.5,1.))
        data=dict(board=dict(width_mm=env.board_w,height_mm=env.board_h),components=env.comp_data)
        report,best=run_trajectory(env.G,data,env.baseline,'greedy_exact')
        self.assertEqual(report['steps'],env.horizon)
        self.assertTrue(report['terminal_valid'])
        self.assertTrue(report['best_valid'])
        self.assertLessEqual(report['best_quality']['cost'],report['baseline_cost']+1e-10)
        self.assertAlmostEqual(report['lost_improvement'],0)
        self.assertEqual(report['worsening_moves'],0)
        self.assertEqual(best.positions['J1'],env.baseline['positions']['J1'])
