import unittest
import numpy as np
import torch
from supervised_move_ranking import fingerprint,metrics,ranking_loss


class RankingTests(unittest.TestCase):
    def test_metric_ties_and_illegal_actions(self):
        gains=torch.tensor([[0.,.1,.1,0.],[0.,-.1,0.,0.]])
        legal=torch.tensor([[True,True,True,False],[True,True,False,False]])
        scores=torch.tensor([[0.,1.,2.,999.],[1.,0.,999.,999.]])
        result=metrics(scores,gains,legal)
        self.assertEqual(result['oracle_tie_accuracy'],1)
        self.assertEqual(result['improving_choice_rate'],1)
        self.assertEqual(result['harmful_choice_rate'],0)
        self.assertAlmostEqual(result['mean_regret'],0)

    def test_loss_has_no_illegal_action_gradient(self):
        scores=torch.zeros((1,4),requires_grad=True)
        gains=torch.tensor([[0.,.001,.001,0.]])
        legal=torch.tensor([[True,True,True,False]])
        ranking_loss(scores,gains,legal).backward()
        self.assertEqual(scores.grad[0,3],0)
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertLess(scores.grad[0,1],0)

    def test_fingerprint_detects_state_change(self):
        obs={k:np.zeros(2,dtype=np.float32) for k in ('positions','candidates','current_idx','progress')}
        original=fingerprint(obs)
        self.assertEqual(original,fingerprint({k:v.copy() for k,v in obs.items()}))
        obs['positions'][0]=1
        self.assertNotEqual(original,fingerprint(obs))
