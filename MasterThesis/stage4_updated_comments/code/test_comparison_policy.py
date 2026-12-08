import unittest
import torch
from comparison_policy import PCBNoMessageExtractor
from gnn_policy import PCBGNNExtractor
import test_refinement_env


class ComparisonPolicyTests(unittest.TestCase):
    def test_ablation_ignores_edges_and_keeps_parameters_and_gradients(self):
        env = test_refinement_env.RefinementTests().env()
        obs, _ = env.reset()
        obs = {k: torch.as_tensor(v).unsqueeze(0) for k,v in obs.items()}
        gnn = PCBGNNExtractor(env.observation_space,env.n_components)
        mlp = PCBNoMessageExtractor(env.observation_space,env.n_components)
        mlp.load_state_dict(gnn.state_dict())
        self.assertEqual(sum(p.numel() for p in gnn.parameters()),
                         sum(p.numel() for p in mlp.parameters()))
        altered = dict(obs, adj_norm=torch.zeros_like(obs['adj_norm']))
        self.assertTrue(torch.equal(mlp(obs),mlp(altered)))
        self.assertFalse(torch.equal(gnn(obs),gnn(altered)))
        mlp(obs).sum().backward()
        self.assertGreater(mlp.gcn.gcn1.weight.grad.abs().sum().item(),0)


if __name__ == '__main__':
    unittest.main()
