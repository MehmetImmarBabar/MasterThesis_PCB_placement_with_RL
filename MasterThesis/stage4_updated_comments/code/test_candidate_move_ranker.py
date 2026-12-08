import unittest
import torch
import test_refinement_env
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor


class CandidateRankerTests(unittest.TestCase):
    def setup_model(self):
        torch.set_num_threads(1)
        env=test_refinement_env.RefinementTests().env((.25,.5,1.))
        obs,_=env.reset()
        obs={k:torch.as_tensor(v).unsqueeze(0) for k,v in obs.items()}
        return CandidateMoveRanker(env.observation_space,env.n_components,PCBNoMessageExtractor),obs

    def test_initial_scores_equal_heuristic_prior(self):
        model,obs=self.setup_model()
        torch.testing.assert_close(model(obs),4*obs['candidates'][:,:28,4])

    def test_shared_scoring_is_equivariant_to_candidate_order(self):
        model,obs=self.setup_model()
        torch.nn.init.normal_(model.head[-1].weight,std=.1)
        permutation=torch.cat([torch.tensor([0]),torch.randperm(27)+1])
        changed={k:v.clone() for k,v in obs.items()}
        changed['candidates'][:,:28]=obs['candidates'][:,permutation]
        torch.testing.assert_close(model(changed),model(obs)[:,permutation],rtol=1e-5,atol=1e-6)
