import tempfile
from pathlib import Path
import unittest
import torch
from stable_baselines3 import PPO
import test_refinement_env
from candidate_move_ranker import CandidateMoveRanker
from comparison_policy import PCBNoMessageExtractor
from warm_start_policy import ScorerPPOPolicy


class WarmPolicyTests(unittest.TestCase):
    def test_transfer_training_masks_and_reload(self):
        torch.set_num_threads(1)
        env=test_refinement_env.RefinementTests().env((.25,.5,1.))
        model=PPO(ScorerPPOPolicy,env,n_steps=4,batch_size=4,n_epochs=1,device='cpu',seed=7,
                  policy_kwargs=dict(features_extractor_class=PCBNoMessageExtractor,
                    features_extractor_kwargs=dict(n_components=env.n_components,latent_dim=16)))
        scorer=CandidateMoveRanker(env.observation_space,env.n_components,PCBNoMessageExtractor)
        model.policy.actor.load_state_dict(scorer.state_dict())
        obs,_=env.reset()
        tensor,_=model.policy.obs_to_tensor(obs)
        torch.testing.assert_close(model.policy.actor(tensor),scorer(tensor))
        distribution=model.policy.get_distribution(tensor)
        self.assertTrue(torch.all(distribution.distribution.probs[0,env.rejected]==0))
        actions,_,logprob=model.policy(tensor)
        _,reevaluated,entropy=model.policy.evaluate_actions(tensor,actions)
        torch.testing.assert_close(logprob,reevaluated)
        self.assertTrue(torch.isfinite(entropy).all())
        optimizer_ids={id(p) for group in model.policy.optimizer.param_groups for p in group['params']}
        self.assertTrue(all(id(p) in optimizer_ids for p in model.policy.actor.parameters()))
        before={k:v.clone() for k,v in model.policy.actor.state_dict().items()}
        model.learn(8)
        self.assertTrue(any(not torch.equal(v,before[k]) for k,v in model.policy.actor.state_dict().items()))
        expected,_=model.predict(obs,deterministic=True)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip'
            model.save(path)
            loaded=PPO.load(path,device='cpu')
            actual,_=loaded.predict(obs,deterministic=True)
            self.assertEqual(int(actual),int(expected))
