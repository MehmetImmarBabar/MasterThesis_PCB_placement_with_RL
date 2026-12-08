import tempfile
from pathlib import Path
import unittest
import numpy as np
import torch
from stable_baselines3 import PPO
import test_refinement_env
from comparison_policy import PCBNoMessageExtractor
from refinement_policy import LegalRefinementPolicy


class LegalPolicyTests(unittest.TestCase):
    def test_train_predict_logprob_and_reload_respect_mask(self):
        torch.set_num_threads(1)
        env = test_refinement_env.RefinementTests().env()
        model = PPO(LegalRefinementPolicy,env,n_steps=4,batch_size=4,n_epochs=1,device='cpu',
            policy_kwargs=dict(features_extractor_class=PCBNoMessageExtractor,
                features_extractor_kwargs=dict(n_components=env.n_components)),verbose=0)
        obs,_ = env.reset()
        tensor,_ = model.policy.obs_to_tensor(obs)
        distribution = model.policy.get_distribution(tensor)
        probs = distribution.distribution.probs.detach().numpy()[0]
        self.assertTrue(np.all(probs[np.asarray(env.rejected)]==0))
        actions,_,logprobs = model.policy(tensor)
        _,reevaluated,entropy = model.policy.evaluate_actions(tensor,actions)
        torch.testing.assert_close(logprobs,reevaluated)
        self.assertTrue(torch.isfinite(entropy).all())
        for _ in range(20):
            action,_ = model.predict(obs)
            self.assertFalse(env.rejected[int(action)])
        model.learn(8)
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'model.zip'
            model.save(path)
            loaded=PPO.load(path,env=env)
            action,_=loaded.predict(obs)
            self.assertFalse(env.rejected[int(action)])
