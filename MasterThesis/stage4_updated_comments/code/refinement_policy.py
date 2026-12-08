"""Categorical PPO policy with observation-derived legal refinement actions."""
import torch
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.distributions import CategoricalDistribution


class LegalRefinementPolicy(MultiInputActorCriticPolicy):
    def _set_mask(self, obs):
        if self.action_space.n != 28:
            raise ValueError('LegalRefinementPolicy requires the 28-action refinement environment')
        self._legal_mask = obs['candidates'][:, :self.action_space.n, 5] > .5
        if not torch.all(self._legal_mask[:,0]):
            raise ValueError('Refinement no-op must always be legal')

    def extract_features(self, obs, features_extractor=None):
        self._set_mask(obs)
        return super().extract_features(obs,features_extractor)

    def get_distribution(self, obs):
        # SB3 prediction bypasses the overridden extract_features method.
        self._set_mask(obs)
        return super().get_distribution(obs)

    def _get_action_dist_from_latent(self, latent_pi):
        if not isinstance(self.action_dist,CategoricalDistribution):
            raise TypeError('Refinement requires categorical actions')
        logits = self.action_net(latent_pi)
        logits = logits.masked_fill(~self._legal_mask, -1e9)
        return self.action_dist.proba_distribution(action_logits=logits)
