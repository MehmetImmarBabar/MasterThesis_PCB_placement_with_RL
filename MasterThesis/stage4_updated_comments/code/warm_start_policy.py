"""PPO actor using exactly the supervised shared candidate scorer."""
import torch
from torch import nn
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from candidate_move_ranker import CandidateMoveRanker


class ScorerPPOPolicy(MultiInputActorCriticPolicy):
    def __init__(self,*args,logit_scale=1.,**kwargs):
        self.logit_scale=float(logit_scale)
        if not self.logit_scale>0:
            raise ValueError('Positive logit scale required')
        super().__init__(*args,**kwargs)

    def _build(self,lr_schedule):
        if self.action_space.n!=28:
            raise ValueError('ScorerPPOPolicy requires 28 refinement actions')
        # Independent critic, identically seeded in warm/random trials.
        self.value_head=nn.Sequential(nn.Linear(self.features_dim,128),nn.Tanh(),
                                     nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        self.actor=CandidateMoveRanker(self.observation_space,self.features_extractor.n_components,
                                      self.features_extractor_class)
        # Random neural baseline retains the same explicit heuristic prior.
        nn.init.xavier_uniform_(self.actor.head[-1].weight,gain=.1)
        nn.init.zeros_(self.actor.head[-1].bias)
        self.optimizer=self.optimizer_class(self.parameters(),lr=lr_schedule(1),**self.optimizer_kwargs)

    def get_distribution(self,obs):
        legal=obs['candidates'][:,:28,5]>.5
        if not torch.all(legal[:,0]):
            raise ValueError('No-op must be legal')
        logits=(self.logit_scale*self.actor(obs)).masked_fill(~legal,-1e9)
        return self.action_dist.proba_distribution(action_logits=logits)

    def predict_values(self,obs):
        return self.value_head(self.extract_features(obs))

    def forward(self,obs,deterministic=False):
        distribution=self.get_distribution(obs)
        actions=distribution.get_actions(deterministic=deterministic)
        return actions,self.predict_values(obs),distribution.log_prob(actions)

    def evaluate_actions(self,obs,actions):
        distribution=self.get_distribution(obs)
        return self.predict_values(obs),distribution.log_prob(actions),distribution.entropy()

    def _get_constructor_parameters(self):
        parameters=super()._get_constructor_parameters()
        parameters['logit_scale']=self.logit_scale
        return parameters
