import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import numpy as np
import torch
from stable_baselines3 import PPO
import test_refinement_env
from gnn_policy import DynamicPCBGNNExtractor
from comparison_policy import DynamicPCBNoMessageExtractor
from warm_start_policy import ScorerPPOPolicy
from rl_env_additions import FullPCBPlacementEnv
from placement_objectives import electrical_quality


class DynamicEncoderTests(unittest.TestCase):
    def env(self):
        torch.set_num_threads(1)
        return test_refinement_env.RefinementTests().env((.25,.5,1.),dynamic_nodes=True)

    def tensors(self,obs):
        return {k:torch.as_tensor(v).unsqueeze(0) for k,v in obs.items()}

    def test_neighbour_motion_reaches_current_embedding_through_messages(self):
        env=self.env()
        torch.manual_seed(7)
        gnn=DynamicPCBGNNExtractor(env.observation_space,env.n_components,latent_dim=16)
        mlp=DynamicPCBNoMessageExtractor(env.observation_space,env.n_components,latent_dim=16)
        mlp.load_state_dict(gnn.state_dict())
        before=self.tensors(env._get_obs())
        env.positions['C1']=(18,10)
        after=self.tensors(env._get_obs())
        self.assertTrue(torch.equal(before['node_feats'],after['node_feats']))
        self.assertFalse(torch.allclose(gnn(before)[:,:16],gnn(after)[:,:16]))
        torch.testing.assert_close(mlp(before)[:,:16],mlp(after)[:,:16])
        self.assertEqual(sum(p.numel() for p in gnn.parameters()),sum(p.numel() for p in mlp.parameters()))

    def test_rotation_changes_embedding_and_observations_stay_valid(self):
        env=self.env()
        gnn=DynamicPCBGNNExtractor(env.observation_space,env.n_components,latent_dim=16)
        before=self.tensors(env._get_obs())
        env.rotations['R1']=90
        obs=env._get_obs()
        self.assertTrue(env.observation_space.contains(obs))
        self.assertFalse(torch.allclose(gnn(before)[:,:32],gnn(self.tensors(obs))[:,:32]))
        self.assertEqual(env.get_graph_tensor()[0].shape[-1],16)

    def test_batched_graphs_equal_independent_graph_evaluations(self):
        env=self.env()
        model=DynamicPCBGNNExtractor(env.observation_space,env.n_components,latent_dim=16)
        obs=self.tensors(env._get_obs())
        batch={k:v.repeat(2,*([1]*(v.ndim-1))) for k,v in obs.items()}
        batch['adj_norm'][1]=torch.eye(env.n_components)
        expected=torch.cat([model({k:v[i:i+1] for k,v in batch.items()}) for i in range(2)])
        torch.testing.assert_close(model(batch),expected,rtol=1e-5,atol=1e-6)

    def test_dynamic_policy_trains_and_reloads(self):
        env=self.env()
        model=PPO(ScorerPPOPolicy,env,n_steps=4,batch_size=4,n_epochs=1,device='cpu',
            policy_kwargs=dict(features_extractor_class=DynamicPCBGNNExtractor,
                features_extractor_kwargs=dict(n_components=env.n_components,latent_dim=16)))
        model.learn(8)
        obs,_=env.reset()
        expected,_=model.predict(obs,deterministic=True)
        self.assertFalse(env.rejected[int(expected)])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'model.zip'
            model.save(path)
            actual,_=PPO.load(path,device='cpu').predict(obs,deterministic=True)
            self.assertEqual(int(actual),int(expected))

    def test_final_cost_does_not_mutate_delta_reward_state(self):
        from main_comparison import _final_cost
        env=self.env()
        state=env.snapshot()
        env._previous_quality_cost=123.
        with patch.object(env,'_compute_reward',side_effect=AssertionError('must not replay rewards')):
            self.assertEqual(_final_cost(env),round(electrical_quality(env)['cost'],6))
            self.assertEqual(_final_cost(env),round(electrical_quality(env)['cost'],6))
        self.assertEqual(env._previous_quality_cost,123.)
        self.assertEqual(env.snapshot(),state)

    def test_full_environment_resets_only_once_during_initialization(self):
        source=self.env()
        class CountResets(FullPCBPlacementEnv):
            def reset(self,*args,**kwargs):
                self.reset_count=getattr(self,'reset_count',0)+1
                return super().reset(*args,**kwargs)
        data=dict(board=dict(width_mm=source.board_w,height_mm=source.board_h),components=source.comp_data)
        env=CountResets(source.G,data,dynamic_nodes=True)
        self.assertEqual(env.reset_count,1)
        self.assertTrue(env.observation_space.contains(env._get_obs()))
