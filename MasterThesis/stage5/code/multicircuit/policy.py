"""
policy.py
=========
Size-agnostic actor-critic for the multi-circuit placement environment.

                   ┌──────────────── node encoder ───────────────┐
  node_x (N,27) ─► Linear 27→128 ─► 3 × [ h ← h + ReLU(LN(Â h W_l)) ] ─► h (N,128)
                                         (encoder="gcn": Â = normalised adjacency
                                          encoder="mlp": Â = I  → no message passing)

  readout   q = [ h_cur , mean(h) , mean(h_placed) , MLP(glob) ]        (4·128)
  candidate c_k = MLP(cand_k)            13 → 128 → 128
  actor     logit_k = MLP([c_k , Wq·q])   256 → 256 → 1 ,  masked to legal k
  critic    V = MLP(q)                    512 → 256 → 256 → 1

Why this shape
--------------
* Every weight matrix acts on a FEATURE dimension, never on the number of
  components or candidates, so the same network runs on an 11-part buck and
  a 131-part flyback (and on circuits it never saw).
* The GCN layers let each component's embedding carry information about its
  electrical neighbours - including neighbours that are NOT placed yet - and
  about where already-placed neighbours sit on the board (dynamic node
  features).  Three layers = 3-hop receptive field, enough to cover
  input-cap → switch → inductor → output-cap chains of a converter.
* Residual + LayerNorm keeps 3 layers stable; 128 hidden units is the
  smallest width that did not limit performance in pilot runs, compared with
  the original 11→128→128→64 network that used a fixed-size flatten head.
* encoder="mlp" is the *exact* same network with Â replaced by the identity,
  which isolates the contribution of graph message passing (ablation).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

HIDDEN = 128
N_LAYERS = 3


class _IdentityExtractor(BaseFeaturesExtractor):
    """Pass the (preprocessed) dict observation through unchanged."""

    def __init__(self, observation_space):
        super().__init__(observation_space, features_dim=1)

    def forward(self, obs):
        return obs


class GraphEncoder(nn.Module):
    def __init__(self, in_dim: int, hidden: int = HIDDEN, layers: int = N_LAYERS,
                 use_graph: bool = True):
        super().__init__()
        self.use_graph = use_graph
        self.inp = nn.Linear(in_dim, hidden)
        self.lins = nn.ModuleList(nn.Linear(hidden, hidden) for _ in range(layers))
        self.norms = nn.ModuleList(nn.LayerNorm(hidden) for _ in range(layers))

    def forward(self, x, adj, mask):
        h = F.relu(self.inp(x)) * mask.unsqueeze(-1)
        for lin, ln in zip(self.lins, self.norms):
            m = torch.bmm(adj, h) if self.use_graph else h
            h = h + F.relu(ln(lin(m)))
            h = h * mask.unsqueeze(-1)
        return h


class PointerPlacementNet(nn.Module):
    def __init__(self, node_dim: int, cand_dim: int, glob_dim: int,
                 hidden: int = HIDDEN, use_graph: bool = True):
        super().__init__()
        self.encoder = GraphEncoder(node_dim, hidden, N_LAYERS, use_graph)
        self.glob = nn.Sequential(nn.Linear(glob_dim, hidden), nn.ReLU())
        self.cand = nn.Sequential(nn.Linear(cand_dim, hidden), nn.ReLU(),
                                  nn.Linear(hidden, hidden), nn.ReLU())
        self.query = nn.Linear(4 * hidden, hidden)
        self.actor = nn.Sequential(nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
                                   nn.Linear(2 * hidden, 1))
        self.critic = nn.Sequential(nn.Linear(4 * hidden, 2 * hidden), nn.ReLU(),
                                    nn.Linear(2 * hidden, 2 * hidden), nn.ReLU(),
                                    nn.Linear(2 * hidden, 1))

    def readout(self, obs):
        x, adj, mask = obs["node_x"], obs["adj"], obs["node_mask"]
        h = self.encoder(x, adj, mask)
        B = h.shape[0]
        cur = obs["cur"].long().view(-1).clamp(0, h.shape[1] - 1)
        h_cur = h[torch.arange(B, device=h.device), cur]
        denom = mask.sum(1, keepdim=True).clamp(min=1.0)
        g_all = h.sum(1) / denom
        placed = x[..., -7] * mask                          # dynamic feature 0
        g_placed = (h * placed.unsqueeze(-1)).sum(1) / placed.sum(1, keepdim=True).clamp(min=1.0)
        return torch.cat([h_cur, g_all, g_placed, self.glob(obs["glob"])], dim=-1)

    def forward(self, obs):
        q = self.readout(obs)
        c = self.cand(obs["cand"])                                   # (B,K,H)
        qk = self.query(q).unsqueeze(1).expand(-1, c.shape[1], -1)   # (B,K,H)
        logits = self.actor(torch.cat([c, qk], dim=-1)).squeeze(-1)  # (B,K)
        logits = logits.masked_fill(obs["cand_mask"] < 0.5, -1e8)
        value = self.critic(q)
        return logits, value


class PointerPlacementPolicy(ActorCriticPolicy):
    """SB3 policy wrapper; ``encoder`` = "gcn" (GNN-PPO) or "mlp" (no graph)."""

    def __init__(self, observation_space, action_space, lr_schedule,
                 encoder: str = "gcn", hidden: int = HIDDEN, **kwargs):
        self._encoder_kind = encoder
        self._hidden = hidden
        kwargs["features_extractor_class"] = _IdentityExtractor
        kwargs.setdefault("share_features_extractor", True)
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build(self, lr_schedule) -> None:
        sp = self.observation_space.spaces
        self.net = PointerPlacementNet(
            node_dim=sp["node_x"].shape[-1], cand_dim=sp["cand"].shape[-1],
            glob_dim=sp["glob"].shape[-1], hidden=self._hidden,
            use_graph=(self._encoder_kind == "gcn"),
        )
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1),
                                              **self.optimizer_kwargs)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.update(encoder=self._encoder_kind, hidden=self._hidden)
        data.pop("features_extractor_class", None)
        return data

    # ── core ───────────────────────────────────────────────────────────────
    def _dist(self, obs):
        obs = self.extract_features(obs)
        logits, value = self.net(obs)
        return self.action_dist.proba_distribution(action_logits=logits), value

    def forward(self, obs, deterministic: bool = False):
        dist, value = self._dist(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, value, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist, value = self._dist(obs)
        return value, dist.log_prob(actions), dist.entropy()

    def get_distribution(self, obs):
        return self._dist(obs)[0]

    def predict_values(self, obs):
        return self._dist(obs)[1]

    def _predict(self, observation, deterministic: bool = False):
        return self.get_distribution(observation).get_actions(deterministic=deterministic)
