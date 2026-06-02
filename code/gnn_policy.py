"""
gnn_policy.py
=============
GNN-based feature extractor for stable-baselines3 PPO.

The GCN is embedded INSIDE the PPO policy as a custom BaseFeaturesExtractor.
Its weights are trained end-to-end by PPO gradient descent — there is no
separate pre-training or hand-crafted initialiser.

Architecture
------------
Input  : Dict observation produced by FullPCBPlacementEnv
         {
           node_feats  : (N, NODE_FEAT_DIM)   graph node features
           adj_norm    : (N, N)                Â = D^{-½}(A+I)D^{-½}
           positions   : (N, 3)                placed x_norm, y_norm, flag
           candidates  : (MAX_CAND, CAND_F)    legal placement options
           current_idx : (1,)                  index of component to place
           progress    : (1,)                  fraction placed
         }

GCN  : 3 layers  (NODE_FEAT_DIM → GCN_HIDDEN → GCN_HIDDEN → LATENT_DIM)
       with domain-guided warm-start for faster convergence.

Output : flat feature vector (LATENT_DIM*2 + MAX_CAND*CAND_F + N*3 + 1)
         fed into SB3's actor/critic MLP heads.

Usage with stable-baselines3
-----------------------------
    policy_kwargs = dict(
        features_extractor_class  = PCBGNNExtractor,
        features_extractor_kwargs = dict(n_components=N, latent_dim=64),
        net_arch = dict(pi=[256, 128], vf=[256, 128]),
    )
    model = PPO("MultiInputPolicy", env, policy_kwargs=policy_kwargs, ...)

References
----------
Kipf & Welling (2017). Semi-Supervised Classification with Graph
Convolutional Networks. ICLR 2017. arXiv:1609.02907
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from graph_converter import NODE_FEAT_DIM
from rl_env import CANDIDATE_FEATURES, MAX_CANDIDATES

# ── GCN hyper-parameters ─────────────────────────────────────────────────────

LATENT_DIM: int = 64    # per-node embedding dimension (GCN output)
GCN_HIDDEN:  int = 128  # hidden dimension for GCN layers 1 and 2


# ═════════════════════════════════════════════════════════════════════════════
#  GCN LAYERS
# ═════════════════════════════════════════════════════════════════════════════

class GCNLayer(nn.Module):
    """
    Single spectral GCN layer:  Z = Â X W + b

    Supports batched forward passes: if X is (B, N, in_features) and
    Â is (N, N) the PyTorch matmul broadcasting rule gives (B, N, out_features).
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_features, out_features))
        self.bias   = nn.Parameter(torch.zeros(out_features))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        # adj_norm: (N, N) or (B, N, N)  — broadcast handles both cases
        return adj_norm @ x @ self.weight + self.bias


class PlacementGCN(nn.Module):
    """
    3-layer GCN that maps (N, NODE_FEAT_DIM) → (N, LATENT_DIM).

    Layer activations:
      Layer 1: ReLU  (NODE_FEAT_DIM → GCN_HIDDEN)
      Layer 2: ReLU  (GCN_HIDDEN    → GCN_HIDDEN)
      Layer 3: none  (GCN_HIDDEN    → LATENT_DIM)   — linear bottleneck

    Domain-guided initialisation biases layer-1 weights toward the
    connector/IC/SW features so the GCN starts with sensible priorities
    without requiring labelled placement data.  All weights remain fully
    learnable — this is just a warm start for faster PPO convergence.
    """

    def __init__(
        self,
        node_feat_dim: int = NODE_FEAT_DIM,
        hidden_dim:    int = GCN_HIDDEN,
        latent_dim:    int = LATENT_DIM,
    ):
        super().__init__()
        self.gcn1 = GCNLayer(node_feat_dim, hidden_dim)
        self.gcn2 = GCNLayer(hidden_dim,    hidden_dim)
        self.gcn3 = GCNLayer(hidden_dim,    latent_dim)
        self._domain_init()

    def forward(self, x: torch.Tensor, adj_norm: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x        : (B, N, node_feat_dim) or (N, node_feat_dim)
        adj_norm : (N, N) or (B, N, N)  — normalised adjacency

        Returns
        -------
        (B, N, latent_dim)  — one embedding per component per batch item
        """
        if x.dim() == 2:
            x = x.unsqueeze(0)   # (1, N, D)

        h = F.relu(self.gcn1(x, adj_norm))
        h = F.relu(self.gcn2(h, adj_norm))
        h = self.gcn3(h, adj_norm)           # (B, N, latent_dim)
        return h

    def _domain_init(self) -> None:
        """
        Bias layer-1 weights toward PCB design priorities.

        Feature indices (see graph_converter.NODE_FEAT_DIM):
          0=connector  1=IC  2=SW-loop  3=input  4=output
          5=area       6=degree  7=width  8=height  9=gnd_pads  10=net_count
        """
        with torch.no_grad():
            bias = torch.zeros(NODE_FEAT_DIM, GCN_HIDDEN)
            bias[0, :16]  = 3.0    # connector → anchor priority
            bias[1, :16]  = 3.0    # IC        → anchor priority
            bias[2, :16]  = 2.0    # SW-loop   → tight clustering
            bias[3, 16:24] = 1.0   # input side
            bias[4, 16:24] = 1.0   # output side
            bias[5, 24:32] = 1.5   # area → size-aware routing
            bias[6, 24:32] = 1.5   # degree → connectivity-aware
            # Blend: 20 % domain bias on top of Xavier-uniform weights
            self.gcn1.weight.data += bias * 0.20


# ═════════════════════════════════════════════════════════════════════════════
#  SB3 FEATURE EXTRACTOR
# ═════════════════════════════════════════════════════════════════════════════

class PCBGNNExtractor(BaseFeaturesExtractor):
    """
    stable-baselines3-compatible feature extractor using a GCN.

    Receives the Dict observation from FullPCBPlacementEnv and outputs a
    flat feature vector for the PPO actor/critic MLP heads.

    Feature vector layout:
      [curr_emb | global_emb | candidates_flat | positions_flat | progress]
       LATENT    LATENT        MAX_CAND*CAND_F    N*3              1

    For our 11-component buck-converter board:
      64 + 64 + 768 + 33 + 1 = 930 features
    """

    def __init__(
        self,
        observation_space: spaces.Dict,
        n_components:      int,
        latent_dim:        int = LATENT_DIM,
    ):
        features_dim = (
            latent_dim                            # current-component GCN emb
            + latent_dim                          # global mean-pool GCN emb
            + MAX_CANDIDATES * CANDIDATE_FEATURES  # legal candidate features
            + n_components * 3                    # current placement state
            + 1                                   # progress scalar
        )
        super().__init__(observation_space, features_dim=features_dim)

        self.n_components = n_components
        self._latent = latent_dim
        self.gcn = PlacementGCN(latent_dim=latent_dim)

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Parameters
        ----------
        observations : dict of tensors, each with a leading batch dimension B
            node_feats  : (B, N, NODE_FEAT_DIM)
            adj_norm    : (B, N, N)
            positions   : (B, N, 3)
            candidates  : (B, MAX_CAND, CAND_F)
            current_idx : (B, 1)
            progress    : (B, 1)

        Returns
        -------
        (B, features_dim) flat feature tensor
        """
        node_feats  = observations["node_feats"]    # (B, N, feat_dim)
        adj_norm    = observations["adj_norm"]       # (B, N, N)
        positions   = observations["positions"]      # (B, N, 3)
        candidates  = observations["candidates"]     # (B, MAX_CAND, CAND_F)
        current_idx = observations["current_idx"]   # (B, 1)
        progress    = observations["progress"]       # (B, 1)

        B      = node_feats.shape[0]
        N      = node_feats.shape[1]
        device = node_feats.device

        # Use the first adjacency (static graph — same for all batch items)
        A = adj_norm[0] if adj_norm.dim() == 3 else adj_norm   # (N, N)

        # ── GCN forward: (B, N, LATENT_DIM) ──────────────────────────────
        node_emb = self.gcn(node_feats, A)    # (B, N, latent_dim)

        # ── Current-component embedding ───────────────────────────────────
        # current_idx holds the sequential placement step (0 … N-1); clamp
        # to N-1 in case the done flag fires before the obs is consumed.
        idx      = current_idx.long().clamp(0, N - 1).squeeze(-1)   # (B,)
        curr_emb = node_emb[torch.arange(B, device=device), idx, :]  # (B, latent)

        # ── Global graph summary (mean-pool across nodes) ─────────────────
        global_emb = node_emb.mean(dim=1)    # (B, latent_dim)

        # ── Flatten dynamic features ─────────────────────────────────────
        cand_flat = candidates.reshape(B, -1)  # (B, MAX_CAND * CAND_F)
        pos_flat  = positions.reshape(B, -1)   # (B, N * 3)

        return torch.cat([curr_emb, global_emb, cand_flat, pos_flat, progress], dim=1)
