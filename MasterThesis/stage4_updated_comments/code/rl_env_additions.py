"""
rl_env_additions.py
===================
FullPCBPlacementEnv — end-to-end placement environment for GNN-PPO.

Inherits ALL reward, geometry, candidate generation, and constraint logic
from PCBPlacementEnv.  The only change is the observation space: instead
of the flat numpy vector used by the MlpPolicy, we return a Dict containing
the graph structure (node features + normalised adjacency) alongside the
dynamic placement state.  The PPO policy (PCBGNNExtractor) reads this Dict
and processes it through a 3-layer GCN.

Key differences from PCBPlacementEnv
-------------------------------------
  1. observation_space : spaces.Dict  (not a flat Box)
  2. _get_obs()        : returns dict of numpy arrays (not a flat array)
  3. Static attributes/connectivity are cached. With dynamic_nodes=True, live
     rotation observations are added; the version-2 encoder joins these and
     positions/placed flags to the static attributes before message passing.

Everything else — reset(), step(), reward shaping, candidate generation,
connector snapping — is inherited unchanged.
"""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from graph_converter import build_adj_norm, build_node_features, NODE_FEAT_DIM
from rl_env import CANDIDATE_FEATURES, MAX_CANDIDATES, PCBPlacementEnv, candidate_score_feature


class FullPCBPlacementEnv(PCBPlacementEnv):
    """
    Full-board placement environment returning Dict observations.

    Places ALL components from an empty board — no separate anchor phase,
    no warm-start positions.  The GCN inside the PPO policy learns which
    component to prioritise and where to place it from the netlist graph.

    Observation keys
    ----------------
    node_feats  : (N, NODE_FEAT_DIM)           — static per episode
    adj_norm    : (N, N)                        — static per episode
    positions   : (N, 3)  x_norm, y_norm, flag — dynamic, updated each step
    candidates  : (MAX_CANDIDATES, CAND_F)      — dynamic, legal placements
    current_idx : (1,)                          — index of component to place
    progress    : (1,)                          — fraction of N placed
    """

    def __init__(self, G, component_data: dict, grid_step_mm: float = 1.0,dynamic_nodes=False):
        # Flag tells _get_obs() to return zero-filled placeholders during the
        # parent __init__'s internal reset() call (result is discarded).
        self._gnn_obs_ready = False
        self.include_node_state = bool(dynamic_nodes)
        self._static_node_feats: np.ndarray | None = None
        self._static_adj_norm:   np.ndarray | None = None

        super().__init__(
            G,
            component_data,
            grid_step_mm=grid_step_mm,
            anchor_only=False,   # place ALL components
        )

        # Build static graph tensors now that the parent is fully initialised
        self._static_node_feats = build_node_features(self)   # (N, 11)
        self._static_adj_norm   = build_adj_norm(self)         # (N, N)
        self._gnn_obs_ready     = True

        # Override observation space to Dict
        N = self.n_components
        self.observation_space = spaces.Dict({
            "node_feats": spaces.Box(
                low=-np.inf, high=np.inf,
                shape=(N, NODE_FEAT_DIM), dtype=np.float32,
            ),
            "adj_norm": spaces.Box(
                low=0.0, high=1.0,
                shape=(N, N), dtype=np.float32,
            ),
            "positions": spaces.Box(
                low=-1.0, high=1.0,
                shape=(N, 3), dtype=np.float32,
            ),
            "candidates": spaces.Box(
                low=-1.0, high=1.0,
                shape=(MAX_CANDIDATES, CANDIDATE_FEATURES), dtype=np.float32,
            ),
            "current_idx": spaces.Box(
                low=0.0, high=float(N - 1),
                shape=(1,), dtype=np.float32,
            ),
            "progress": spaces.Box(
                low=0.0, high=1.0,
                shape=(1,), dtype=np.float32,
            ),
        })

        if self.include_node_state:
            self.observation_space.spaces['rotations']=spaces.Box(
                low=-1.,high=1.,shape=(N,2),dtype=np.float32)
        # Parent initialization has already reset geometry/candidates. A second
        # reset is unnecessary; subsequent observations use the now-ready tensors.

    # ── Observation ──────────────────────────────────────────────────────────

    def _get_obs(self) -> dict | np.ndarray:
        """
        Return Dict observation for GNN-PPO.

        Falls back to zero-filled Dict during the parent __init__ reset —
        that observation is immediately discarded and never seen by the model.
        """
        N = getattr(self, "n_components", 1)

        if not getattr(self, "_gnn_obs_ready", False):
            # Called during parent __init__ before static tensors exist
            placeholder = {
                "node_feats":  np.zeros((N, NODE_FEAT_DIM), dtype=np.float32),
                "adj_norm":    np.zeros((N, N),             dtype=np.float32),
                "positions":   np.zeros((N, 3),             dtype=np.float32),
                "candidates":  np.zeros((MAX_CANDIDATES, CANDIDATE_FEATURES),
                                        dtype=np.float32),
                "current_idx": np.zeros(1, dtype=np.float32),
                "progress":    np.zeros(1, dtype=np.float32),
            }
            if self.include_node_state:
                placeholder['rotations']=np.zeros((N,2),dtype=np.float32)
            return placeholder

        # ── Dynamic: per-component placement state ────────────────────────
        positions = np.zeros((N, 3), dtype=np.float32)
        for i, ref in enumerate(self.components):
            if ref in self.positions:
                x, y = self.positions[ref]
                positions[i, 0] = x / max(self.board_w, 1e-6)
                positions[i, 1] = y / max(self.board_h, 1e-6)
                positions[i, 2] = 1.0   # placed flag

        # ── Dynamic: legal candidates for the current component ───────────
        candidates = np.zeros((MAX_CANDIDATES, CANDIDATE_FEATURES), dtype=np.float32)
        for i, (x, y, rotation, score) in enumerate(self.candidates[:MAX_CANDIDATES]):
            theta = np.deg2rad(rotation)
            candidates[i, 0] = x / max(self.board_w, 1e-6)
            candidates[i, 1] = y / max(self.board_h, 1e-6)
            candidates[i, 2] = float(np.sin(theta))
            candidates[i, 3] = float(np.cos(theta))
            candidates[i, 4] = candidate_score_feature(score)
            candidates[i, 5] = 1.0   # valid-candidate flag

        step        = min(self.current_step, N - 1)
        current_idx = np.array([float(step)], dtype=np.float32)
        progress    = np.array(
            [self.current_step / max(self.n_components, 1)], dtype=np.float32
        )

        observation = {
            "node_feats":  self._static_node_feats,
            "adj_norm":    self._static_adj_norm,
            "positions":   positions,
            "candidates":  candidates,
            "current_idx": current_idx,
            "progress":    progress,
        }
        if self.include_node_state:
            rotations=np.zeros((N,2),dtype=np.float32)
            for i,ref in enumerate(self.components):
                if ref in self.positions:
                    angle=np.deg2rad(self.rotations.get(ref,0))
                    rotations[i]=np.sin(angle),np.cos(angle)
            observation['rotations']=rotations
        return observation

    # ── Diagnostics ──────────────────────────────────────────────────────────

    def get_graph_tensor(self):
        """Return (node_feats_tensor, adj_norm_tensor) for diagnostic use."""
        import torch
        nodes=self._static_node_feats
        if self.include_node_state:
            obs=self._get_obs()
            nodes=np.concatenate([nodes,obs['positions'],obs['rotations']],axis=1)
        return (
            torch.from_numpy(nodes),
            torch.from_numpy(self._static_adj_norm),
        )

    def get_observation_dict(self) -> dict:
        """Return current observation dict (alias for external callers)."""
        return self._get_obs()

    def compute_action_mask(self) -> np.ndarray:
        """
        Return boolean mask (MAX_CANDIDATES,) where True = valid action.

        Actions beyond len(self.candidates) are masked out.  The PPO policy
        does not apply this mask by default; it is provided for evaluation
        and analysis purposes.
        """
        mask = np.zeros(MAX_CANDIDATES, dtype=bool)
        mask[: len(self.candidates)] = True
        return mask
