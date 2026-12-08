"""
env.py
======
MultiCircuitPlacementEnv - one Gymnasium environment that serves MANY circuits
(different topologies, component counts and board sizes) with a FIXED
observation/action interface, so a single policy can be trained on all of them
and applied to circuits it has never seen.

Episode
-------
reset() samples a circuit (and, for training, a randomly stretched board
outline), then components are placed one per step in a fixed order
(connectors -> ICs -> remaining by area, as in the original rl_env.py).
At each step the agent picks one of <= K legal candidate placements
(position + rotation) produced by core.candidates().

Observation (all padded to MAX_NODES / K, masks mark the real entries)
-----------
  node_x    (MAX_NODES, NODE_FEATURES)  static + dynamic node features
  adj       (MAX_NODES, MAX_NODES)      D^-1/2 (A + I) D^-1/2, zero padded
  node_mask (MAX_NODES,)                1 for real components
  cur       (1,)                        index of the component being placed
  cand      (K, CAND_FEATURES)          candidate features (see _cand_obs)
  cand_mask (K,)                        1 for real candidates
  glob      (GLOBAL_FEATURES,)          board / progress features

Reward
------
  shaped   (default): r_t = -REWARD_SCALE * (J(s_{t+1}) - J(s_t))
           potential-based, so the undiscounted return is exactly
           -REWARD_SCALE * J(final layout): maximising return == minimising
           the same objective that SA and the evaluation use.
  terminal (ablation): 0 until the last step, then -REWARD_SCALE * J(final).
"""

from __future__ import annotations

import contextlib
import io
import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .circuits import load_circuit
from .core import (NODE_CLASSES, CircuitInstance, Layout, build_instance,
                   candidates)

MAX_NODES = 136
K_CANDIDATES = 128
NODE_STATIC = len(NODE_CLASSES) + 5 + 3 + 3      # 20
NODE_DYNAMIC = 7
NODE_FEATURES = NODE_STATIC + NODE_DYNAMIC       # 27
CAND_FEATURES = 13
GLOBAL_FEATURES = 8
REWARD_SCALE = 5.0

# PCB_NO_HINTS=1: hide the netlist-derived candidate features (heuristic score,
# score rank, d_wl, d_loop, d_therm, d_io), so that information about which
# parts are connected can only reach the policy through the graph (adj).
NO_HINTS = __import__("os").environ.get("PCB_NO_HINTS", "") == "1"
HINT_COLS = [5, 6, 7, 8, 9, 10]


def _build_quiet(payload, scale):
    with contextlib.redirect_stdout(io.StringIO()):
        return build_instance(payload, board_scale=scale)


class InstanceCache:
    """Builds each (circuit, board-scale) instance once per process."""

    def __init__(self):
        self.payloads: dict = {}
        self.inst: dict = {}
        self.static: dict = {}

    def get(self, name: str, scale=(1.0, 1.0)) -> CircuitInstance:
        key = (name, round(scale[0], 3), round(scale[1], 3))
        if key not in self.inst:
            if name not in self.payloads:
                self.payloads[name] = load_circuit(name)
            self.inst[key] = _build_quiet(self.payloads[name], (key[1], key[2]))
        return self.inst[key]

    def static_obs(self, inst: CircuitInstance, max_nodes: int):
        key = (inst.name, inst.scale)
        if key not in self.static:
            self.static[key] = (static_node_features(inst, max_nodes),
                                normalised_adjacency(inst, max_nodes))
        return self.static[key]


def static_node_features(inst: CircuitInstance, max_nodes: int) -> np.ndarray:
    X = np.zeros((max_nodes, NODE_STATIC), dtype=np.float32)
    N = inst.n
    W, H = inst.board_w, inst.board_h
    for i in range(N):
        X[i, NODE_CLASSES.index(inst.cls[i]) if inst.cls[i] in NODE_CLASSES else -1] = 1.0
    o = len(NODE_CLASSES)
    X[:N, o + 0] = inst.is_sw
    X[:N, o + 1] = inst.is_heat
    X[:N, o + 2] = inst.is_input
    X[:N, o + 3] = inst.is_output
    X[:N, o + 4] = inst.is_power
    o += 5
    X[:N, o + 0] = np.clip(inst.w / W, 0, 1)
    X[:N, o + 1] = np.clip(inst.h / H, 0, 1)
    X[:N, o + 2] = np.sqrt(inst.w * inst.h) / inst.L_ref
    o += 3
    X[:N, o + 0] = np.log1p(inst.degree) / 3.0
    X[:N, o + 1] = np.clip(inst.n_pads / 16.0, 0, 2)
    X[:N, o + 2] = np.clip(inst.n_nets / 8.0, 0, 2)
    return X


def normalised_adjacency(inst: CircuitInstance, max_nodes: int) -> np.ndarray:
    N = inst.n
    A = np.zeros((max_nodes, max_nodes), dtype=np.float32)
    A[:N, :N] = inst.adj / max(float(inst.adj.max()), 1e-6)
    A[np.arange(N), np.arange(N)] += 1.0
    d = A.sum(axis=1)
    inv = np.where(d > 0, 1.0 / np.sqrt(np.maximum(d, 1e-9)), 0.0).astype(np.float32)
    return (inv[:, None] * A * inv[None, :]).astype(np.float32)


class MultiCircuitPlacementEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, circuits: list[str], max_nodes: int = MAX_NODES,
                 K: int = K_CANDIDATES, cand_mode: str = "heuristic",
                 reward_mode: str = "shaped", weights: dict | None = None,
                 board_aug: tuple | None = (0.9, 1.25), sample_power: float = -0.5,
                 seed: int = 0, max_util: float = 0.6):
        super().__init__()
        self.circuits = list(circuits)
        self.max_nodes, self.K = max_nodes, K
        self.cand_mode, self.reward_mode = cand_mode, reward_mode
        self.weights = weights
        self.board_aug = board_aug
        self.max_util = max_util
        self.rng = np.random.default_rng(seed)
        self.cache = InstanceCache()
        sizes = np.array([self.cache.get(c).n for c in self.circuits], dtype=float)
        if sizes.max() > max_nodes:
            raise ValueError(f"circuit with {int(sizes.max())} parts > max_nodes={max_nodes}")
        p = sizes ** sample_power
        self.p = p / p.sum()
        self._forced: tuple | None = None

        self.action_space = spaces.Discrete(K)
        self.observation_space = spaces.Dict({
            "node_x": spaces.Box(-10, 10, (max_nodes, NODE_FEATURES), np.float32),
            "adj": spaces.Box(0, 1, (max_nodes, max_nodes), np.float32),
            "node_mask": spaces.Box(0, 1, (max_nodes,), np.float32),
            "cur": spaces.Box(0, max_nodes, (1,), np.float32),
            "cand": spaces.Box(-10, 10, (K, CAND_FEATURES), np.float32),
            "cand_mask": spaces.Box(0, 1, (K,), np.float32),
            "glob": spaces.Box(-10, 10, (GLOBAL_FEATURES,), np.float32),
        })

    # ── control from outside (evaluation) ───────────────────────────────────
    def force_next(self, circuit: str, scale=(1.0, 1.0)) -> None:
        """Make the next reset() use this circuit/board (evaluation)."""
        self._forced = (circuit, tuple(scale))

    # ── gym API ────────────────────────────────────────────────────────────
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        options = options or {}
        if "circuit" in options:
            self._forced = (options["circuit"], tuple(options.get("scale", (1.0, 1.0))))
        if self._forced is not None:
            name, scale = self._forced
            self._forced = None
        else:
            name = self.circuits[self.rng.choice(len(self.circuits), p=self.p)]
            scale = self._sample_scale(name)
        self.inst = self.cache.get(name, scale)
        self.static_x, self.adj = self.cache.static_obs(self.inst, self.max_nodes)
        self.node_mask = np.zeros(self.max_nodes, dtype=np.float32)
        self.node_mask[: self.inst.n] = 1.0
        self.layout = Layout(self.inst, self.weights)
        self.queue = [int(i) for i in self.inst.movable]   # still to place (fixed parts are pre-placed)
        self.qi = 0
        self.t = 0
        self.J = 0.0
        self.ep_return = 0.0
        self._advance_to_placeable()
        return self._obs(), {}

    def _sample_scale(self, name):
        if not self.board_aug:
            return (1.0, 1.0)
        base = self.cache.get(name)
        area = float(np.sum(base.w * base.h))
        lo, hi = self.board_aug
        for _ in range(20):
            sx = round(float(self.rng.uniform(lo, hi)) / 0.05) * 0.05
            sy = round(float(self.rng.uniform(lo, hi)) / 0.05) * 0.05
            if area / (base.board_w * sx * base.board_h * sy) <= self.max_util:
                return (sx, sy)
        return (1.0, 1.0)

    def _advance_to_placeable(self) -> None:
        """Generate candidates for component t; skip (and penalise) dead ends."""
        while self.qi < len(self.queue):
            self.t = self.queue[self.qi]
            self.cs = candidates(self.layout, self.t, K=self.K, mode=self.cand_mode, rng=self.rng)
            if self.cs is not None and len(self.cs) > 0:
                return
            self.layout.failed[self.t] = True
            self.qi += 1
        self.t = self.inst.n
        self.cs = None

    def step(self, action):
        a = int(action)
        cs = self.cs
        if a >= len(cs):
            a = 0                       # masked in the policy; safety fallback
        i = self.t
        self.layout.place(i, float(cs.x[a]), float(cs.y[a]), int(cs.rot[a]))
        self.qi += 1
        self._advance_to_placeable()
        done = self.qi >= len(self.queue)

        terms = self.layout.terms()
        J_new = terms["J"]
        if self.reward_mode == "terminal":
            reward = -REWARD_SCALE * J_new if done else 0.0
        else:
            reward = -REWARD_SCALE * (J_new - self.J)
        self.J = J_new
        self.ep_return += reward
        info = {}
        if done:
            info = {"circuit": self.inst.name, "scale": self.inst.scale, "terms": terms,
                    "placement": self.layout.as_dict(), "ep_return": self.ep_return}
        return self._obs(), float(reward), done, False, info

    # ── observation ────────────────────────────────────────────────────────
    def _obs(self) -> dict:
        inst, L = self.inst, self.layout
        N, M = inst.n, self.max_nodes
        W, H = inst.board_w, inst.board_h
        dyn = np.zeros((M, NODE_DYNAMIC), dtype=np.float32)
        P = L.placed
        cx = (L.rects[:N, 0] + L.rects[:N, 2]) / 2
        cy = (L.rects[:N, 1] + L.rects[:N, 3]) / 2
        th = np.deg2rad(L.rot[:N])
        dyn[:N, 0] = P
        dyn[:N, 1] = np.where(P, cx / W, 0)
        dyn[:N, 2] = np.where(P, cy / H, 0)
        dyn[:N, 3] = np.where(P, np.sin(th), 0)
        dyn[:N, 4] = np.where(P, np.cos(th), 0)
        cur = min(self.t, N - 1)
        dyn[cur, 5] = 1.0 if self.t < N else 0.0
        dyn[:N, 6] = np.arange(N) / max(N, 1)
        node_x = np.concatenate([self.static_x, dyn], axis=1)

        cand, cmask = self._cand_obs()
        area = float(np.sum(inst.w * inst.h))
        glob = np.array([
            self.t / max(N, 1), min(W / inst.L_ref, 5), min(H / inst.L_ref, 5),
            area / (W * H), N / 100.0, float(P.sum()) / max(N, 1),
            min(self.J, 10.0) / 5.0, min(W / H, 5) / 3.0,
        ], dtype=np.float32)
        return {
            "node_x": node_x.astype(np.float32), "adj": self.adj,
            "node_mask": self.node_mask, "cur": np.array([cur], dtype=np.float32),
            "cand": cand, "cand_mask": cmask, "glob": glob,
        }

    def _cand_obs(self):
        K = self.K
        cand = np.zeros((K, CAND_FEATURES), dtype=np.float32)
        mask = np.zeros(K, dtype=np.float32)
        cs = self.cs
        if cs is None or len(cs) == 0:
            mask[0] = 1.0
            return cand, mask
        inst = self.inst
        n = min(len(cs), K)
        W, H = inst.board_w, inst.board_h
        cx = (cs.rects[:n, 0] + cs.rects[:n, 2]) / 2
        cy = (cs.rects[:n, 1] + cs.rects[:n, 3]) / 2
        th = np.deg2rad(cs.rot[:n])
        s = cs.score[:n]
        z = (s - s.max()) / (s.std() + 1e-6)
        rw = cs.rects[:n, 2] - cs.rects[:n, 0]
        rh = cs.rects[:n, 3] - cs.rects[:n, 1]
        Nn = float(inst.n)
        cand[:n, 0] = cx / W
        cand[:n, 1] = cy / H
        cand[:n, 2] = np.sin(th)
        cand[:n, 3] = np.cos(th)
        cand[:n, 4] = 1.0
        cand[:n, 5] = np.clip(z, -5, 0) / 5.0
        cand[:n, 6] = np.arange(n) / K
        cand[:n, 7] = np.clip(cs.d_wl[:n] * Nn, 0, 10) / 2.0
        cand[:n, 8] = np.clip(cs.d_loop[:n] * Nn, -10, 10) / 2.0
        cand[:n, 9] = np.clip(cs.d_therm[:n] * Nn, 0, 10) / 2.0
        cand[:n, 10] = np.clip(cs.d_io[:n], 0, 1)
        cand[:n, 11] = np.minimum.reduce([cs.rects[:n, 0], W - cs.rects[:n, 2],
                                          cs.rects[:n, 1], H - cs.rects[:n, 3]]) / inst.L_ref
        cand[:n, 12] = rw / (rw + rh + 1e-6)
        if __import__("os").environ.get("PCB_NO_HINTS", "") == "1":   # read at run time
            cand[:, HINT_COLS] = 0.0
        mask[:n] = 1.0
        return cand, mask

    # convenience for baselines / evaluation
    def action_masks(self) -> np.ndarray:
        return self._cand_obs()[1].astype(bool)
