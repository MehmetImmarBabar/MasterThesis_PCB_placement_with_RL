"""Local PPO refinement of a complete valid placement, with fixed connectors."""
from __future__ import annotations
import time
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from rl_env_additions import FullPCBPlacementEnv
from placement_objectives import electrical_quality, QUALITY_REWARD_SCALE


class GreedyRefinementEnv(FullPCBPlacementEnv):
    def __init__(self, graph, data, baseline, sweeps=2, move_radii=(1.0, 2.0, 4.0),dynamic_nodes=False):
        self._refine_ready = False
        self.baseline = baseline
        self.sweeps = max(1, int(sweeps))
        self.move_radii = tuple(float(radius) for radius in move_radii)
        if len(self.move_radii) != 3 or not all(np.isfinite(r) and r > 0 for r in self.move_radii):
            raise ValueError('Exactly three finite positive move radii are required')
        super().__init__(graph, data,dynamic_nodes=dynamic_nodes)
        self.refine_refs = [r for r in self.components if r not in self.connector_refs]
        if not self.refine_refs:
            raise ValueError("Refinement requires at least one movable component")
        self.horizon = len(self.refine_refs) * self.sweeps
        directions = [(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1) if x or y]
        self.operations = [(0, 0, 0)] + [(x * radius, y * radius, 0)
                          for radius in self.move_radii for x, y in directions]
        self.operations += [(0, 0, rotation) for rotation in (90, 180, 270)]
        self.action_space = spaces.Discrete(len(self.operations))
        self._refine_ready = True
        self.reset()

    def snapshot(self):
        return dict(positions=dict(self.positions), rotations=dict(self.rotations),
                    connector_edges=dict(self._connector_edge))

    def restore(self, state):
        self.positions = dict(state["positions"])
        self.rotations = dict(state["rotations"])
        self._connector_edge = dict(state["connector_edges"])
        self.placement_log = [(r, *self.positions[r], self.rotations.get(r, 0), 0.0) for r in self.components]

    def reset(self, seed=None, options=None):
        if not self._refine_ready:
            return super().reset(seed=seed, options=options)
        # Seed Gym's RNG without invoking the sequential-placement reset.
        gym.Env.reset(self, seed=seed)
        self.last_positions = dict(getattr(self, "positions", {}))
        self.last_rotations = dict(getattr(self, "rotations", {}))
        self.last_episode_quality = getattr(self, "last_quality", None)
        self.restore(self.baseline)
        if not all(self._valid_resolved_position(r, *self.positions[r], *self.sizes[r], self.rotations.get(r, 0)) for r in self.components):
            raise ValueError("Refinement baseline must be complete and valid")
        self.refine_step = 0
        self.episode_reward = 0.0
        self.last_quality = electrical_quality(self)
        self.baseline_cost = self.last_quality["cost"]
        self.best_cost, self.best_state = self.baseline_cost, self.snapshot()
        self._update_candidates()
        return self._get_obs(), {}

    def _get_obs(self):
        obs = super()._get_obs()
        if self._refine_ready:
            obs["progress"] = np.asarray([self.refine_step / self.horizon], dtype=np.float32)
            for i, rejected in enumerate(self.rejected):
                obs["candidates"][i, 5] = float(not rejected)
        return obs

    def _update_candidates(self):
        if not self._refine_ready:
            return super()._update_candidates()
        started = time.perf_counter()
        ref = self.refine_refs[self.refine_step % len(self.refine_refs)]
        self.current_step = self.components.index(ref)
        x, y = self.positions[ref]
        rotation = self.rotations.get(ref, 0)
        poses, self.rejected = [], []
        for dx, dy, dr in self.operations:
            pose = (x + dx, y + dy, (rotation + dr) % 360)
            valid = self._valid_resolved_position(ref, pose[0], pose[1], *self.sizes[ref], pose[2])
            self.rejected.append(not valid)
            poses.append(pose if valid else (x, y, rotation))
        # Exclude the old copy when scoring a move of an already placed part.
        old_position, old_rotation = self.positions.pop(ref), self.rotations.pop(ref)
        try:
            scores = self._candidate_scores_batch(ref, np.asarray(poses, dtype=float))
        finally:
            self.positions[ref], self.rotations[ref] = old_position, old_rotation
        scores -= scores[0]
        self.candidates = [(px, py, int(r), float(score) if not rejected else -0.01)
                           for (px, py, r), score, rejected in zip(poses, scores, self.rejected)]
        stats = self.candidate_profile.setdefault(ref, dict(calls=0, seconds=0.0, max_seconds=0.0))
        elapsed = time.perf_counter() - started
        stats["calls"] += 1
        stats["seconds"] += elapsed
        stats["max_seconds"] = max(stats["max_seconds"], elapsed)

    def step(self, action):
        action = int(action)
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid refinement action {action}")
        ref = self.refine_refs[self.refine_step % len(self.refine_refs)]
        x, y, rotation, _ = self.candidates[action]
        rejected = self.rejected[action]
        before = self.last_quality["cost"]
        self.positions[ref], self.rotations[ref] = (x, y), rotation
        self.last_quality = electrical_quality(self)
        after = self.last_quality["cost"]
        reward = QUALITY_REWARD_SCALE * (before - after) - (0.01 if rejected else 0.0)
        self.episode_reward += reward
        if after < self.best_cost - 1e-12:
            self.best_cost, self.best_state = after, self.snapshot()
        self.refine_step += 1
        done = self.refine_step >= self.horizon
        if not done:
            self._update_candidates()
        self.placement_log = [(r, *self.positions[r], self.rotations.get(r, 0), 0.0) for r in self.components]
        return self._get_obs(), float(reward), done, False, dict(ref=ref, rejected=rejected,
                    electrical_cost=after, improvement_from_baseline=self.baseline_cost - after,
                    best_cost=self.best_cost, episode_reward=self.episode_reward)

    def greedy_action(self):
        """Exact coordinate-descent comparator; only used for evaluation."""
        ref = self.refine_refs[self.refine_step % len(self.refine_refs)]
        old = self.positions[ref], self.rotations[ref]
        best = self.last_quality["cost"], 0
        try:
            for action, (x, y, rotation, _) in enumerate(self.candidates):
                if self.rejected[action]:
                    continue
                self.positions[ref], self.rotations[ref] = (x, y), rotation
                cost = electrical_quality(self)["cost"]
                if cost < best[0] - 1e-12:
                    best = cost, action
        finally:
            self.positions[ref], self.rotations[ref] = old
        return best[1]
