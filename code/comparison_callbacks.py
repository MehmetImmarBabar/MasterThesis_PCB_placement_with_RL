"""
comparison_callbacks.py
=======================
Small Stable-Baselines3 callback used by the comparison runner.
"""

from __future__ import annotations

import time

from stable_baselines3.common.callbacks import BaseCallback


class TrainingProgressCallback(BaseCallback):
    """Print simple progress updates during otherwise-silent SB3 training."""

    def __init__(self, label: str, total_timesteps: int, updates: int = 10):
        super().__init__(verbose=0)
        self.label = label
        self.total_timesteps = max(int(total_timesteps), 1)
        self.print_every = max(self.total_timesteps // max(int(updates), 1), 1)
        self.next_print = self.print_every
        self.start_time = 0.0

    def _on_training_start(self) -> None:
        self.start_time = time.time()
        print(f"[{self.label}] training started: {self.total_timesteps:,} steps")

    def _on_step(self) -> bool:
        if self.num_timesteps >= self.next_print or self.num_timesteps >= self.total_timesteps:
            elapsed = time.time() - self.start_time
            pct = 100.0 * min(self.num_timesteps, self.total_timesteps) / self.total_timesteps
            fps = self.num_timesteps / max(elapsed, 1e-6)
            print(
                f"[{self.label}] step {self.num_timesteps:>7,}/{self.total_timesteps:,} "
                f"({pct:5.1f}%)  elapsed={elapsed:.1f}s  fps={fps:.1f}"
            )
            while self.next_print <= self.num_timesteps:
                self.next_print += self.print_every
        return True
