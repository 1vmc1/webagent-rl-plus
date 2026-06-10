"""webagent_rl_plus/executor/popart.py
Per-task PopArt normalization for the value head.

PopArt (Hessel et al., 2018) maintains running mean/std per task
and rescales the value head's last linear layer to keep predictions
invariant under changing normalization statistics.

Usage in train_miniwob.py:
    popart = PopArt(n_tasks=28, value_head=policy.value_net[-1])
    
    # Before PPO update:
    normalized_return = popart.normalize(raw_return, task_id)
    
    # After PPO update (every iteration):
    popart.update_stats(task_id, raw_returns_batch)
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class PopArt:
    """
    Adaptive normalization for multi-task value estimation.
    
    Maintains per-task running mean and std, and adjusts the final
    linear layer of the value network to preserve output invariance
    when statistics are updated.
    """

    def __init__(
        self,
        n_tasks: int = 28,
        value_linear: Optional[nn.Linear] = None,
        beta: float = 3e-4,  # EMA decay rate for running stats
    ):
        self.n_tasks = n_tasks
        self.beta = beta
        self.value_linear = value_linear  # last linear layer of value_net

        # Running statistics per task
        self.mu = np.zeros(n_tasks, dtype=np.float64)      # running mean
        self.sigma = np.ones(n_tasks, dtype=np.float64)     # running std
        self.count = np.zeros(n_tasks, dtype=np.int64)      # update count

        # Task name → index mapping (built dynamically)
        self._task_to_idx = {}
        self._next_idx = 0

    def get_task_idx(self, task_id: str) -> int:
        """Get or create numeric index for task.

        v23: deterministic & collision-aware. When more distinct tasks appear
        than `n_tasks`, we reuse a slot via a *stable* hash (hashlib, not the
        process-salted builtin hash()) and warn once, instead of silently
        colliding statistics in a non-reproducible way.
        """
        if task_id not in self._task_to_idx:
            if self._next_idx >= self.n_tasks:
                import hashlib
                stable = int(hashlib.md5(task_id.encode("utf-8")).hexdigest(), 16)
                self._task_to_idx[task_id] = stable % self.n_tasks
                if not getattr(self, "_overflow_warned", False):
                    import warnings
                    warnings.warn(
                        f"PopArt: more than n_tasks={self.n_tasks} distinct tasks seen; "
                        f"statistics will be shared via stable hashing. "
                        f"Increase n_tasks to avoid cross-task interference.",
                        RuntimeWarning,
                    )
                    self._overflow_warned = True
            else:
                self._task_to_idx[task_id] = self._next_idx
                self._next_idx += 1
        return self._task_to_idx[task_id]

    def normalize(self, returns: torch.Tensor, task_id: str) -> torch.Tensor:
        """Normalize returns using per-task statistics."""
        idx = self.get_task_idx(task_id)
        mu = self.mu[idx]
        sigma = max(self.sigma[idx], 1e-6)
        return (returns - mu) / sigma

    def denormalize(self, normalized: torch.Tensor, task_id: str) -> torch.Tensor:
        """Convert normalized value back to raw scale."""
        idx = self.get_task_idx(task_id)
        return normalized * max(self.sigma[idx], 1e-6) + self.mu[idx]

    def update_stats(self, task_id: str, raw_returns: np.ndarray):
        """
        Update running mean/std for a task and adjust value head weights.
        
        Args:
            task_id: Task identifier string.
            raw_returns: Array of raw (unnormalized) returns from this task.
        """
        if len(raw_returns) == 0:
            return

        idx = self.get_task_idx(task_id)
        self.count[idx] += len(raw_returns)

        old_mu = self.mu[idx]
        old_sigma = self.sigma[idx]

        # EMA update
        batch_mean = np.mean(raw_returns)
        batch_var = np.var(raw_returns) + 1e-8

        new_mu = (1 - self.beta) * old_mu + self.beta * batch_mean
        new_sigma = np.sqrt(
            (1 - self.beta) * (old_sigma ** 2) + self.beta * batch_var
        )
        new_sigma = max(new_sigma, 1e-6)

        # Adjust value head weights to preserve output invariance
        # V_new(s) = sigma_new * V_normalized(s) + mu_new
        # V_old(s) = sigma_old * V_normalized(s) + mu_old
        # We want V_new to produce the same output, so:
        # w_new = w_old * sigma_old / sigma_new
        # b_new = (b_old * sigma_old + mu_old - mu_new) / sigma_new
        if self.value_linear is not None and old_sigma > 1e-8:
            with torch.no_grad():
                scale = old_sigma / new_sigma
                self.value_linear.weight.mul_(scale)
                self.value_linear.bias.mul_(scale)
                self.value_linear.bias.add_(
                    (old_mu - new_mu) / new_sigma
                )

        self.mu[idx] = new_mu
        self.sigma[idx] = new_sigma
