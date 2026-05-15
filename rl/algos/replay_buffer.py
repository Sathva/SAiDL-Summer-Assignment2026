"""Simple numpy-backed replay buffer for TD3."""
import numpy as np
import torch


class ReplayBuffer:
    def __init__(self, obs_dim: int, act_dim: int, size: int = 1_000_000):
        self.size = size
        self.ptr = 0
        self.full = False
        self.obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.act = np.zeros((size, act_dim), dtype=np.float32)
        self.rew = np.zeros((size, 1), dtype=np.float32)
        self.next_obs = np.zeros((size, obs_dim), dtype=np.float32)
        self.done = np.zeros((size, 1), dtype=np.float32)

    def __len__(self):
        return self.size if self.full else self.ptr

    def add(self, o, a, r, no, d):
        self.obs[self.ptr] = o
        self.act[self.ptr] = a
        self.rew[self.ptr] = r
        self.next_obs[self.ptr] = no
        self.done[self.ptr] = d
        self.ptr = (self.ptr + 1) % self.size
        if self.ptr == 0:
            self.full = True

    def sample(self, batch_size: int, device):
        idx = np.random.randint(0, len(self), size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[idx], device=device),
            "act": torch.as_tensor(self.act[idx], device=device),
            "rew": torch.as_tensor(self.rew[idx], device=device),
            "next_obs": torch.as_tensor(self.next_obs[idx], device=device),
            "done": torch.as_tensor(self.done[idx], device=device),
        }

    def sample_sequences(self, batch_size: int, seq_len: int, device):
        """Sample sequences of length `seq_len` ending at random indices.

        For Transformer policies that need the last L (obs, action) pairs as input.
        Returns dict with shape (B, L, *) for obs/act, (B, 1) for the rest at the
        last step.
        """
        max_idx = len(self) - 1
        # Sample end indices, ensuring we don't underflow.
        end = np.random.randint(seq_len, max_idx, size=batch_size)
        starts = end - seq_len + 1
        obs_seq = np.stack([self.obs[s:s + seq_len] for s in starts])         # (B, L, obs_dim)
        act_seq = np.stack([self.act[s:s + seq_len] for s in starts])         # (B, L, act_dim)
        # Reward, next_obs, done at the last step of each window.
        last = end
        return {
            "obs_seq": torch.as_tensor(obs_seq, device=device),
            "act_seq": torch.as_tensor(act_seq, device=device),
            "rew": torch.as_tensor(self.rew[last], device=device),
            "next_obs": torch.as_tensor(self.next_obs[last], device=device),
            "done": torch.as_tensor(self.done[last], device=device),
            "obs": torch.as_tensor(self.obs[last], device=device),
            "act": torch.as_tensor(self.act[last], device=device),
        }
