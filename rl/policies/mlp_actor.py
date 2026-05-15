"""MLP actor for TD3 baseline."""
import torch
import torch.nn as nn


class MLPActor(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=256, n_layers=2, action_scale=1.0):
        super().__init__()
        layers = []
        in_dim = obs_dim
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.ReLU()]
            in_dim = hidden
        layers += [nn.Linear(in_dim, act_dim), nn.Tanh()]
        self.net = nn.Sequential(*layers)
        self.action_scale = action_scale

    def forward(self, obs):
        return self.net(obs) * self.action_scale

    @torch.no_grad()
    def select_action(self, obs):
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        a = self.forward(obs)
        return a.squeeze(0)
