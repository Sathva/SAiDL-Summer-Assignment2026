"""Gymnasium wrappers for POMDP modifications.

Hopper-v5 observation dims (gymnasium docs):
    0: z (height)
    1-4: torso/thigh/leg/foot angles  (positions)
    5-10: velocities of z, x and 4 angles  (velocities)
Total: 11 dims. We treat dims 5-10 as "velocity components" for the
hidden-velocity ablation.

TODO Day 9-11: verify exact velocity indices against gymnasium 0.29 docs;
the assignment doesn't require exact indices, but the principle of removing
ALL velocity components matters.
"""
import numpy as np
import gymnasium as gym


HOPPER_VELOCITY_INDICES = list(range(5, 11))    # dims 5-10


class HideVelocityWrapper(gym.ObservationWrapper):
    """Remove velocity dims so the agent must integrate position history."""
    def __init__(self, env, vel_idx=None):
        super().__init__(env)
        self.vel_idx = vel_idx or HOPPER_VELOCITY_INDICES
        orig_dim = env.observation_space.shape[0]
        self.keep_idx = [i for i in range(orig_dim) if i not in self.vel_idx]
        low = env.observation_space.low[self.keep_idx]
        high = env.observation_space.high[self.keep_idx]
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        return obs[self.keep_idx].astype(np.float32)


class GaussianNoiseWrapper(gym.ObservationWrapper):
    """Add ~N(0, sigma^2 * I) to observations."""
    def __init__(self, env, sigma=0.1):
        super().__init__(env)
        self.sigma = sigma

    def observation(self, obs):
        return obs + np.random.normal(0, self.sigma, size=obs.shape).astype(obs.dtype)


class DelayedRewardWrapper(gym.Wrapper):
    """Accumulate rewards and release every K steps (or at terminal)."""
    def __init__(self, env, K=10):
        super().__init__(env)
        self.K = K
        self.acc = 0.0
        self.t = 0

    def reset(self, **kwargs):
        self.acc = 0.0
        self.t = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, r, term, trunc, info = self.env.step(action)
        self.acc += r
        self.t += 1
        done = term or trunc
        if (self.t % self.K == 0) or done:
            r_out = self.acc
            self.acc = 0.0
        else:
            r_out = 0.0
        return obs, r_out, term, trunc, info


WRAPPER_REGISTRY = {
    "hide_velocity": HideVelocityWrapper,
    "add_gaussian_noise": GaussianNoiseWrapper,
    "delayed_reward": DelayedRewardWrapper,
}


def apply_wrappers(env, wrapper_specs):
    """wrapper_specs: list of either strings (names) or dicts {name: kwargs}."""
    for spec in wrapper_specs:
        if isinstance(spec, str):
            env = WRAPPER_REGISTRY[spec](env)
        elif isinstance(spec, dict):
            ((name, kwargs),) = spec.items()
            kwargs = kwargs or {}
            env = WRAPPER_REGISTRY[name](env, **kwargs)
        else:
            raise ValueError(f"Bad wrapper spec: {spec}")
    return env
