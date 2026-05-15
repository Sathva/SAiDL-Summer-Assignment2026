"""RL Hydra training entry point.

Usage:
    python rl/train.py +experiment=baseline_mlp
    python rl/train.py -m +experiment=transformer_td3 policy.context_length=4,8,16,32 seed=0,1
"""
import sys
from pathlib import Path

import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import torch
import gymnasium as gym
import wandb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from rl.algos import TD3, ReplayBuffer
from rl.policies import MLPActor, TransformerActor, TwinQCritic
from rl.envs import apply_wrappers, RunningMeanStd


def build_env(env_cfg):
    env = gym.make(env_cfg["env_id"])
    env = apply_wrappers(env, env_cfg.get("wrappers", []))
    return env


def build_actor(policy_cfg, obs_dim, act_dim, action_high):
    name = policy_cfg["name"]
    if name == "mlp":
        return MLPActor(obs_dim, act_dim, hidden=policy_cfg.get("hidden", 256),
                        action_scale=float(action_high.max()))
    if name == "transformer":
        return TransformerActor(
            obs_dim=obs_dim,
            act_dim=act_dim,
            context_length=policy_cfg["context_length"],
            n_layers=policy_cfg.get("n_layers", 2),
            n_heads=policy_cfg.get("n_heads", 4),
            d_model=policy_cfg.get("d_model", 128),
            action_scale=float(action_high.max()),
        )
    raise KeyError(name)


@hydra.main(version_base=None, config_path="configs", config_name="config")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    resolved = OmegaConf.to_container(cfg, resolve=True)

    env = build_env(resolved["env"])
    eval_env = build_env(resolved["env"])

    obs_dim = env.observation_space.shape[0]
    act_dim = env.action_space.shape[0]
    action_low = env.action_space.low
    action_high = env.action_space.high

    actor = build_actor(resolved["policy"], obs_dim, act_dim, action_high)
    critic = TwinQCritic(obs_dim, act_dim)
    algo = TD3(actor, critic, resolved["algo"], device, action_low, action_high)
    buffer = ReplayBuffer(obs_dim, act_dim, size=resolved["algo"]["buffer_size"])
    rms = RunningMeanStd(shape=(obs_dim,)) if resolved["policy"].get("obs_norm", True) else None

    wandb.init(
        project=resolved["wandb"]["project"],
        name=f"{resolved['experiment_name']}_seed{resolved['seed']}",
        group=resolved["wandb"]["group"],
        tags=list(resolved["wandb"]["tags"]),
        config=resolved,
    )

    obs, _ = env.reset(seed=cfg.seed)
    if rms is not None:
        rms.update(obs[None])
        obs_norm = rms.normalize(obs)
    else:
        obs_norm = obs

    if hasattr(actor, "reset_history"):
        actor.reset_history()

    ep_return, ep_len, ep_idx = 0.0, 0, 0

    for step in range(resolved["total_steps"]):
        # Action selection
        if step < resolved["algo"]["warmup_steps"]:
            action = env.action_space.sample()
        else:
            obs_t = torch.as_tensor(obs_norm, dtype=torch.float32, device=device)
            a = actor.select_action(obs_t).cpu().numpy()
            noise = np.random.normal(0, resolved["algo"]["action_noise"], size=act_dim)
            action = np.clip(a + noise, action_low, action_high)

        next_obs, r, term, trunc, _ = env.step(action)
        done = term or trunc
        if rms is not None:
            rms.update(next_obs[None])
            next_obs_norm = rms.normalize(next_obs)
        else:
            next_obs_norm = next_obs

        buffer.add(obs_norm, action, r, next_obs_norm, float(term))
        obs_norm = next_obs_norm
        ep_return += r
        ep_len += 1

        if done:
            wandb.log({"train/episode_return": ep_return, "train/episode_len": ep_len,
                       "train/episode": ep_idx}, step=step)
            ep_return, ep_len = 0.0, 0
            ep_idx += 1
            obs, _ = env.reset()
            if rms is not None:
                obs_norm = rms.normalize(obs)
            else:
                obs_norm = obs
            if hasattr(actor, "reset_history"):
                actor.reset_history()

        # Updates
        if step >= resolved["algo"]["warmup_steps"] and len(buffer) > resolved["algo"]["batch_size"]:
            if resolved["policy"]["name"] == "transformer":
                batch = buffer.sample_sequences(resolved["algo"]["batch_size"],
                                                resolved["policy"]["context_length"], device)
            else:
                batch = buffer.sample(resolved["algo"]["batch_size"], device)
            info = algo.update(batch)
            if step % 1000 == 0:
                log = {f"train/{k}": v for k, v in info.items() if v is not None}
                wandb.log(log, step=step)

        # Eval
        if step > 0 and step % resolved["eval_every"] == 0:
            returns = []
            for _ in range(resolved["eval_episodes"]):
                eo, _ = eval_env.reset()
                if hasattr(actor, "reset_history"):
                    actor.reset_history()
                eo_norm = rms.normalize(eo) if rms is not None else eo
                done_e, ret = False, 0.0
                while not done_e:
                    with torch.no_grad():
                        eo_t = torch.as_tensor(eo_norm, dtype=torch.float32, device=device)
                        a_e = actor.select_action(eo_t).cpu().numpy()
                    eo, r_e, term_e, trunc_e, _ = eval_env.step(np.clip(a_e, action_low, action_high))
                    eo_norm = rms.normalize(eo) if rms is not None else eo
                    ret += r_e
                    done_e = term_e or trunc_e
                returns.append(ret)
            wandb.log({"eval/mean_return": float(np.mean(returns)),
                       "eval/std_return": float(np.std(returns))}, step=step)

    wandb.finish()


if __name__ == "__main__":
    main()
