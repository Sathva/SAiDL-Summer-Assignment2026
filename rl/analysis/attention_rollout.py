"""Extract and plot attention weights from trained Transformer agents.

Per assignment Part 3: roll out 5 episodes, plot mean attention vs. past
timestep, separately for fully-observable and hidden-velocity settings.

TODO Day 12: implement.
"""
import numpy as np
import torch


@torch.no_grad()
def rollout_with_attention(env, actor, n_episodes=5, device="cuda"):
    """Returns list of (attention_per_step, returns) per episode.

    attention_per_step: list over T of (n_layers, n_heads, L) arrays where L
    is the context length and entries are the attention weight on past position j
    from the *last* query position (the decision).
    """
    actor.eval()
    all_attns = []
    all_returns = []
    for _ in range(n_episodes):
        obs, _ = env.reset()
        actor.reset_history()
        ep_return = 0.0
        ep_attns = []
        done = False
        while not done:
            # We need to invoke forward with store_attn=True. Hack: just call
            # forward directly on the rolled history.
            obs_t = torch.as_tensor(obs, dtype=torch.float32, device=device).unsqueeze(0)
            # Mimic select_action but enable attn storage.
            actor.obs_history = torch.roll(actor.obs_history, -1, dims=1)
            actor.obs_history[:, -1] = obs_t
            x = torch.cat([actor.obs_history, actor.act_history], dim=-1)
            for layer in actor.layers:
                layer.attn.last_attn = None
            a = actor.forward(x.to(device))
            for layer in actor.layers:
                _ = layer.attn(layer.ln1(x.to(device)) if False else None, store_attn=True)
            # Cheap: re-extract by running with store_attn manually
            # Better: instrument forward() with a flag. (Improve on Day 12.)
            attn_this_step = []
            for layer in actor.layers:
                if layer.attn.last_attn is not None:
                    # Take attention from the LAST query position (the action timestep).
                    a_layer = layer.attn.last_attn[0, :, -1, :].cpu().numpy()  # (H, L)
                    attn_this_step.append(a_layer)
            if attn_this_step:
                ep_attns.append(np.stack(attn_this_step))  # (n_layers, H, L)
            action = a.cpu().numpy().squeeze(0)
            actor.act_history = torch.roll(actor.act_history, -1, dims=1)
            actor.act_history[:, -1] = torch.as_tensor(action, device=device).unsqueeze(0)
            obs, r, term, trunc, _ = env.step(action)
            ep_return += r
            done = term or trunc
        all_attns.append(ep_attns)
        all_returns.append(ep_return)
    return all_attns, all_returns


def mean_attention_over_episodes(all_attns):
    """all_attns: list of episodes, each a list of (n_layers, H, L) arrays.
    Returns (n_layers, H, L) mean over all decisions across episodes."""
    flat = [a for ep in all_attns for a in ep]
    return np.mean(np.stack(flat), axis=0)
