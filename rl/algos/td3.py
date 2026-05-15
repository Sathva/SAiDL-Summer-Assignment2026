"""TD3 algorithm. Standard implementation; works with any actor that exposes:

    actor.select_action(obs_or_history) -> action     (numpy or tensor)
    actor(obs_or_history) -> action                   (forward, tensor)

Critic is always MLP twin Q. Per the assignment, Transformer critic is optional.

TODO Day 3: validate against Spinning Up baseline returns on Hopper-v5.
"""
import copy
import torch
import torch.nn as nn


def soft_update(target, source, tau):
    for tp, sp in zip(target.parameters(), source.parameters()):
        tp.data.mul_(1 - tau).add_(sp.data, alpha=tau)


class TD3:
    def __init__(self, actor, critic, cfg, device, action_low, action_high):
        self.actor = actor.to(device)
        self.actor_target = copy.deepcopy(actor).to(device)
        for p in self.actor_target.parameters():
            p.requires_grad = False

        self.critic = critic.to(device)
        self.critic_target = copy.deepcopy(critic).to(device)
        for p in self.critic_target.parameters():
            p.requires_grad = False

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg["actor_lr"])
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg["critic_lr"])

        self.cfg = cfg
        self.device = device
        self.action_low = torch.tensor(action_low, device=device, dtype=torch.float32)
        self.action_high = torch.tensor(action_high, device=device, dtype=torch.float32)
        self.update_step = 0

    def update(self, batch):
        """Single TD3 update from a flat (s,a,r,s',d) batch (MLP actor) OR
        from a sequence batch (Transformer actor). Distinguished by presence
        of 'obs_seq' in batch.
        """
        is_seq = "obs_seq" in batch

        with torch.no_grad():
            if is_seq:
                # For next-action: shift the sequence by one step.
                # Construct next-obs sequence by appending next_obs and dropping first.
                next_seq = torch.cat([batch["obs_seq"][:, 1:], batch["next_obs"].unsqueeze(1)], dim=1)
                next_act = self.actor_target(next_seq)
            else:
                next_act = self.actor_target(batch["next_obs"])

            noise = (torch.randn_like(next_act) * self.cfg["target_noise"]).clamp(
                -self.cfg["target_noise_clip"], self.cfg["target_noise_clip"]
            )
            next_act = (next_act + noise).clamp(self.action_low, self.action_high)

            q1_t, q2_t = self.critic_target(batch["next_obs"], next_act)
            q_target = torch.min(q1_t, q2_t)
            y = batch["rew"] + (1 - batch["done"]) * self.cfg["gamma"] * q_target

        q1, q2 = self.critic(batch["obs"], batch["act"])
        critic_loss = ((q1 - y) ** 2).mean() + ((q2 - y) ** 2).mean()

        self.critic_opt.zero_grad()
        critic_loss.backward()
        self.critic_opt.step()

        actor_loss = None
        if self.update_step % self.cfg["policy_delay"] == 0:
            if is_seq:
                act_pred = self.actor(batch["obs_seq"])
            else:
                act_pred = self.actor(batch["obs"])
            q1_pred, _ = self.critic(batch["obs"], act_pred)
            actor_loss = -q1_pred.mean()
            self.actor_opt.zero_grad()
            actor_loss.backward()
            self.actor_opt.step()

            soft_update(self.actor_target, self.actor, self.cfg["tau"])
            soft_update(self.critic_target, self.critic, self.cfg["tau"])

        self.update_step += 1
        return {
            "critic_loss": critic_loss.item(),
            "actor_loss": actor_loss.item() if actor_loss is not None else None,
        }
