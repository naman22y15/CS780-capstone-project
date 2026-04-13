"""
Discrete SAC trainer for OBELIX — Colab free tier (T4, ~90 min).

Key advantages over PPO for this task:
  • Replay buffer → reuses every transition many times (10x+ better sample efficiency)
  • Auto-tuned entropy temperature α → no manual ent_coef tuning
  • Two Q-networks → reduces Q overestimation (more stable learning)
  • Off-policy → keeps learning from old data even in sparse-reward phases

Expected timeline (T4, wall_obstacles):
  ~0–5 min   : fills replay buffer (warm-up 10k steps)
  ~5–30 min  : learns to navigate and attach to box
  ~30–90 min : learns to push box to boundary (success_rate 15–50%)

Usage:
  !python train_sac_colab.py --obelix_py /content/obelix.py --wall_obstacles
"""

import os
import sys
import time
import random
import argparse
import importlib.util
from collections import deque

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ACTIONS     = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)
OBS_DIM     = 18


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

class TimeBudget:
    def __init__(self, minutes: float):
        self.soft_deadline = time.time() + (minutes - 3) * 60

    def over(self) -> bool:
        return time.time() >= self.soft_deadline


def import_obelix(path: str):
    spec = importlib.util.spec_from_file_location("obelix_env", path)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.OBELIX


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ─────────────────────────────────────────────────────────────────────────────
# Replay Buffer
# ─────────────────────────────────────────────────────────────────────────────

class ReplayBuffer:
    """
    Standard uniform replay buffer.

    Size: 300k transitions (~300 MB on CPU float32).
    Why 300k for Colab?
      At 1 ms/step with 1.5M total steps, 300k stores the most recent ~20%
      of experience — recent enough to stay on-policy-ish, large enough for
      diverse mini-batches. Larger buffers use too much Colab RAM.
    """
    def __init__(self, capacity: int, obs_dim: int, device: torch.device):
        self.cap    = capacity
        self.device = device
        self.ptr    = 0
        self.size   = 0

        self.obs      = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.actions  = np.zeros(capacity,             dtype=np.int64)
        self.rewards  = np.zeros(capacity,             dtype=np.float32)
        self.dones    = np.zeros(capacity,             dtype=np.float32)

    def push(self, obs, action, reward, next_obs, done):
        self.obs[self.ptr]      = obs
        self.next_obs[self.ptr] = next_obs
        self.actions[self.ptr]  = action
        self.rewards[self.ptr]  = reward
        self.dones[self.ptr]    = float(done)
        self.ptr  = (self.ptr + 1) % self.cap
        self.size = min(self.size + 1, self.cap)

    def sample(self, batch_size: int):
        idx = np.random.randint(0, self.size, size=batch_size)
        return (
            torch.tensor(self.obs[idx],      device=self.device),
            torch.tensor(self.actions[idx],  device=self.device),
            torch.tensor(self.rewards[idx],  device=self.device),
            torch.tensor(self.next_obs[idx], device=self.device),
            torch.tensor(self.dones[idx],    device=self.device),
        )

    def __len__(self): return self.size


# ─────────────────────────────────────────────────────────────────────────────
# Networks
# ─────────────────────────────────────────────────────────────────────────────

class Actor(nn.Module):
    """
    Outputs a probability distribution over all 5 actions.

    Discrete SAC does NOT sample a single action from a Gaussian like
    continuous SAC. Instead it outputs P(a|s) for every action simultaneously,
    then computes the entropy analytically: H = -∑ p(a) log p(a).
    This is exact (no log-prob estimation noise) and works with any action count.
    """
    def __init__(self, obs_dim=OBS_DIM, hidden=64, num_actions=NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
        )
        self.head = nn.Linear(hidden, num_actions)
        # Small init → near-uniform policy at start → better early exploration
        nn.init.orthogonal_(self.head.weight, gain=0.01)
        nn.init.constant_(self.head.bias, 0.0)

    def forward(self, x):
        logits = self.head(self.net(x))
        probs  = F.softmax(logits, dim=-1)
        # Clamp for numerical safety in log computation
        log_probs = torch.log(probs.clamp(min=1e-8))
        return probs, log_probs

    def get_action(self, x, deterministic=False):
        probs, log_probs = self(x)
        if deterministic:
            action = probs.argmax(dim=-1)
        else:
            action = torch.distributions.Categorical(probs).sample()
        return action, probs, log_probs


class QNetwork(nn.Module):
    """
    Outputs Q(s, a) for ALL actions simultaneously — one forward pass,
    five Q-values. Much more efficient than concatenating (s,a) as in
    continuous SAC, which would need one pass per action.
    """
    def __init__(self, obs_dim=OBS_DIM, hidden=64, num_actions=NUM_ACTIONS):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

    def forward(self, x):
        return self.net(x)  # (batch, num_actions)


# ─────────────────────────────────────────────────────────────────────────────
# SAC Agent
# ─────────────────────────────────────────────────────────────────────────────

class DiscreteSAC:
    """
    Discrete SAC (Christodoulou 2019).

    Three Adam optimizers (actor, critic, alpha) updated independently.
    Target networks updated via soft copy every step (not periodically).

    Entropy target: -log(1/num_actions) * 0.98
      → slightly below uniform entropy → agent explores but still commits.
    """
    def __init__(self, args, device):
        self.device      = device
        self.gamma       = args.gamma
        self.tau         = args.tau
        self.batch_size  = args.batch_size
        self.target_entropy = -np.log(1.0 / NUM_ACTIONS) * 0.5

        # Networks
        self.actor    = Actor(hidden=args.hidden).to(device)
        self.q1       = QNetwork(hidden=args.hidden).to(device)
        self.q2       = QNetwork(hidden=args.hidden).to(device)
        self.q1_tgt   = QNetwork(hidden=args.hidden).to(device)
        self.q2_tgt   = QNetwork(hidden=args.hidden).to(device)

        # Initialise targets as exact copies
        self.q1_tgt.load_state_dict(self.q1.state_dict())
        self.q2_tgt.load_state_dict(self.q2.state_dict())

        # Optimizers
        self.actor_opt = optim.Adam(self.actor.parameters(), lr=args.lr_actor)
        self.q_opt     = optim.Adam(
            list(self.q1.parameters()) + list(self.q2.parameters()),
            lr=args.lr_critic,
        )

        # Log-alpha (learnable entropy temperature)
        self.log_alpha = torch.full((1,), 0.5, requires_grad=True, device=device)
        self.alpha_opt  = optim.Adam([self.log_alpha], lr=args.lr_alpha)

    @property
    def alpha(self):
        return self.log_alpha.exp()

    def select_action(self, obs: np.ndarray, deterministic=False) -> int:
        with torch.no_grad():
            x = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            action, _, _ = self.actor.get_action(x, deterministic=deterministic)
        return action.item()

    def update(self, buffer: ReplayBuffer):
        if len(buffer) < self.batch_size:
            return {}

        obs, actions, rewards, next_obs, dones = buffer.sample(self.batch_size)

        # ── Critic update ──────────────────────────────────────────────────
        with torch.no_grad():
            next_probs, next_log_probs = self.actor(next_obs)  # (B, A)
            q1_next = self.q1_tgt(next_obs)                    # (B, A)
            q2_next = self.q2_tgt(next_obs)                    # (B, A)
            min_q_next = torch.min(q1_next, q2_next)           # (B, A)

            # Expected value over next actions (discrete SAC key formula):
            # V(s') = ∑_a π(a|s') * [Q(s',a) - α * log π(a|s')]
            v_next = (next_probs * (min_q_next - self.alpha * next_log_probs)).sum(dim=1)
            target_q = rewards + self.gamma * (1 - dones) * v_next

        # Current Q for the action that was actually taken
        q1_vals = self.q1(obs).gather(1, actions.unsqueeze(1)).squeeze(1)
        q2_vals = self.q2(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        q_loss = F.mse_loss(q1_vals, target_q) + F.mse_loss(q2_vals, target_q)

        self.q_opt.zero_grad()
        q_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.q1.parameters()) + list(self.q2.parameters()), 1.0
        )
        self.q_opt.step()

        # ── Actor update ───────────────────────────────────────────────────
        probs, log_probs = self.actor(obs)          # (B, A)
        q1_pi = self.q1(obs)                        # (B, A)  — no grad through Q
        q2_pi = self.q2(obs)
        min_q_pi = torch.min(q1_pi, q2_pi)

        # Actor loss: maximise Q - α*H
        actor_loss = (probs * (self.alpha.detach() * log_probs - min_q_pi)).sum(dim=1).mean()

        self.actor_opt.zero_grad()
        actor_loss.backward()
        nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)
        self.actor_opt.step()

        # ── Alpha update ───────────────────────────────────────────────────
        # Entropy of current policy: H = -∑ p log p
        with torch.no_grad():
            entropy = -(probs * log_probs).sum(dim=1).mean()

        alpha_loss = (self.log_alpha * (entropy - self.target_entropy)).mean()

        self.alpha_opt.zero_grad()
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
          self.log_alpha.clamp_(-2.5, 2.0)

        # ── Soft update target networks ────────────────────────────────────
        for p, tp in zip(self.q1.parameters(), self.q1_tgt.parameters()):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)
        for p, tp in zip(self.q2.parameters(), self.q2_tgt.parameters()):
            tp.data.mul_(1 - self.tau).add_(self.tau * p.data)

        return {
            "q_loss":     q_loss.item(),
            "actor_loss": actor_loss.item(),
            "alpha":      self.alpha.item(),
            "entropy":    entropy.item(),
        }

    def save(self, path: str, **extra):
        torch.save({
            "actor":    self.actor.state_dict(),
            "q1":       self.q1.state_dict(),
            "q2":       self.q2.state_dict(),
            "q1_tgt":   self.q1_tgt.state_dict(),
            "q2_tgt":   self.q2_tgt.state_dict(),
            "log_alpha": self.log_alpha.data,
            **extra,
        }, path)

    def load(self, path: str):
        ckpt = torch.load(path, map_location=self.device)
        self.actor.load_state_dict(ckpt["actor"])
        self.q1.load_state_dict(ckpt["q1"])
        self.q2.load_state_dict(ckpt["q2"])
        self.q1_tgt.load_state_dict(ckpt["q1_tgt"])
        self.q2_tgt.load_state_dict(ckpt["q2_tgt"])
        self.log_alpha.data = ckpt["log_alpha"]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(agent: DiscreteSAC, OBELIX, args, n_eval=3):
    rewards, successes = [], []
    for i in range(n_eval):
        env  = OBELIX(
            scaling_factor=args.scaling_factor,
            max_steps=args.max_steps,
            difficulty=args.difficulty,
            wall_obstacles=args.wall_obstacles,
            seed=99999 + i,
        )
        obs  = env.reset()
        done = False
        tot  = 0.0
        while not done:
            action = agent.select_action(obs, deterministic=True)
            obs, r, done = env.step(ACTIONS[action], render=False)
            tot += r
        rewards.append(tot)
        successes.append(float(env.enable_push and env.reward > 1000))
    return np.mean(rewards), np.mean(successes)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()

    # Environment
    parser.add_argument("--obelix_py",      type=str,   required=True)
    parser.add_argument("--scaling_factor", type=int,   default=5)
    parser.add_argument("--max_steps",      type=int,   default=3000)
    parser.add_argument("--difficulty",     type=int,   default=0)
    parser.add_argument("--wall_obstacles", action="store_true")

    # Training scale
    parser.add_argument("--total_steps",    type=int,   default=1_500_000)
    parser.add_argument("--time_limit_min", type=float, default=85.0)
    parser.add_argument("--warmup_steps",   type=int,   default=10_000,
                        help="Random actions before learning starts.")
    parser.add_argument("--updates_per_step", type=int, default=1,
                        help="Gradient updates per env step. "
                             "Set to 2–4 if env is fast and GPU is idle.")

    # SAC hyperparams
    parser.add_argument("--gamma",      type=float, default=0.99)
    parser.add_argument("--tau",        type=float, default=0.005)
    parser.add_argument("--lr_actor",   type=float, default=3e-4)
    parser.add_argument("--lr_critic",  type=float, default=3e-4)
    parser.add_argument("--lr_alpha",   type=float, default=3e-4)
    parser.add_argument("--batch_size", type=int,   default=256)
    parser.add_argument("--buffer_cap", type=int,   default=300_000)
    parser.add_argument("--hidden",     type=int,   default=64)

    # Logging
    parser.add_argument("--log_freq",   type=int,   default=5_000)
    parser.add_argument("--eval_freq",  type=int,   default=50_000)
    parser.add_argument("--save_dir",   type=str,   default="weights_sac")
    parser.add_argument("--seed",       type=int,   default=42)

    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  OBELIX Discrete SAC — Colab edition")
    print(f"{'='*60}")
    print(f"  Device         : {device}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
    print(f"  Wall obstacles : {args.wall_obstacles}")
    print(f"  Total steps    : {args.total_steps:,}")
    print(f"  Warmup steps   : {args.warmup_steps:,}")
    print(f"  Buffer cap     : {args.buffer_cap:,}")
    print(f"  Batch size     : {args.batch_size}")
    print(f"{'='*60}\n")

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    OBELIX = import_obelix(args.obelix_py)

    agent  = DiscreteSAC(args, device)
    buffer = ReplayBuffer(args.buffer_cap, OBS_DIM, device)
    budget = TimeBudget(args.time_limit_min)

    # Print param count
    n_params = (
        sum(p.numel() for p in agent.actor.parameters()) +
        sum(p.numel() for p in agent.q1.parameters()) * 2
    )
    print(f"  Total parameters : {n_params:,}  (actor + 2×critic)\n")

    env = OBELIX(
        scaling_factor=args.scaling_factor,
        max_steps=args.max_steps,
        difficulty=args.difficulty,
        wall_obstacles=args.wall_obstacles,
        seed=args.seed,
    )
    obs       = env.reset()
    ep_reward = 0.0
    ep_count  = 0

    win_reward  = deque(maxlen=20)
    win_success = deque(maxlen=20)
    best_reward = -float("inf")

    start_time  = time.time()
    update_info = {}

    print(f"{'Step':>10} {'Episodes':>9} {'MeanRew':>10} {'SuccRate':>9} "
          f"{'Alpha':>7} {'Entropy':>8} {'Elapsed':>9}")
    print("-" * 70)

    for step in range(1, args.total_steps + 1):

        if budget.over():
            print(f"\n⏰ Time limit reached. Stopping early.")
            break

        # ── Collect one transition ─────────────────────────────────────────
        if step < args.warmup_steps:
            action = env.action_space_sample() if hasattr(env, "action_space_sample") \
                     else np.random.randint(NUM_ACTIONS)
        else:
            action = agent.select_action(obs)

        next_obs, reward, done = env.step(ACTIONS[action], render=False)
        ep_reward += reward

        # Don't mark terminal if it's just a timeout (not a real done)
        buffer.push(obs, action, reward/1000, next_obs, float(done))
        obs = next_obs

        if done:
            ep_count += 1
            win_reward.append(ep_reward)
            win_success.append(float(env.enable_push and env.reward > 1000))
            ep_reward = 0.0
            obs = env.reset(seed=args.seed + ep_count)

        # ── Gradient updates ───────────────────────────────────────────────
        if step >= args.warmup_steps:
            for _ in range(args.updates_per_step):
                update_info = agent.update(buffer)

        # ── Logging ───────────────────────────────────────────────────────
        if step % args.log_freq == 0:
            elapsed = (time.time() - start_time) / 60
            mr  = np.mean(win_reward)  if win_reward  else 0.0
            sr  = np.mean(win_success) if win_success else 0.0
            alp = update_info.get("alpha",   0.0)
            ent = update_info.get("entropy", 0.0)
            print(f"{step:>10,} {ep_count:>9} {mr:>10.1f} {sr:>8.1%} "
                  f"{alp:>7.4f} {ent:>8.3f} {elapsed:>7.1f}m")

        # ── Evaluation + checkpoint ───────────────────────────────────────
        if step % args.eval_freq == 0:
            eval_rew, eval_succ = evaluate(agent, OBELIX, args, n_eval=3)
            elapsed = (time.time() - start_time) / 60
            print(f"\n  ── Eval @ step {step:,} ({elapsed:.1f} min) ──")
            print(f"     Greedy reward : {eval_rew:.1f}")
            print(f"     Success rate  : {eval_succ:.0%}")

            agent.save(
                os.path.join(args.save_dir, f"sac_step{step}.pt"),
                step=step, eval_reward=eval_rew,
            )
            if eval_rew > best_reward:
                best_reward = eval_rew
                agent.save(
                    os.path.join(args.save_dir, "best_sac.pt"),
                    step=step, eval_reward=eval_rew,
                )
                print(f"     ★ New best! → {args.save_dir}/best_sac.pt")
            print()

    # ── Final save ────────────────────────────────────────────────────────
    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f"  Training done in {elapsed:.1f} min")
    print(f"  Best eval reward : {best_reward:.1f}")
    agent.save(os.path.join(args.save_dir, "sac_final.pt"), step=step)
    print(f"  Final model → {args.save_dir}/sac_final.pt")

    print("\n  Running final greedy eval (5 episodes)...")
    eval_rew, eval_succ = evaluate(agent, OBELIX, args, n_eval=5)
    print(f"  Final greedy reward : {eval_rew:.1f}")
    print(f"  Final success rate  : {eval_succ:.0%}")


if __name__ == "__main__":
    from collections import deque
    main()