"""
PPO trainer for OBELIX — optimised for Google Colab free tier (T4 GPU, ~90 min).

Colab T4 reality check
-----------------------
  • The bottleneck is NOT the GPU — it's the Python/cv2 env step (~0.5–1 ms/step).
  • At 1 ms/step: 1.5 hr = 5.4M steps theoretical max.
  • With PPO update overhead + env resets: ~1.2–1.8M steps in 90 min is realistic.
  • Strategy: keep network tiny (fits T4 easily), maximise env throughput
    (render=False always, vectorise episodes via manual loop, no cv2 windows).

Colab usage
-----------
  1. Upload obelix.py to Colab or mount Drive.
  2. !pip install torch numpy tqdm   (torch is pre-installed on Colab)
  3. !python train_ppo_colab.py --obelix_py /content/obelix.py --wall_obstacles

Expected timeline (T4, wall_obstacles, default settings):
  ~0–10 min   : Policy learns to move toward box (reward rising from -18 → -5)
  ~10–40 min  : Learns to attach to box (enable_push fires, success_rate > 0)
  ~40–90 min  : Learns to push box to boundary (success_rate climbs to 10–40%)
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
import torch.optim as optim
from torch.distributions import Categorical


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ACTIONS      = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS  = len(ACTIONS)
OBS_DIM      = 18


# ─────────────────────────────────────────────────────────────────────────────
# Colab time-budget guard
# ─────────────────────────────────────────────────────────────────────────────

class TimeBudget:
    """Stop training gracefully before Colab kills the session."""
    def __init__(self, minutes: float):
        self.deadline = time.time() + minutes * 60
        # Save 3 min for final checkpoint write + eval
        self.soft_deadline = self.deadline - 180

    def over_soft(self) -> bool:
        return time.time() >= self.soft_deadline

    def remaining_min(self) -> float:
        return max(0, (self.deadline - time.time()) / 60)


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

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


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Fraction of value-target variance explained by the critic. Target > 0.8."""
    var_y = np.var(y_true)
    return 1.0 - np.var(y_true - y_pred) / (var_y + 1e-8)


# ─────────────────────────────────────────────────────────────────────────────
# Network  (kept deliberately small for Colab)
# ─────────────────────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Shared-backbone actor-critic.

    Size: hidden=64, 3 layers → ~12k parameters.
    Why small?
      - Input is only 18 binary/float values. Larger networks overfit noise
        in the sensor readings and train slower per update on the T4.
      - The task complexity (navigate + push) is learnable in this capacity.
      - Inference is fast: ~0.05 ms/call on T4, negligible vs env step time.

    LayerNorm after every layer:
      Reward spans [-200, +2000]. Without normalisation, the critic's value
      targets jump by 10000x when the first success occurs, which causes
      exploding gradients in the shared backbone and corrupts the policy.
    """

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 64, num_actions: int = NUM_ACTIONS):
        super().__init__()

        def layer(in_f, out_f, gain=np.sqrt(2)):
            lin = nn.Linear(in_f, out_f)
            nn.init.orthogonal_(lin.weight, gain=gain)
            nn.init.constant_(lin.bias, 0.0)
            return lin

        self.backbone = nn.Sequential(
            layer(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            layer(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
            layer(hidden, hidden),  nn.LayerNorm(hidden), nn.ReLU(),
        )
        # Small init gain → near-uniform initial policy → better early exploration
        self.actor_head  = layer(hidden, num_actions, gain=0.01)
        self.critic_head = layer(hidden, 1,           gain=1.0)

    def forward(self, x):
        h = self.backbone(x)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)

    def get_action_and_value(self, x, action=None):
        logits, value = self(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        return action, dist.log_prob(action), dist.entropy(), value


# ─────────────────────────────────────────────────────────────────────────────
# Rollout Buffer
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    """
    n_steps = 1024 (Colab default, down from 2048).

    Why 1024 for Colab?
      With 1024 steps per rollout and ~1.5M total steps:
        → ~1465 PPO updates total.
      With 2048 steps:
        → ~732 updates — too few gradient steps for the wall case.
      Smaller buffer also means more frequent policy updates,
      which helps the agent adapt faster when it first discovers the box.
    """

    def __init__(self, n_steps: int, obs_dim: int, device: torch.device):
        self.n      = n_steps
        self.device = device
        self.obs      = torch.zeros(n_steps, obs_dim,  device=device)
        self.actions  = torch.zeros(n_steps,           device=device, dtype=torch.long)
        self.log_probs= torch.zeros(n_steps,           device=device)
        self.rewards  = torch.zeros(n_steps,           device=device)
        self.values   = torch.zeros(n_steps,           device=device)
        self.dones    = torch.zeros(n_steps,           device=device)
        self.ptr      = 0

    def store(self, obs, action, log_prob, reward, value, done):
        self.obs[self.ptr]       = obs
        self.actions[self.ptr]   = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr]   = reward
        self.values[self.ptr]    = value
        self.dones[self.ptr]     = done
        self.ptr += 1

    def reset(self): self.ptr = 0

    def compute_gae(self, last_value, gamma=0.99, lam=0.95):
        """
        GAE-λ advantage estimation.
        γ=0.99: keeps gradient signal alive over 500+ step episodes.
        λ=0.95: slight bias toward lower-variance 1-step TD targets.
        """
        adv  = torch.zeros_like(self.rewards)
        gae  = 0.0
        for t in reversed(range(self.n)):
            mask   = 1.0 - self.dones[t]
            nv     = last_value if t == self.n - 1 else self.values[t + 1]
            delta  = self.rewards[t] + gamma * nv * mask - self.values[t]
            gae    = delta + gamma * lam * mask * gae
            adv[t] = gae
        returns = adv + self.values
        return adv, returns


# ─────────────────────────────────────────────────────────────────────────────
# PPO Update
# ─────────────────────────────────────────────────────────────────────────────

def ppo_update(model, optimizer, buffer, last_value, args, device):
    adv, returns = buffer.compute_gae(last_value, args.gamma, args.lam)

    # Normalise advantages: critical because shaped rewards span [-200, +2000].
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    losses = []
    for _ in range(args.n_epochs):
        idx = torch.randperm(buffer.n, device=device)
        for start in range(0, buffer.n, args.minibatch_size):
            mb = idx[start : start + args.minibatch_size]

            _, new_lp, ent, new_val = model.get_action_and_value(
                buffer.obs[mb], buffer.actions[mb]
            )
            ratio = torch.exp(new_lp - buffer.log_probs[mb])

            a = adv[mb]
            pg = torch.max(
                -a * ratio,
                -a * torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps),
            ).mean()

            vf = 0.5 * ((new_val - returns[mb]) ** 2).mean()
            loss = pg + args.vf_coef * vf - args.ent_coef * ent.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            losses.append(loss.item())

    # Return stats for monitoring
    with torch.no_grad():
        _, _, _, new_val_all = model.get_action_and_value(buffer.obs, buffer.actions)
        ev = explained_variance(new_val_all.cpu().numpy(), returns.cpu().numpy())

    return float(np.mean(losses)), ev


# ─────────────────────────────────────────────────────────────────────────────
# Quick greedy evaluation (no render)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, OBELIX, args, device, n_eval=3):
    """Run n_eval greedy episodes. Keep short (3 eps) to not waste Colab time."""
    model.eval()
    rewards, successes = [], []
    with torch.no_grad():
        for i in range(n_eval):
            env  = OBELIX(
                scaling_factor=args.scaling_factor,
                max_steps=args.max_steps,
                difficulty=args.difficulty,
                wall_obstacles=args.wall_obstacles,
                seed=99999 + i,
            )
            obs  = torch.tensor(env.reset(), dtype=torch.float32, device=device)
            done = False
            tot  = 0.0
            while not done:
                logits, _ = model(obs.unsqueeze(0))
                a = logits.argmax(-1).item()
                raw, r, done = env.step(ACTIONS[a], render=False)
                obs = torch.tensor(raw, dtype=torch.float32, device=device)
                tot += r
            rewards.append(tot)
            successes.append(float(env.enable_push and env.reward > 1000))
    model.train()
    return np.mean(rewards), np.mean(successes)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="PPO for OBELIX — Colab edition")

    # ── Environment ──────────────────────────────────────────────────────────
    parser.add_argument("--obelix_py",       type=str,   required=True)
    parser.add_argument("--scaling_factor",  type=int,   default=5)
    parser.add_argument("--max_steps",       type=int,   default=3000,
                        help="Steps per episode. 3000 keeps episodes short enough "
                             "that we see many episodes per rollout.")
    parser.add_argument("--difficulty",      type=int,   default=0)
    parser.add_argument("--wall_obstacles",  action="store_true")

    # ── Time budget ──────────────────────────────────────────────────────────
    parser.add_argument("--time_limit_min",  type=float, default=85.0,
                        help="Stop collecting new rollouts after this many minutes. "
                             "Default 85 leaves 5 min for final save + eval.")

    # ── Scale  ───────────────────────────────────────────────────────────────
    parser.add_argument("--total_steps",     type=int,   default=1_500_000,
                        help="Hard cap on env steps. "
                             "Wall case: 1.5M in ~75–90 min on Colab T4. "
                             "No-wall case: 800k is usually enough.")
    parser.add_argument("--n_steps",         type=int,   default=1024,
                        help="Rollout buffer size per update. "
                             "1024 → ~1465 updates over 1.5M steps. "
                             "Smaller = more updates = faster wall-case learning.")

    # ── PPO core ─────────────────────────────────────────────────────────────
    parser.add_argument("--n_epochs",        type=int,   default=4,
                        help="Reuse each rollout 4 times. "
                             "More epochs improve sample efficiency but risk overfit "
                             "to stale on-policy data.")
    parser.add_argument("--minibatch_size",  type=int,   default=64)
    parser.add_argument("--gamma",           type=float, default=0.99,
                        help="High discount — success can be 500+ steps away.")
    parser.add_argument("--lam",             type=float, default=0.95)
    parser.add_argument("--clip_eps",        type=float, default=0.2)

    # ── Loss weights ─────────────────────────────────────────────────────────
    parser.add_argument("--lr",              type=float, default=3e-4)
    parser.add_argument("--lr_end",          type=float, default=1e-5,
                        help="Final LR after linear decay.")
    parser.add_argument("--ent_coef",        type=float, default=0.01,
                        help="Entropy bonus. "
                             "Wall case: 0.01 keeps agent exploring around walls. "
                             "Increase to 0.02 if agent gets stuck spinning in place.")
    parser.add_argument("--vf_coef",         type=float, default=0.5)
    parser.add_argument("--max_grad_norm",   type=float, default=0.5,
                        help="Clip gradients — prevents +2000 success spike "
                             "from blowing up shared backbone weights.")

    # ── Network ──────────────────────────────────────────────────────────────
    parser.add_argument("--hidden",          type=int,   default=64,
                        help="Hidden layer width. 64 saturates the 18-dim input. "
                             "128 adds <5% improvement but slows Colab inference.")

    # ── Misc ─────────────────────────────────────────────────────────────────
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--eval_freq",       type=int,   default=100,
                        help="Evaluate every N updates (not episodes). "
                             "100 updates × 1024 steps = every ~100k env steps.")
    parser.add_argument("--log_freq",        type=int,   default=10,
                        help="Print training stats every N updates.")
    parser.add_argument("--save_dir",        type=str,   default="weights_ppo")

    args = parser.parse_args()

    # ── Device ───────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*60}")
    print(f"  OBELIX PPO  —  Colab edition")
    print(f"{'='*60}")
    print(f"  Device         : {device}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM           : {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Wall obstacles : {args.wall_obstacles}")
    print(f"  Difficulty     : {args.difficulty}")
    print(f"  Total steps    : {args.total_steps:,}")
    print(f"  Time limit     : {args.time_limit_min} min")
    print(f"  Rollout size   : {args.n_steps}")
    total_updates = args.total_steps // args.n_steps
    print(f"  PPO updates    : {total_updates:,}")
    print(f"{'='*60}\n")

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    OBELIX = import_obelix(args.obelix_py)

    # ── Model ────────────────────────────────────────────────────────────────
    model     = ActorCritic(OBS_DIM, args.hidden, NUM_ACTIONS).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    # eps=1e-5: prevents update instability when gradients are tiny early in training

    print(f"  Parameters     : {sum(p.numel() for p in model.parameters()):,}")
    print()

    # Linear LR decay
    def get_lr(update: int) -> float:
        frac = min(update / total_updates, 1.0)
        lr   = args.lr + frac * (args.lr_end - args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    # ── Buffer ───────────────────────────────────────────────────────────────
    buffer = RolloutBuffer(args.n_steps, OBS_DIM, device)

    # ── Training state ───────────────────────────────────────────────────────
    budget      = TimeBudget(args.time_limit_min)
    global_step = 0
    ep_count    = 0
    ep_reward   = 0.0
    best_reward = -float("inf")

    # Rolling windows for smoothed logging
    win_reward  = deque(maxlen=50)
    win_success = deque(maxlen=50)
    win_ep_len  = deque(maxlen=50)

    # Init env + first obs
    env = OBELIX(
        scaling_factor=args.scaling_factor,
        max_steps=args.max_steps,
        difficulty=args.difficulty,
        wall_obstacles=args.wall_obstacles,
        seed=args.seed,
    )
    obs    = torch.tensor(env.reset(), dtype=torch.float32, device=device)
    ep_len = 0

    start_time = time.time()
    model.train()

    print(f"{'Update':>8} {'Step':>10} {'Episodes':>9} {'MeanRew':>10} {'SuccRate':>9} {'EvVar':>7} {'LR':>9} {'Elapsed':>9}")
    print("-" * 80)

    # ── Main training loop ───────────────────────────────────────────────────
    for update in range(total_updates):

        # ── Graceful early stop ───────────────────────────────────────────
        if budget.over_soft():
            print(f"\n⏰ Soft time limit reached ({args.time_limit_min - 3:.0f} min). "
                  f"Stopping to save model. {budget.remaining_min():.1f} min remaining.")
            break

        buffer.reset()
        lr = get_lr(update)

        # ── Collect rollout ───────────────────────────────────────────────
        for _ in range(args.n_steps):
            global_step += 1
            ep_len      += 1

            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs.unsqueeze(0))
                action   = action.squeeze(0)
                log_prob = log_prob.squeeze(0)
                value    = value.squeeze(0)

            raw, reward, done = env.step(ACTIONS[action.item()], render=False)
            ep_reward += reward

            buffer.store(
                obs, action, log_prob,
                torch.tensor(reward, device=device),
                value,
                torch.tensor(float(done), device=device),
            )
            obs = torch.tensor(raw, dtype=torch.float32, device=device)

            if done:
                ep_count += 1
                win_reward.append(ep_reward)
                win_success.append(float(env.enable_push and env.reward > 1000))
                win_ep_len.append(ep_len)
                ep_reward = 0.0
                ep_len    = 0
                obs_np = env.reset(seed=args.seed + ep_count)
                obs    = torch.tensor(obs_np, dtype=torch.float32, device=device)

        # Bootstrap
        with torch.no_grad():
            _, _, _, last_val = model.get_action_and_value(obs.unsqueeze(0))
            last_val = last_val.squeeze(0)

        # ── PPO update ────────────────────────────────────────────────────
        mean_loss, ev = ppo_update(model, optimizer, buffer, last_val, args, device)

        # ── Logging ───────────────────────────────────────────────────────
        if (update + 1) % args.log_freq == 0:
            elapsed = (time.time() - start_time) / 60
            mr  = np.mean(win_reward)  if win_reward  else 0.0
            sr  = np.mean(win_success) if win_success else 0.0
            print(
                f"{update+1:>8} {global_step:>10,} {ep_count:>9} "
                f"{mr:>10.1f} {sr:>8.1%} {ev:>7.3f} "
                f"{lr:>9.2e} {elapsed:>7.1f}m"
            )

        # ── Evaluation + checkpoint ───────────────────────────────────────
        if (update + 1) % args.eval_freq == 0:
            eval_rew, eval_succ = evaluate(model, OBELIX, args, device, n_eval=3)
            elapsed = (time.time() - start_time) / 60
            print(f"\n  ── Eval @ update {update+1} ({elapsed:.1f} min) ──")
            print(f"     Greedy reward : {eval_rew:.1f}")
            print(f"     Success rate  : {eval_succ:.0%}")

            ckpt = {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "update": update,
                "global_step": global_step,
                "eval_reward": eval_rew,
                "eval_success": eval_succ,
                "args": vars(args),
            }
            torch.save(ckpt, os.path.join(args.save_dir, f"ppo_update{update+1}.pt"))

            if eval_rew > best_reward:
                best_reward = eval_rew
                torch.save(ckpt, os.path.join(args.save_dir, "ppo_best.pt"))
                print(f"     ★ New best! Saved → {args.save_dir}/ppo_best.pt")
            print()

    # ── Final save ───────────────────────────────────────────────────────────
    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*60}")
    print(f"  Training finished in {elapsed:.1f} min")
    print(f"  Total env steps  : {global_step:,}")
    print(f"  Total episodes   : {ep_count:,}")
    print(f"  Best eval reward : {best_reward:.1f}")
    print(f"{'='*60}")

    final_path = os.path.join(args.save_dir, "ppo_final.pt")
    torch.save({
        "model": model.state_dict(),
        "global_step": global_step,
        "best_reward": best_reward,
        "args": vars(args),
    }, final_path)
    print(f"  Final model → {final_path}")

    # ── Final eval ───────────────────────────────────────────────────────────
    print("\n  Running final greedy evaluation (5 episodes)...")
    eval_rew, eval_succ = evaluate(model, OBELIX, args, device, n_eval=5)
    print(f"  Final greedy reward : {eval_rew:.1f}")
    print(f"  Final success rate  : {eval_succ:.0%}")


if __name__ == "__main__":
    main()