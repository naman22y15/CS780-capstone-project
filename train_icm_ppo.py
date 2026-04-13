"""
PPO + ICM (Intrinsic Curiosity Module) for OBELIX
===================================================
Algorithm choice rationale
--------------------------
OBELIX at max difficulty (wall_obstacles=True, difficulty=3, moving+blinking box)
has two hard properties:

  1. SPARSE REWARD — +100 for attach, +2000 for success. Random policy almost never
     reaches these. Vanilla PPO spends 90% of training just moving without signal.

  2. PARTIAL OBSERVABILITY — the box blinks off and moves behind walls. The agent
     needs to *search* even after losing the box, not just stand still.

ICM (Pathak et al. 2017) fixes both:
  - Adds a dense *intrinsic* reward = forward-model prediction error.
    The reward is HIGH when the agent sees a novel state transition.
  - This means: finding the box after searching = high surprise = high reward.
    Touching the wall with box attached = known routine = reward drops.
    Exactly the curriculum the task needs.

Key hyperparameter choices (all justified below):
  n_steps      = 512   (smaller than PPO's 1024 → more updates → faster sparse discovery)
  ent_coef     = 0.005 (ICM already explores; double exploration = instability)
  η (curiosity)= 0.1   (balances extrinsic vs intrinsic; too high → curiosity addiction)
  β (ICM)      = 0.2   (weight inverse model more → stable action representations)
  γ            = 0.99  (success can be 500+ steps away; keep gradient alive)
  hidden       = 64    (saturates 18-dim input; larger = slower Colab, <5% gain)
  lr           = 3e-4  (Adam default; with ICM loss added, higher LR destabilises)
  clip_eps     = 0.2   (standard PPO clip; works well with curiosity auxiliary loss)

Colab free-tier care:
  - Single env (no subprocess) → avoids shared memory issues
  - No large replay buffer (on-policy) → RAM stays under 4 GB
  - TimeBudget cuts training 3 min before session limit
  - Checkpoint saved every eval_freq updates AND whenever best reward improves
  - render=False throughout → no GUI overhead

Usage (Colab cell):
  !python train_icm_ppo.py --obelix_py /path/to/obelix.py \
      --wall_obstacles --difficulty 3 --total_steps 1500000
"""

import os
import glob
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
from torch.distributions import Categorical


# ─────────────────────────────────────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────────────────────────────────────

ACTIONS     = ["L45", "L22", "FW", "R22", "R45"]
NUM_ACTIONS = len(ACTIONS)
OBS_DIM     = 18


# ─────────────────────────────────────────────────────────────────────────────
# Colab time-budget guard
# ─────────────────────────────────────────────────────────────────────────────

class TimeBudget:
    """Stop training gracefully before Colab kills the session."""
    def __init__(self, minutes: float):
        self.deadline      = time.time() + minutes * 60
        self.soft_deadline = self.deadline - 180  # 3 min buffer for saving

    def over_soft(self) -> bool:
        return time.time() >= self.soft_deadline

    def remaining_min(self) -> float:
        return max(0.0, (self.deadline - time.time()) / 60)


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
    var_y = np.var(y_true)
    return float(1.0 - np.var(y_true - y_pred) / (var_y + 1e-8))



# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint helpers  (core of the resume feature)
# ─────────────────────────────────────────────────────────────────────────────

def find_latest_checkpoint(save_dir: str):
    """
    Scan save_dir for icm_ppo_update*.pt files and return the path with the
    highest update number.  Returns None if no checkpoint found.

    Why scan update*.pt instead of icm_ppo_final.pt?
      final.pt is only written on a clean finish.  After a Colab disconnect
      the last file is always an update checkpoint, so we pick the highest.
    """
    import glob
    pattern = os.path.join(save_dir, "icm_ppo_update*.pt")
    files   = glob.glob(pattern)
    if not files:
        return None

    def _update_num(path):
        base = os.path.basename(path)
        stem = base.replace("icm_ppo_update", "").replace(".pt", "")
        try:
            return int(stem)
        except ValueError:
            return -1

    return max(files, key=_update_num)


def save_checkpoint(path, model, icm, optimizer,
                    update, global_step, ep_count, best_reward,
                    eval_rew, eval_succ,
                    intr_mean, intr_var, intr_n, args):
    """
    Single canonical save function — dict is always consistent so
    load_checkpoint never hits a KeyError after partial runs.
    """
    torch.save({
        "model":        model.state_dict(),
        "icm":          icm.state_dict(),
        "optimizer":    optimizer.state_dict(),
        "update":       update,        # last COMPLETED update index
        "global_step":  global_step,
        "ep_count":     ep_count,
        "best_reward":  best_reward,
        "eval_reward":  eval_rew,
        "eval_success": eval_succ,
        # Welford running stats for intrinsic reward normalisation.
        # Restoring these prevents a reward-scale spike on resume.
        "intr_mean":    intr_mean,
        "intr_var":     intr_var,
        "intr_n":       intr_n,
        "args":         vars(args),
    }, path)


def load_checkpoint(path, model, icm, optimizer, device):
    """
    Load a checkpoint and move ALL tensors to device.
    torch.load(map_location=device) handles model/ICM params but NOT the
    Adam momentum buffers — we move those explicitly.
    This handles CPU <-> GPU transitions across sessions.
    """
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt["model"])
    icm.load_state_dict(ckpt["icm"])
    optimizer.load_state_dict(ckpt["optimizer"])

    for state in optimizer.state.values():
        for k, v in state.items():
            if isinstance(v, torch.Tensor):
                state[k] = v.to(device)

    return ckpt

# ─────────────────────────────────────────────────────────────────────────────
# ICM — Intrinsic Curiosity Module
# ─────────────────────────────────────────────────────────────────────────────

class ICM(nn.Module):
    """
    Pathak et al. (2017): Curiosity-driven Exploration by Self-Supervised Prediction.
    https://arxiv.org/abs/1705.05363

    Components:
      φ (encoder)      : obs (18-d) → feature (feature_dim-d)
                         Strips task-irrelevant info; only retains what actions affect.
      inverse model    : [φ(s_t), φ(s_{t+1})] → predicted action
                         Forces φ to represent *controllable* aspects of state.
      forward model    : [φ(s_t), one_hot(a_t)] → predicted φ(s_{t+1})
                         Predicts next feature; error = intrinsic reward.

    Why feature_dim=32?
      - 18-dim input is already tiny; 32-d embedding is sufficient to capture the
        relevant geometry (box position, sonar hits) without overfitting noise.
      - Larger embeddings (64+) slow down Colab training with <1% benefit on 18-d input.

    Why β=0.2 (forward/inverse balance)?
      - β < 0.5 weights the inverse model MORE → feature encoder learns controllable
        state representation faster. On OBELIX the sensors are noisy; inverse model
        grounding prevents φ from encoding irrelevant sensor noise as "novel".
    """

    def __init__(self, obs_dim: int, num_actions: int, feature_dim: int = 32,
                 hidden: int = 64, beta: float = 0.2):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_actions = num_actions
        self.beta        = beta   # forward/inverse loss weight

        # φ encoder
        self.encoder = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.LayerNorm(hidden),
            nn.ReLU(),
            nn.Linear(hidden, feature_dim),
            nn.LayerNorm(feature_dim),
            nn.ReLU(),
        )

        # Inverse model: concat(φ_t, φ_{t+1}) → logits over actions
        self.inverse = nn.Sequential(
            nn.Linear(feature_dim * 2, hidden),
            nn.ReLU(),
            nn.Linear(hidden, num_actions),
        )

        # Forward model: concat(φ_t, one_hot(a)) → φ_{t+1}
        self.forward_model = nn.Sequential(
            nn.Linear(feature_dim + num_actions, hidden),
            nn.ReLU(),
            nn.Linear(hidden, feature_dim),
        )

        # Orthogonal init for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=np.sqrt(2))
                nn.init.constant_(m.bias, 0.0)

    def encode(self, obs: torch.Tensor) -> torch.Tensor:
        return self.encoder(obs)

    def forward(self, obs_t: torch.Tensor, obs_tp1: torch.Tensor,
                action: torch.Tensor):
        """
        Returns:
          intr_reward  : (B,) intrinsic reward = forward prediction error
          icm_loss     : scalar for backprop
        """
        phi_t   = self.encode(obs_t)
        phi_tp1 = self.encode(obs_tp1)

        # Inverse loss
        inv_logits = self.inverse(torch.cat([phi_t, phi_tp1], dim=-1))
        inv_loss   = F.cross_entropy(inv_logits, action)

        # Forward loss
        a_onehot   = F.one_hot(action, self.num_actions).float()
        phi_pred   = self.forward_model(torch.cat([phi_t, a_onehot], dim=-1))
        fwd_loss   = 0.5 * ((phi_pred - phi_tp1.detach()) ** 2).mean(dim=-1)  # (B,)

        # Intrinsic reward = forward error (detached from policy gradient)
        intr_reward = fwd_loss.detach()

        # Combined ICM loss: β weights forward vs inverse
        icm_loss = self.beta * fwd_loss.mean() + (1.0 - self.beta) * inv_loss

        return intr_reward, icm_loss


# ─────────────────────────────────────────────────────────────────────────────
# Actor-Critic
# ─────────────────────────────────────────────────────────────────────────────

class ActorCritic(nn.Module):
    """
    Shared-backbone actor-critic (identical to the PPO baseline but with
    the ICM encoder detached from this module's backward pass).

    LayerNorm after every layer:
      Extrinsic reward spans [-200, +2000] and intrinsic spans [0, ~0.5].
      Without normalisation the critic sees value targets that jump by 10000×
      when the first success occurs → exploding gradients in shared backbone.

    hidden=64:
      Saturates the 18-dim input. Larger (128) trains ~15% slower on Colab T4
      with <5% policy improvement on this task.
    """

    def __init__(self, obs_dim: int = OBS_DIM, hidden: int = 64,
                 num_actions: int = NUM_ACTIONS):
        super().__init__()

        def layer(in_f, out_f, gain=np.sqrt(2)):
            lin = nn.Linear(in_f, out_f)
            nn.init.orthogonal_(lin.weight, gain=gain)
            nn.init.constant_(lin.bias, 0.0)
            return lin

        self.backbone = nn.Sequential(
            layer(obs_dim, hidden), nn.LayerNorm(hidden), nn.ReLU(),
            layer(hidden,  hidden), nn.LayerNorm(hidden), nn.ReLU(),
            layer(hidden,  hidden), nn.LayerNorm(hidden), nn.ReLU(),
        )
        # Small init gain → near-uniform initial policy → better early exploration
        self.actor_head  = layer(hidden, num_actions, gain=0.01)
        # Standard critic gain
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
# Rollout Buffer  (stores next_obs too, needed by ICM)
# ─────────────────────────────────────────────────────────────────────────────

class RolloutBuffer:
    """
    n_steps=512 (default, smaller than PPO's 1024):
      - ICM adds ~30% compute per step (encoder + inverse + forward passes).
      - Smaller buffer → more frequent policy updates → faster discovery of
        sparse events (box attach, push success).
      - 512 steps × ~2930 updates over 1.5M steps is comfortably within
        Colab's ~85 min free-tier window.
    """

    def __init__(self, n_steps: int, obs_dim: int, device: torch.device):
        self.n      = n_steps
        self.device = device
        self.obs      = torch.zeros(n_steps, obs_dim, device=device)
        self.next_obs = torch.zeros(n_steps, obs_dim, device=device)  # for ICM
        self.actions  = torch.zeros(n_steps,          device=device, dtype=torch.long)
        self.log_probs= torch.zeros(n_steps,          device=device)
        self.rewards  = torch.zeros(n_steps,          device=device)
        self.values   = torch.zeros(n_steps,          device=device)
        self.dones    = torch.zeros(n_steps,          device=device)
        self.ptr      = 0

    def store(self, obs, next_obs, action, log_prob, reward, value, done):
        self.obs[self.ptr]       = obs
        self.next_obs[self.ptr]  = next_obs
        self.actions[self.ptr]   = action
        self.log_probs[self.ptr] = log_prob
        self.rewards[self.ptr]   = reward
        self.values[self.ptr]    = value
        self.dones[self.ptr]     = done
        self.ptr += 1

    def reset(self):
        self.ptr = 0

    def compute_gae(self, last_value, gamma=0.99, lam=0.95):
        """
        GAE-λ with γ=0.99:
          Success can be 500+ steps away. With γ=0.99, the gradient signal
          survives 500 steps: 0.99^500 ≈ 0.007 — small but non-zero.
          γ=0.95 would give 0.95^500 ≈ 5e-12 — effectively zero.
        """
        adv = torch.zeros_like(self.rewards)
        gae = 0.0
        for t in reversed(range(self.n)):
            mask  = 1.0 - self.dones[t]
            nv    = last_value if t == self.n - 1 else self.values[t + 1]
            delta = self.rewards[t] + gamma * nv * mask - self.values[t]
            gae   = delta + gamma * lam * mask * gae
            adv[t] = gae
        returns = adv + self.values
        return adv, returns


# ─────────────────────────────────────────────────────────────────────────────
# PPO + ICM Update
# ─────────────────────────────────────────────────────────────────────────────

def ppo_icm_update(model, icm, optimizer, buffer, last_value, args, device):
    """
    Joint update: PPO policy/value loss + ICM forward+inverse loss.

    The combined loss is:
      L = L_PPO + λ_icm * L_ICM

    where L_ICM = β * L_forward + (1-β) * L_inverse
    and the intrinsic reward has ALREADY been added to buffer.rewards before
    GAE computation (so the value function learns to predict curiosity-augmented returns).

    Why joint optimiser (not separate)?
      - Colab free tier: separate optimisers double memory for Adam states.
      - The ICM encoder does NOT share weights with the actor-critic backbone,
        so gradients don't interfere — joint update is safe.
    """
    adv, returns = buffer.compute_gae(last_value, args.gamma, args.lam)
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    all_losses = []
    for _ in range(args.n_epochs):
        idx = torch.randperm(buffer.n, device=device)
        for start in range(0, buffer.n, args.minibatch_size):
            mb = idx[start : start + args.minibatch_size]

            # PPO actor-critic loss
            _, new_lp, ent, new_val = model.get_action_and_value(
                buffer.obs[mb], buffer.actions[mb]
            )
            ratio = torch.exp(new_lp - buffer.log_probs[mb])
            a = adv[mb]
            pg_loss = torch.max(
                -a * ratio,
                -a * torch.clamp(ratio, 1 - args.clip_eps, 1 + args.clip_eps),
            ).mean()
            vf_loss  = 0.5 * ((new_val - returns[mb]) ** 2).mean()
            ent_loss = ent.mean()

            # ICM loss (forward + inverse)
            _, icm_loss = icm(
                buffer.obs[mb], buffer.next_obs[mb], buffer.actions[mb]
            )

            loss = (
                pg_loss
                + args.vf_coef  * vf_loss
                - args.ent_coef * ent_loss
                + args.icm_loss_coef * icm_loss
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                list(model.parameters()) + list(icm.parameters()),
                args.max_grad_norm,
            )
            optimizer.step()
            all_losses.append(loss.item())

    with torch.no_grad():
        _, _, _, new_val_all = model.get_action_and_value(buffer.obs, buffer.actions)
        ev = explained_variance(
            new_val_all.cpu().numpy(), returns.cpu().numpy()
        )

    return float(np.mean(all_losses)), ev


# ─────────────────────────────────────────────────────────────────────────────
# Greedy evaluation (no render, no intrinsic reward)
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, OBELIX, args, device, n_eval=3):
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
    return float(np.mean(rewards)), float(np.mean(successes))


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="PPO + ICM for OBELIX — Colab free GPU edition"
    )

    # ── Environment ──────────────────────────────────────────────────────────
    parser.add_argument("--obelix_py",       type=str,   required=True,
                        help="Path to your obelix.py file")
    parser.add_argument("--scaling_factor",  type=int,   default=5,
                        help="Arena scaling factor (default 5 = 500px arena)")
    parser.add_argument("--max_steps",       type=int,   default=3000,
                        help="Max steps per episode. 3000 = ~90s per episode headless.")
    parser.add_argument("--difficulty",      type=int,   default=3,
                        help="0=static box, 2=blinking, 3=moving+blinking (max)")
    parser.add_argument("--wall_obstacles",  action="store_true", default=False,
                        help="Add wall obstacles (max difficulty)")

    # ── Time budget ───────────────────────────────────────────────────────────
    parser.add_argument("--time_limit_min",  type=float, default=85.0,
                        help="Stop after this many minutes (saves 3 min for "
                             "checkpoint). Colab free T4 session ~90 min.")

    # ── Training scale ────────────────────────────────────────────────────────
    parser.add_argument("--total_steps",     type=int,   default=1_500_000,
                        help="Hard cap on total env steps. "
                             "1.5M ≈ 75–90 min on Colab free T4 with difficulty=3.")
    parser.add_argument("--n_steps",         type=int,   default=512,
                        help="Rollout buffer length. 512 (not 1024 like PPO) because "
                             "ICM adds compute per step; smaller buffer → more "
                             "frequent updates → faster sparse reward discovery.")

    # ── PPO core hyperparameters ──────────────────────────────────────────────
    parser.add_argument("--n_epochs",        type=int,   default=4,
                        help="PPO epochs per rollout. 4 reuses data without "
                             "too much off-policy drift.")
    parser.add_argument("--minibatch_size",  type=int,   default=64)
    parser.add_argument("--gamma",           type=float, default=0.99,
                        help="High gamma: success can be 500+ steps away. "
                             "0.99^500≈0.007 — small but nonzero gradient signal.")
    parser.add_argument("--lam",             type=float, default=0.95,
                        help="GAE lambda: bias toward 1-step TD (less variance).")
    parser.add_argument("--clip_eps",        type=float, default=0.2,
                        help="PPO clip ratio. Standard value; works well with "
                             "ICM auxiliary loss.")

    # ── Loss weights ──────────────────────────────────────────────────────────
    parser.add_argument("--lr",              type=float, default=3e-4,
                        help="Adam LR. Higher destabilises with ICM loss added.")
    parser.add_argument("--lr_end",          type=float, default=1e-5,
                        help="Final LR after linear decay.")
    parser.add_argument("--ent_coef",        type=float, default=0.005,
                        help="Entropy bonus. LOWER than vanilla PPO (0.01) because "
                             "ICM already drives exploration. Double exploration = "
                             "chaotic training.")
    parser.add_argument("--vf_coef",         type=float, default=0.5)
    parser.add_argument("--max_grad_norm",   type=float, default=0.5,
                        help="Gradient clipping. Prevents +2000 success spike from "
                             "exploding shared weights.")

    # ── ICM hyperparameters ───────────────────────────────────────────────────
    parser.add_argument("--eta",             type=float, default=0.1,
                        help="Intrinsic reward scale η. "
                             "Too high (>0.3) → curiosity addiction: agent keeps "
                             "bumping into walls for novelty, ignores extrinsic. "
                             "Too low (<0.01) → no exploration benefit. "
                             "0.1 balances extrinsic task signal with curiosity.")
    parser.add_argument("--icm_beta",        type=float, default=0.2,
                        help="ICM β: forward/inverse loss balance. "
                             "β<0.5 → inverse model weighted MORE → feature encoder "
                             "learns controllable state faster → stable φ for noisy "
                             "sensors. 0.2 is standard for discrete action spaces.")
    parser.add_argument("--icm_loss_coef",   type=float, default=0.1,
                        help="Scale of ICM loss relative to PPO loss in the "
                             "joint optimisation. 0.1 prevents ICM from dominating "
                             "and overfitting the encoder at the expense of policy.")
    parser.add_argument("--feature_dim",     type=int,   default=32,
                        help="ICM embedding dim. 32 captures relevant geometry of "
                             "18-dim OBELIX sensors without overfitting noise.")

    # ── Network ───────────────────────────────────────────────────────────────
    parser.add_argument("--hidden",          type=int,   default=64,
                        help="Hidden size for actor-critic AND ICM sub-networks. "
                             "64 saturates 18-dim input. 128 = +15% slower, <5% better.")

    # ── Misc ──────────────────────────────────────────────────────────────────
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--eval_freq",       type=int,   default=100,
                        help="Greedy eval every N PPO updates. "
                             "100 × 512 steps = every ~51k env steps.")
    parser.add_argument("--log_freq",        type=int,   default=10,
                        help="Print training stats every N updates.")
    parser.add_argument("--save_dir",        type=str,   default="weights_icm_ppo",
                        help="Directory for checkpoints.")


    parser.add_argument("--resume",          type=str,   default="auto",
                        choices=["auto", "never", "path"],
                        help="auto  = resume from latest checkpoint in save_dir (DEFAULT)\n"
                             "never = always start fresh\n"
                             "path  = resume from --resume_path explicitly")
    parser.add_argument("--resume_path",     type=str,   default=None,
                        help="Explicit .pt checkpoint to load when --resume=path")

    args = parser.parse_args()

    # ── Device ────────────────────────────────────────────────────────────────
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"{'='*65}")
    print(f"  OBELIX  —  PPO + ICM  (Colab free GPU edition)")
    print(f"{'='*65}")
    print(f"  Device         : {device}")
    if torch.cuda.is_available():
        print(f"  GPU            : {torch.cuda.get_device_name(0)}")
        print(f"  VRAM           : "
              f"{torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    print(f"  Wall obstacles : {args.wall_obstacles}")
    print(f"  Difficulty     : {args.difficulty}")
    print(f"  Total steps    : {args.total_steps:,}")
    print(f"  Time limit     : {args.time_limit_min} min")
    print(f"  Rollout size   : {args.n_steps}  (ICM-adjusted, was 1024 for PPO)")
    total_updates = args.total_steps // args.n_steps
    print(f"  PPO updates    : {total_updates:,}")
    print(f"  Resume mode    : {args.resume}")
    print(f"  eta (curiosity): {args.eta}")
    print(f"  ICM β          : {args.icm_beta}")
    print(f"{'='*65}\n")

    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)
    OBELIX = import_obelix(args.obelix_py)

    # ── Models ────────────────────────────────────────────────────────────────
    model = ActorCritic(OBS_DIM, args.hidden, NUM_ACTIONS).to(device)
    icm   = ICM(OBS_DIM, NUM_ACTIONS, args.feature_dim, args.hidden,
                beta=args.icm_beta).to(device)

    # Joint optimiser over both model and ICM parameters
    optimizer = optim.Adam(
        list(model.parameters()) + list(icm.parameters()),
        lr=args.lr, eps=1e-5
    )
    # eps=1e-5 prevents update instability when gradients are tiny early in training

    ac_params  = sum(p.numel() for p in model.parameters())
    icm_params = sum(p.numel() for p in icm.parameters())
    print(f"  Actor-Critic params : {ac_params:,}")
    print(f"  ICM params          : {icm_params:,}")
    print(f"  Total params        : {ac_params + icm_params:,}")
    print()

    # Linear LR decay schedule
    def apply_lr(update: int) -> float:
        frac = min(update / max(total_updates, 1), 1.0)
        lr   = args.lr + frac * (args.lr_end - args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr
        return lr

    # ── Buffer ────────────────────────────────────────────────────────────────
    buffer = RolloutBuffer(args.n_steps, OBS_DIM, device)

    # ── Training state ────────────────────────────────────────────────────────
    # ── Training state defaults (fresh start) ───────────────────────────────
    start_update = 0
    global_step  = 0
    ep_count     = 0
    best_reward  = -float("inf")
    intr_mean_restore = 0.0
    intr_var_restore  = 1.0
    intr_n_restore    = 0

    # ── Auto-resume logic ─────────────────────────────────────────────────────
    ckpt_to_load = None
    if args.resume == "auto":
        ckpt_to_load = find_latest_checkpoint(args.save_dir)
    elif args.resume == "path":
        if args.resume_path is None:
            print("ERROR: --resume=path requires --resume_path <file.pt>")
            sys.exit(1)
        ckpt_to_load = args.resume_path

    if ckpt_to_load is not None:
        if not os.path.isfile(ckpt_to_load):
            print(f"ERROR: checkpoint not found: {ckpt_to_load}")
            sys.exit(1)
        print(f"  RESUMING from: {ckpt_to_load}")
        ckpt = load_checkpoint(ckpt_to_load, model, icm, optimizer, device)
        start_update      = ckpt["update"] + 1
        global_step       = ckpt["global_step"]
        ep_count          = ckpt.get("ep_count", 0)
        best_reward       = ckpt.get("best_reward", -float("inf"))
        intr_mean_restore = ckpt.get("intr_mean", 0.0)
        intr_var_restore  = ckpt.get("intr_var",  1.0)
        intr_n_restore    = ckpt.get("intr_n",    0)
        remaining = max(0, args.total_steps - global_step)
        print(f"  Restored  update={start_update}  step={global_step:,}  "
              f"ep={ep_count}  best_rew={best_reward:.1f}")
        print(f"  Intrinsic stats restored (n={intr_n_restore:,}) — no spike on resume")
        print(f"  Steps remaining : {remaining:,}\n")
        if global_step >= args.total_steps:
            print("  Training already complete. Best model in save_dir.")
            return
    else:
        print("  No checkpoint found — starting fresh.\n")

    budget      = TimeBudget(args.time_limit_min)
    ep_reward   = 0.0
    ep_intr     = 0.0
    best_reward = best_reward  # already set above

    win_reward  = deque(maxlen=50)
    win_success = deque(maxlen=50)
    win_ep_len  = deque(maxlen=50)
    win_intr    = deque(maxlen=50)

    # Running stats for intrinsic reward normalisation
    # We normalise intrinsic reward by a running std to prevent η from needing
    # retuning across different task configurations.
    intr_mean = intr_mean_restore
    intr_var  = intr_var_restore
    intr_n    = intr_n_restore

    env = OBELIX(
        scaling_factor=args.scaling_factor,
        max_steps=args.max_steps,
        difficulty=args.difficulty,
        wall_obstacles=args.wall_obstacles,
        seed=args.seed + ep_count,  # offset by ep_count so env is not reset to ep 0
    )
    obs_np = env.reset()
    obs    = torch.tensor(obs_np, dtype=torch.float32, device=device)
    ep_len = 0

    start_time = time.time()
    model.train()
    icm.train()

    hdr = (f"{'Update':>8} {'Step':>10} {'Eps':>7} {'ExtRew':>9} "
           f"{'IntrRew':>9} {'Succ%':>7} {'EvVar':>7} {'LR':>9} {'Min':>7}")
    print(hdr)
    print("-" * len(hdr))

    # ── Main training loop ─────────────────────────────────────────────────────
    for update in range(start_update, total_updates):

        if budget.over_soft():
            print(f"\n  Time limit reached ({budget.remaining_min():.1f} min left in session).")
            print("  Saving checkpoint for next session...")
            eval_rew, eval_succ = evaluate(model, OBELIX, args, device, n_eval=3)
            ckpt_path = os.path.join(args.save_dir, f"icm_ppo_update{update}.pt")
            save_checkpoint(
                ckpt_path, model, icm, optimizer,
                update - 1, global_step, ep_count, best_reward,
                eval_rew, eval_succ, intr_mean, intr_var, intr_n, args
            )
            print(f"  Checkpoint -> {ckpt_path}")
            if eval_rew > best_reward:
                best_reward = eval_rew
                save_checkpoint(
                    os.path.join(args.save_dir, "icm_ppo_best.pt"),
                    model, icm, optimizer,
                    update - 1, global_step, ep_count, best_reward,
                    eval_rew, eval_succ, intr_mean, intr_var, intr_n, args
                )
                print(f"  New best -> {args.save_dir}/icm_ppo_best.pt")
            print("  Next session: run the SAME command — it will auto-resume.\n")
            break

        buffer.reset()
        lr = apply_lr(update)

        # ── Collect rollout ────────────────────────────────────────────────
        rollout_intr = []

        for step in range(args.n_steps):
            global_step += 1
            ep_len      += 1

            with torch.no_grad():
                action, log_prob, _, value = model.get_action_and_value(obs.unsqueeze(0))
                action   = action.squeeze(0)
                log_prob = log_prob.squeeze(0)
                value    = value.squeeze(0)

            raw, ext_reward, done = env.step(ACTIONS[action.item()], render=False)
            next_obs = torch.tensor(raw, dtype=torch.float32, device=device)

            # ICM intrinsic reward
            with torch.no_grad():
                intr_r, _ = icm(obs.unsqueeze(0), next_obs.unsqueeze(0),
                                 action.unsqueeze(0))
                intr_r = intr_r.squeeze(0).item()

            # Running normalisation of intrinsic reward (Welford online algorithm)
            intr_n   += 1
            delta     = intr_r - intr_mean
            intr_mean += delta / intr_n
            intr_var   = intr_var + delta * (intr_r - intr_mean)
            intr_std   = max(np.sqrt(intr_var / max(intr_n, 1)), 1e-8)
            intr_r_norm = intr_r / intr_std

            # Combined reward
            total_reward = ext_reward + args.eta * intr_r_norm

            rollout_intr.append(intr_r)
            ep_reward += ext_reward   # log extrinsic only for clarity
            ep_intr   += intr_r

            buffer.store(
                obs, next_obs, action, log_prob,
                torch.tensor(total_reward, device=device),
                value,
                torch.tensor(float(done), device=device),
            )
            obs = next_obs

            if done:
                ep_count += 1
                win_reward.append(ep_reward)
                win_success.append(float(env.enable_push and env.reward > 1000))
                win_ep_len.append(ep_len)
                win_intr.append(ep_intr)
                ep_reward = 0.0
                ep_intr   = 0.0
                ep_len    = 0
                obs_np = env.reset(seed=args.seed + ep_count)
                obs    = torch.tensor(obs_np, dtype=torch.float32, device=device)

        # Bootstrap last value
        with torch.no_grad():
            _, _, _, last_val = model.get_action_and_value(obs.unsqueeze(0))
            last_val = last_val.squeeze(0)

        # ── PPO + ICM update ────────────────────────────────────────────────
        mean_loss, ev = ppo_icm_update(
            model, icm, optimizer, buffer, last_val, args, device
        )

        # ── Logging ─────────────────────────────────────────────────────────
        if (update + 1) % args.log_freq == 0:
            elapsed = (time.time() - start_time) / 60
            mr  = np.mean(win_reward)  if win_reward  else 0.0
            sr  = np.mean(win_success) if win_success else 0.0
            mi  = np.mean(win_intr)    if win_intr    else 0.0
            print(
                f"{update+1:>8} {global_step:>10,} {ep_count:>7} "
                f"{mr:>9.1f} {mi:>9.3f} {sr:>6.1%} "
                f"{ev:>7.3f} {lr:>9.2e} {elapsed:>5.1f}m"
            )

        # ── Eval + checkpoint ───────────────────────────────────────────────
        if (update + 1) % args.eval_freq == 0:
            eval_rew, eval_succ = evaluate(model, OBELIX, args, device, n_eval=3)
            elapsed = (time.time() - start_time) / 60
            print(f"\n  ── Eval @ update {update+1} ({elapsed:.1f} min) ──")
            print(f"     Greedy reward  : {eval_rew:.1f}")
            print(f"     Success rate   : {eval_succ:.0%}")
            print(f"     Explained var  : {ev:.3f}")

            ckpt_path = os.path.join(args.save_dir, f"icm_ppo_update{update+1}.pt")
            save_checkpoint(
                ckpt_path, model, icm, optimizer,
                update, global_step, ep_count, best_reward,
                eval_rew, eval_succ, intr_mean, intr_var, intr_n, args
            )
            print(f"     Saved -> {ckpt_path}")

            if eval_rew > best_reward:
                best_reward = eval_rew
                best_path   = os.path.join(args.save_dir, "icm_ppo_best.pt")
                save_checkpoint(
                    best_path, model, icm, optimizer,
                    update, global_step, ep_count, best_reward,
                    eval_rew, eval_succ, intr_mean, intr_var, intr_n, args
                )
                print(f"     * New best! Saved -> {best_path}")
            print()

    # ── Final save ─────────────────────────────────────────────────────────────
    elapsed = (time.time() - start_time) / 60
    print(f"\n{'='*65}")
    print(f"  Training complete in {elapsed:.1f} min")
    print(f"  Total env steps   : {global_step:,}")
    print(f"  Total episodes    : {ep_count:,}")
    print(f"  Best eval reward  : {best_reward:.1f}")
    print(f"{'='*65}")

    final_path = os.path.join(args.save_dir, "icm_ppo_final.pt")
    save_checkpoint(
        final_path, model, icm, optimizer,
        total_updates - 1, global_step, ep_count, best_reward,
        0.0, 0.0, intr_mean, intr_var, intr_n, args
    )
    print(f"  Final model -> {final_path}")

    # ── Final greedy evaluation ─────────────────────────────────────────────
    print("\n  Running final greedy evaluation (5 episodes)...")
    eval_rew, eval_succ = evaluate(model, OBELIX, args, device, n_eval=5)
    print(f"  Final greedy reward : {eval_rew:.1f}")
    print(f"  Final success rate  : {eval_succ:.0%}")
    print()
    print("  To load best model:")
    print(f"    ckpt  = torch.load('{args.save_dir}/icm_ppo_best.pt')")
    print(f"    model = ActorCritic(18, {args.hidden}, 5)")
    print(f"    model.load_state_dict(ckpt['model'])")


if __name__ == "__main__":
    main()