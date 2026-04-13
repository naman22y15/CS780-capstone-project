"""
Submission template — PPO agent.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

from typing import Sequence
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")
OBS_DIM     = 18
NUM_ACTIONS = 5
HIDDEN      = 64   # must match --hidden used during training (default: 64)


# ── Architecture — EXACT copy from train_ppo_colab.py ────────────────────────
class ActorCritic(nn.Module):
    def __init__(self, obs_dim=OBS_DIM, hidden=HIDDEN, num_actions=NUM_ACTIONS):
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
        self.actor_head  = layer(hidden, num_actions, gain=0.01)
        self.critic_head = layer(hidden, 1,           gain=1.0)

    def forward(self, x):
        h = self.backbone(x)
        return self.actor_head(h), self.critic_head(h).squeeze(-1)


# ── Globals that persist across policy() calls ────────────────────────────────
_model: ActorCritic | None = None
_last_action: int | None   = None
_repeat_count: int         = 0

_MAX_REPEAT        = 2
_CLOSE_PROB_DELTA  = 0.05


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Return one action for the current observation."""

    global _model, _last_action, _repeat_count

    # ── Load model once ───────────────────────────────────────────────────────
    if _model is None:
        here  = os.path.dirname(__file__)
        ckpt  = torch.load(os.path.join(here, "ppo_best.pt"), map_location="cpu")

        # Checkpoint is a dict: {"model": state_dict, "optimizer": ..., ...}
        state_dict = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt

        _model = ActorCritic()
        _model.load_state_dict(state_dict)
        _model.eval()

    # ── Forward pass ──────────────────────────────────────────────────────────
    with torch.no_grad():
        x      = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)  # (1, 18)
        logits, _ = _model(x)
        probs  = F.softmax(logits, dim=-1).squeeze(0).numpy()         # (5,)

    best = int(np.argmax(probs))

    # ── Action smoothing (mirrors SARSA version) ──────────────────────────────
    if _last_action is not None:
        order    = np.argsort(-probs)
        top_prob = float(probs[order[0]])
        sec_prob = float(probs[order[1]])

        if (top_prob - sec_prob) < _CLOSE_PROB_DELTA:
            if _repeat_count < _MAX_REPEAT:
                best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0
        else:
            _repeat_count = 0

    _last_action = best
    return ACTIONS[best]