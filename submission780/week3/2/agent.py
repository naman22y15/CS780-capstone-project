"""
Submission template — Discrete SAC agent.
Action space: 'L45', 'L22', 'FW', 'R22', 'R45'
Observation : numpy array shape (18,)
"""

from typing import Sequence
import numpy as np
import os
import torch
import torch.nn as nn
import torch.nn.functional as F

ACTIONS     : Sequence[str] = ("L45", "L22", "FW", "R22", "R45")
OBS_DIM     = 18
NUM_ACTIONS = 5
HIDDEN      = 64


class Actor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(OBS_DIM, HIDDEN), nn.LayerNorm(HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),  nn.LayerNorm(HIDDEN), nn.ReLU(),
            nn.Linear(HIDDEN, HIDDEN),  nn.LayerNorm(HIDDEN), nn.ReLU(),
        )
        self.head = nn.Linear(HIDDEN, NUM_ACTIONS)

    def forward(self, x):
        return F.softmax(self.head(self.net(x)), dim=-1)


_actor        = None
_last_action  = None
_repeat_count = 0
_MAX_REPEAT   = 2
_CLOSE_DELTA  = 0.05


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _actor, _last_action, _repeat_count

    if _actor is None:
        ckpt   = torch.load(
            os.path.join(os.path.dirname(__file__), "best_sac.pt"),
            map_location="cpu",
        )
        _actor = Actor()
        _actor.load_state_dict(ckpt["actor"])
        _actor.eval()

    with torch.no_grad():
        x     = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        probs = _actor(x).squeeze(0).numpy()

    best = int(np.argmax(probs))

    if _last_action is not None:
        order = np.argsort(-probs)
        if (probs[order[0]] - probs[order[1]]) < _CLOSE_DELTA:
            if _repeat_count < _MAX_REPEAT:
                best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0
        else:
            _repeat_count = 0

    _last_action = best
    return ACTIONS[best]