from typing import Sequence
import numpy as np
import os
import torch
import torch.nn as nn

ACTIONS = ("L45", "L22", "FW", "R22", "R45")
OBS_DIM = 18
NUM_ACTIONS = 5
HIDDEN = 64


class ActorCritic(nn.Module):
    def __init__(self):
        super().__init__()

        def layer(in_f, out_f, gain=np.sqrt(2)):
            lin = nn.Linear(in_f, out_f)
            nn.init.orthogonal_(lin.weight, gain=gain)
            nn.init.constant_(lin.bias, 0.0)
            return lin

        self.backbone = nn.Sequential(
            layer(OBS_DIM, HIDDEN), nn.LayerNorm(HIDDEN), nn.ReLU(),
            layer(HIDDEN,  HIDDEN), nn.LayerNorm(HIDDEN), nn.ReLU(),
            layer(HIDDEN,  HIDDEN), nn.LayerNorm(HIDDEN), nn.ReLU(),
        )

        # ✅ EXACT SAME as training
        self.actor_head  = layer(HIDDEN, NUM_ACTIONS, gain=0.01)
        self.critic_head = layer(HIDDEN, 1, gain=1.0)

    def forward(self, x):
        h = self.backbone(x)
        logits = self.actor_head(h)
        return logits


_model = None


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    global _model

    if _model is None:
        ckpt = torch.load(
            os.path.join(os.path.dirname(__file__), "icm_ppo_update400.pt"),
            map_location="cpu",
        )

        _model = ActorCritic()
        _model.load_state_dict(ckpt["model"])  # ✅ NOW PERFECT MATCH
        _model.eval()

    with torch.no_grad():
        x = torch.tensor(obs, dtype=torch.float32).unsqueeze(0)
        logits = _model(x)
        action = int(torch.argmax(logits, dim=-1).item())

    return ACTIONS[action]