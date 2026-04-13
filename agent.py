"""
Monte Carlo First-Visit evaluation agent for OBELIX

Loads a pretrained Q-table from q_table.npy placed next to agent.py

Submission structure:
submission.zip
    agent.py
    q_table.npy
"""

from __future__ import annotations
from typing import List, Optional
import os
import numpy as np


ACTIONS: List[str] = ["L45", "L22", "FW", "R22", "R45"]

_q_table: Optional[dict] = None

_last_action: Optional[int] = None
_repeat_count: int = 0

_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05


def _load_once():
    global _q_table

    if _q_table is not None:
        return

    here = os.path.dirname(__file__)
    qpath = os.path.join(here, "q_table.npy")

    if not os.path.exists(qpath):
        raise FileNotFoundError(
            "q_table.npy not found next to agent.py. Train Monte Carlo offline and include it."
        )

    _q_table = np.load(qpath, allow_pickle=True).item()


def _get_q_values(state):

    if state in _q_table:
        return _q_table[state]

    return np.zeros(len(ACTIONS))


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:

    global _last_action, _repeat_count

    _load_once()

    state = tuple(obs)

    q = _get_q_values(state)

    best = int(np.argmax(q))

    # action smoothing (same idea as DQN agent)
    if _last_action is not None:

        order = np.argsort(-q)

        best_q = float(q[order[0]])
        second_q = float(q[order[1]])

        if (best_q - second_q) < _CLOSE_Q_DELTA:

            if _repeat_count < _MAX_REPEAT:
                best = _last_action
                _repeat_count += 1
            else:
                _repeat_count = 0

        else:
            _repeat_count = 0

    _last_action = best

    return ACTIONS[best]