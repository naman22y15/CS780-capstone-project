"""
Submission template.

Edit `policy()` to generate actions from an observation.
The evaluator will import this file and call `policy(obs, rng)`.

Action space (strings): 'L45', 'L22', 'FW', 'R22', 'R45'
Observation: numpy array shape (18,), values are 0/1.
"""

from typing import Sequence
import numpy as np
import os

ACTIONS: Sequence[str] = ("L45", "L22", "FW", "R22", "R45")

# globals to persist across calls
_q_table = None
_last_action = None
_repeat_count = 0

_MAX_REPEAT = 2
_CLOSE_Q_DELTA = 0.05


def policy(obs: np.ndarray, rng: np.random.Generator) -> str:
    """Return one action for the current observation."""

    global _q_table, _last_action, _repeat_count

    # load q_table only once
    if _q_table is None:
        here = os.path.dirname(__file__)
        qpath = os.path.join(here, "q_table_ep1000.npy")
        _q_table = np.load(qpath, allow_pickle=True).item()

    state = tuple(obs)

    if state in _q_table:
        q = _q_table[state]
    else:
        q = np.zeros(len(ACTIONS))

    best = int(np.argmax(q))

    # action smoothing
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