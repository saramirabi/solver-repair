"""LIVE SIDE — question-selection baselines with the same budget k and the same eligible parameters.
(The historical Claude turn-level policy is not a selector; it is read from the frozen Task 6 file on the evaluation side.)"""

from __future__ import annotations

import random

from live_sensitivity import eligible

RANDOM_SEEDS = tuple(range(2027, 2037))


def _order(b):
    return sorted(eligible(b), key=lambda p: (p.msg if p.msg is not None else 10**9, p.pid))


def first_k(b, k):
    return [p.pid for p in _order(b)[:k]]


def last_k(b, k):
    return [p.pid for p in _order(b)[::-1][:k]]


def random_k(b, k, seed, salt=""):
    pids = [p.pid for p in _order(b)]
    rng = random.Random(f"{seed}|{salt}")
    return rng.sample(pids, min(k, len(pids)))


def confirm_all(b):
    return [p.pid for p in _order(b)]
