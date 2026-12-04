"""EVALUATION SIDE — counts with exact numerators/denominators and Wilson 95% intervals. No significance tests."""

from __future__ import annotations

import math


def wilson(k: int, n: int, z: float = 1.959963984540054):
    if n == 0:
        return None
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(max(0.0, centre - half), 4), round(min(1.0, centre + half), 4)]


def prop(k: int, n: int) -> dict:
    return {"numerator": k, "denominator": n, "rate": None if n == 0 else round(k / n, 4), "wilson95": wilson(k, n)}
