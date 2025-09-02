# src/timegrid.py
from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import math
import numpy as np
from numpy.typing import NDArray
import warnings

ArrayF = NDArray[np.floating]

class EndPolicy(str, Enum):
    CLIP    = "clip"     # fixed dt; shorten last step to hit t_end
    RESCALE = "rescale"  # uniform steps; adjust dt slightly to hit t_end
    STRICT  = "strict"   # require (t_end - t_start) ≈ N*dt

@dataclass(frozen=True)
class GridInfo:
    policy: EndPolicy
    N: int                 # number of steps (len(tt)-1)
    dt_requested: float
    dt_effective: float    # for RESCALE: T/N; for CLIP/STRICT: = dt_requested
    last_step: float       # last step size
    shortened_last: bool   # True if CLIP shortened final step
    rescaled: bool         # True if RESCALE changed dt

def build_time_grid(
    t_start: float,
    t_end: float,
    dt: float,
    policy: EndPolicy = EndPolicy.CLIP,
    *,
    tol: float = 1e-12,
    warn_threshold: float = 1e-6,   # relative threshold for RESCALE warnings
) -> tuple[ArrayF, ArrayF, int, GridInfo]:
    """Return (tt, steps, m, GridInfo)."""
    if not (isinstance(t_start, (int, float)) and isinstance(t_end, (int, float)) and isinstance(dt, (int, float))):
        raise TypeError("t_start, t_end, dt must be real numbers")
    if not (math.isfinite(t_start) and math.isfinite(t_end) and math.isfinite(dt)):
        raise TypeError("t_start, t_end, dt must be finite")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if t_start < 0:
        raise ValueError("t_end must > 0")
    if t_end <= t_start:
        raise ValueError("t_end must be strictly larger than t_start")

    span = t_end - t_start
    N_real = span / dt
    shortened_last = False
    rescaled = False
    dt_eff = dt

    if policy is EndPolicy.STRICT:
        N = int(round(N_real))
        if not math.isclose(N_real, N, rel_tol=0.0, abs_tol=tol):
            raise ValueError(f"(t_end - t_start)={span} not a multiple of dt={dt} (tol={tol})")
        tt = np.linspace(t_start, t_end, N + 1, dtype=float)

    elif policy is EndPolicy.RESCALE:
        N = max(1, int(round(N_real)))
        dt_eff = span / N
        tt = np.linspace(t_start, t_end, N + 1, dtype=float)
        # warn if effective step deviates
        rel = abs(dt_eff - dt) / max(dt, 1.0)
        if rel > warn_threshold:
            warnings.warn(f"RESCALE: adjusted dt from {dt} to {dt_eff} (N={N})", RuntimeWarning)
        rescaled = abs(dt_eff - dt) > 0

    elif policy is EndPolicy.CLIP:  # CLIP
        N = int(math.floor(N_real))
        tt = t_start + dt * np.arange(N + 1, dtype=float)
        if tt.size == 0 or tt[-1] < t_end - tol:
            tt = np.append(tt, t_end)
            shortened_last = True
        elif not math.isclose(tt[-1], t_end, rel_tol=0.0, abs_tol=tol):
            tt = np.append(tt, t_end)
            shortened_last = True
    else:
         raise ValueError(f"Unknown policy: {policy}")   # <— add

    steps = np.diff(tt)
    if np.any(steps <= 0):
        raise RuntimeError("Non-positive step encountered; check dt/policy")

    # warn for CLIP if shortened
    if policy is EndPolicy.CLIP and shortened_last:
        warnings.warn(f"CLIP: shortened final step to {steps[-1]} (requested dt={dt})", RuntimeWarning)

    m = tt.size
    info = GridInfo(
        policy=policy,
        N=m - 1,
        dt_requested=dt,
        dt_effective=dt_eff if policy is EndPolicy.RESCALE else dt,
        last_step=float(steps[-1]),
        shortened_last=shortened_last,
        rescaled=rescaled,
    )
    return tt, steps, m, info















