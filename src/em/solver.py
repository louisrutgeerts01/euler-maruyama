# src/solver.py
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Mapping
import math
import numpy as np
from numpy.typing import NDArray
from numpy.random import Generator
from .timegrid import build_time_grid, EndPolicy, GridInfo

Params     = Mapping[str, float]
ScalarFunc = Callable[[float, float, Params], float]  # f(t, x, θ) -> float
ArrayF     = NDArray[np.floating]

@dataclass(frozen=True)
class RunInfo:
    grid: GridInfo
    seed: int | None = None

def euler_maruyama_scalar(
    x0: float,
    t_start: float,
    t_end: float,
    dt: float,
    drift: ScalarFunc,
    diffusion: ScalarFunc,
    theta: Params,
    rng: Generator,
    *,
    abort_on_nan: bool = True,
    policy: EndPolicy = EndPolicy.CLIP,
) -> tuple[ArrayF, ArrayF, RunInfo]:
    """
    Returns:
        tt:  (m,) time grid
        X:   (m,) simulated path
        info: RunInfo with grid metadata (policy, N, last_step, etc.)
    """
    for name, v in (("t_start", t_start), ("t_end", t_end), ("dt", dt)):
        if not isinstance(v, (int, float)) or not math.isfinite(v):
            raise TypeError(f"{name} must be a finite real number")
    if dt <= 0:
        raise ValueError("dt must be > 0")
    if t_end <= t_start:
        raise ValueError("t_end must be strictly larger than t_start")
    if not callable(drift) or not callable(diffusion):
        raise TypeError("drift and diffusion must be callables")

    tt, steps, m, grid_info = build_time_grid(t_start, t_end, dt, policy=policy)

    X: ArrayF = np.empty(m, dtype=float)
    X[0] = float(x0)

    for n in range(m - 1):
        t = tt[n]
        h = steps[n]
        mu  = drift(t, X[n], theta)
        sig = diffusion(t, X[n], theta)
        dW  = rng.normal() * math.sqrt(h)
        X[n + 1] = X[n] + mu * h + sig * dW

        if abort_on_nan and (not math.isfinite(mu) or not math.isfinite(sig) or not math.isfinite(X[n + 1])):
            raise RuntimeError(
                f"Non-finite at step {n+1}: t={t:.6g}, h={h:.3g}, X={X[n]:.6g}, mu={mu:.6g}, sig={sig:.6g}"
            )

    info = RunInfo(grid=grid_info, seed=None)
    return tt, X, info