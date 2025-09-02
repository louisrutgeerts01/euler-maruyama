# tests/test_solver.py
import numpy as np
import pytest
from numpy.random import default_rng

from em.solver import euler_maruyama_scalar, RunInfo
from em.timegrid import EndPolicy, GridInfo

# --- simple model pieces ------------------------------------------------------

def ou_drift(t: float, x: float, theta: dict[str, float]) -> float:
    # dX = kappa*(mu - X) dt + sigma dW
    return theta["kappa"] * (theta["mu"] - x)

def ou_diffusion(t: float, x: float, theta: dict[str, float]) -> float:
    return theta["sigma"]

# --- basic shape & type invariants -------------------------------------------

def test_shapes_and_types_clip():
    theta = {"kappa": 1.0, "mu": 0.0, "sigma": 0.2}
    rng = default_rng(0)
    tt, X, info = euler_maruyama_scalar(
        x0=1.0, t_start=0.0, t_end=1.0, dt=0.3,
        drift=ou_drift, diffusion=ou_diffusion, theta=theta, rng=rng, policy=EndPolicy.CLIP
    )
    assert tt.ndim == X.ndim == 1
    assert tt.size == X.size == info.grid.N + 1
    assert isinstance(info, RunInfo) and isinstance(info.grid, GridInfo)
    assert info.grid.policy is EndPolicy.CLIP
    assert np.isfinite(X).all()
    # last step clipped
    assert tt[-1] == pytest.approx(1.0)
    assert np.diff(tt)[-1] <= 0.3 + 1e-12

# --- reproducibility ----------------------------------------------------------

def test_reproducibility_same_seed():
    theta = {"kappa": 1.0, "mu": 0.0, "sigma": 0.5}
    r1 = default_rng(123)
    r2 = default_rng(123)
    out1 = euler_maruyama_scalar(0.5, 0.0, 2.0, 0.1, ou_drift, ou_diffusion, theta, r1)
    out2 = euler_maruyama_scalar(0.5, 0.0, 2.0, 0.1, ou_drift, ou_diffusion, theta, r2)
    np.testing.assert_allclose(out1[0], out2[0])  # tt
    np.testing.assert_allclose(out1[1], out2[1])  # X

def test_different_seeds_give_different_paths():
    theta = {"kappa": 0.3, "mu": 0.0, "sigma": 0.7}
    r1 = default_rng(1)
    r2 = default_rng(2)
    _, X1, _ = euler_maruyama_scalar(0.0, 0.0, 1.0, 0.01, ou_drift, ou_diffusion, theta, r1)
    _, X2, _ = euler_maruyama_scalar(0.0, 0.0, 1.0, 0.01, ou_drift, ou_diffusion, theta, r2)
    assert not np.allclose(X1, X2)

# --- policy propagation & grid metadata --------------------------------------

@pytest.mark.parametrize(
    "policy,dt",
    [(EndPolicy.CLIP, 0.3), (EndPolicy.RESCALE, 0.3), (EndPolicy.STRICT, 0.25)],
)
def test_policy_metadata(policy, dt):
    theta = {"kappa": 1.0, "mu": 0.0, "sigma": 0.3}
    rng = default_rng(0)
    tt, X, info = euler_maruyama_scalar(
        1.0, 0.0, 1.0, dt, ou_drift, ou_diffusion, theta, rng, policy=policy
    )
    assert info.grid.policy is policy
    assert info.grid.N == len(tt) - 1
    assert info.grid.last_step == pytest.approx(np.diff(tt)[-1])
    if policy is EndPolicy.RESCALE:
        assert np.allclose(np.diff(tt), np.diff(tt)[0])
        assert info.grid.dt_effective == pytest.approx(1.0 / (len(tt) - 1))
    if policy is EndPolicy.CLIP:
        assert (info.grid.shortened_last is True) == (not np.isclose(np.diff(tt)[-1], info.grid.dt_requested))

# --- input validation ---------------------------------------------------------

def test_invalid_numbers_raise():
    theta = {"kappa": 1.0, "mu": 0.0, "sigma": 0.2}
    with pytest.raises(ValueError):
        euler_maruyama_scalar(0.0, 0.0, 0.0, 0.1, ou_drift, ou_diffusion, theta, default_rng(0))
    with pytest.raises(ValueError):
        euler_maruyama_scalar(0.0, 0.0, 1.0, 0.0, ou_drift, ou_diffusion, theta, default_rng(0))
    with pytest.raises(TypeError):
        euler_maruyama_scalar(0.0, 0.0, 1.0, 0.1, "notcallable", ou_diffusion, theta, default_rng(0))  # type: ignore[arg-type]

# --- abort_on_nan behaviour ---------------------------------------------------
def const_drift(t, x, theta):  # ignores theta
    return 0.0

def const_diff(t, x, theta):   # ignores theta
    return 1.0

def test_abort_on_nan_triggers_runtimeerror():
    def bad_drift(t, x, theta):  # NaN immediately
        return float("nan")
    rng = default_rng(0)
    with pytest.raises(RuntimeError):
        euler_maruyama_scalar(0.0, 0.0, 0.5, 0.1, bad_drift, const_diff, {}, rng, abort_on_nan=True)

def test_abort_on_nan_false_allows_nan_propagation():
    def nan_diff(t, x, theta):   # makes the noise term NaN
        return float("nan")
    rng = default_rng(0)
    tt, X, _ = euler_maruyama_scalar(0.0, 0.0, 0.5, 0.1, const_drift, nan_diff, {}, rng, abort_on_nan=False)
    assert np.isnan(X).any()

# --- basic OU moment sanity (very loose) -------------------------------------

def test_ou_moments_loose_sanity():
    # OU: dX = kappa*(mu - X) dt + sigma dW
    kappa, mu, sigma = 2.0, 1.0, 0.5
    theta = {"kappa": kappa, "mu": mu, "sigma": sigma}
    T = 1.0
    dt = 1e-3
    rng = default_rng(123)
    # simulate many independent paths by re-calling with fresh rngs; average terminal value
    M = 400
    xs = []
    for seed in range(M):
        tt, X, _ = euler_maruyama_scalar(0.0, 0.0, T, dt, ou_drift, ou_diffusion, theta, default_rng(seed))
        xs.append(X[-1])
    xs = np.asarray(xs)
    # theoretical mean and variance at time T (for OU)
    mean_theory = mu + (0.0 - mu) * np.exp(-kappa * T)
    var_theory = (sigma**2) * (1 - np.exp(-2*kappa*T)) / (2*kappa)
    # loose checks (Monte Carlo error)
    assert xs.mean() == pytest.approx(mean_theory, rel=0.1, abs=0.1)
    assert xs.var(ddof=1) == pytest.approx(var_theory, rel=0.3, abs=0.05)