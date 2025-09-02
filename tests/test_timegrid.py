import numpy as np
import pytest

from em.timegrid import build_time_grid, EndPolicy, GridInfo

# ----------- CLIP policy -----------

def test_clip_simple():
    tt, steps, m, info = build_time_grid(0.0, 17.0, 2.0, policy=EndPolicy.CLIP)
    assert tt[0] == 0.0
    assert np.isclose(tt[-1], 17.0)
    np.testing.assert_allclose(tt, np.array([0,2,4,6,8,10,12,14,16,17], dtype=float))
    np.testing.assert_allclose(steps, np.array([2,2,2,2,2,2,2,2,1], dtype=float))
    assert m == tt.size == steps.size + 1
    assert info.policy is EndPolicy.CLIP
    assert info.N == m - 1
    assert info.shortened_last is True
    assert np.isclose(info.last_step, 1.0)

@pytest.mark.parametrize("T,dt", [(1.0,0.3), (1.0,0.25), (2.3,0.7)])
def test_clip_last_step_nonnegative_and_leq_dt(T, dt):
    tt, steps, _, info = build_time_grid(0.0, T, dt, policy=EndPolicy.CLIP)
    assert np.all(steps > 0)
    if steps.size > 1:
        assert np.allclose(steps[:-1], dt)
    assert steps[-1] <= dt + 1e-12
    assert np.isclose(tt[-1], T)
    assert info.policy is EndPolicy.CLIP
    assert info.N == len(tt) - 1
    assert (info.shortened_last is True) == (not np.isclose(steps[-1], dt))

# ----------- RESCALE policy -----------

@pytest.mark.parametrize("T,dt", [(1.0,0.3), (17.0,2.0), (2.3,0.7)])
def test_rescale_uniform_steps_hits_endpoint(T, dt):
    tt, steps, m, info = build_time_grid(0.0, T, dt, policy=EndPolicy.RESCALE)
    assert np.allclose(steps, steps[0])
    assert np.isclose(tt[0], 0.0)
    assert np.isclose(tt[-1], T)
    assert m == tt.size == steps.size + 1
    assert info.policy is EndPolicy.RESCALE
    assert info.N == m - 1
    # dt_effective == T/N
    assert np.isclose(info.dt_effective, T / (m - 1))

def test_rescale_step_count_rounds_reasonably():
    tt, steps, m, info = build_time_grid(0.0, 1.0, 0.3, policy=EndPolicy.RESCALE)
    N = m - 1
    assert N in (3, 4)
    assert np.allclose(steps, steps[0])
    assert info.policy is EndPolicy.RESCALE
    assert info.N == N

# ----------- STRICT policy -----------

def test_strict_exact_multiple():
    tt, steps, m, info = build_time_grid(0.0, 1.0, 0.25, policy=EndPolicy.STRICT)
    assert np.isclose(tt[-1], 1.0)
    np.testing.assert_allclose(tt, np.array([0.00,0.25,0.50,0.75,1.00]))
    np.testing.assert_allclose(steps, np.array([0.25,0.25,0.25,0.25]))
    assert m == 5
    assert info.policy is EndPolicy.STRICT
    assert info.N == m - 1
    assert info.shortened_last is False
    assert np.isclose(info.dt_effective, 0.25)

def test_strict_raises_on_non_multiple():
    with pytest.raises(ValueError):
        build_time_grid(0.0, 1.0, 0.3, policy=EndPolicy.STRICT)

# ----------- Validation & invariants -----------

@pytest.mark.parametrize("t_start,t_end,dt", [
    (-1.0, 1.0, 0.1),
    (0.0, -1.0, 0.1),
    (0.0, 1.0, 0.0),
])
def test_invalid_inputs_raise(t_start, t_end, dt):
    with pytest.raises((TypeError, ValueError)):
        build_time_grid(t_start, t_end, dt)

def test_steps_positive_and_match_diffs():
    tt, steps, _, _ = build_time_grid(0.0, 1.0, 0.3, policy=EndPolicy.CLIP)
    np.testing.assert_allclose(steps, np.diff(tt))
    assert np.all(steps > 0)

def test_size_is_len_tt():
    tt, steps, m, info = build_time_grid(0.0, 2.0, 0.5, policy=EndPolicy.CLIP)
    assert m == len(tt)
    assert len(steps) == m - 1
    assert info.N == m - 1

# --- More edge cases & invariants ---

def test_clip_exact_multiple_no_duplicate_endpoint():
    tt, steps, m, info = build_time_grid(0.0, 1.0, 0.25, policy=EndPolicy.CLIP)
    np.testing.assert_allclose(tt, np.array([0.00,0.25,0.50,0.75,1.00]))
    np.testing.assert_allclose(steps, np.array([0.25,0.25,0.25,0.25]))
    assert m == 5
    assert info.shortened_last is False

def test_clip_dt_larger_than_span():
    tt, steps, m, info = build_time_grid(0.0, 0.7, 2.0, policy=EndPolicy.CLIP)
    np.testing.assert_allclose(tt, np.array([0.0, 0.7]))
    np.testing.assert_allclose(steps, np.array([0.7]))
    assert m == 2
    assert info.shortened_last is True
    assert np.isclose(info.last_step, 0.7)

def test_clip_nonzero_t_start():
    tt, steps, m, _ = build_time_grid(2.0, 6.5, 2.0, policy=EndPolicy.CLIP)
    np.testing.assert_allclose(tt, np.array([2.0, 4.0, 6.0, 6.5]))
    np.testing.assert_allclose(steps, np.array([2.0, 2.0, 0.5]))
    assert m == 4

def test_clip_dtype_and_monotonicity():
    tt, steps, _, _ = build_time_grid(0.0, 3.1, 0.7, policy=EndPolicy.CLIP)
    assert tt.dtype.kind == "f" and steps.dtype.kind == "f"
    assert np.all(np.diff(tt) > 0)
    np.testing.assert_allclose(steps, np.diff(tt))

@pytest.mark.parametrize("T,dt", [(1.0,0.3), (10.0,3.0), (2.5,0.8)])
def test_rescale_rounds_to_uniform_length(T, dt):
    tt, steps, m, info = build_time_grid(0.0, T, dt, policy=EndPolicy.RESCALE)
    N = m - 1
    assert np.allclose(steps, steps[0])
    assert N == int(round(T/dt))
    assert info.N == N
    assert np.isclose(info.dt_effective, T / N)

def test_strict_tolerance_passes_small_eps():
    tt, steps, _, _ = build_time_grid(0.0, 1.0 - 1e-13, 0.25, policy=EndPolicy.STRICT)
    assert np.isclose(tt[-1], 1.0 - 1e-13)

def test_strict_tolerance_fails_beyond_tol():
    with pytest.raises(ValueError):
        build_time_grid(0.0, 1.0 - 2e-12, 0.25, policy=EndPolicy.STRICT)

def test_invalid_policy_value_error():
    with pytest.raises(ValueError):
        # type: ignore[arg-type]
        build_time_grid(0.0, 1.0, 0.1, policy="unknown")  # not an EndPolicy

def test_strict_nonzero_start_multiple_ok():
    tt, steps, m, info = build_time_grid(2.0, 5.0, 0.5, policy=EndPolicy.STRICT)
    assert m == 7
    np.testing.assert_allclose(steps, 0.5)
    assert info.N == 6

def test_clip_handles_tiny_tol_and_endpoint_append():
    tt, steps, _, info = build_time_grid(0.0, 1.0, 0.33, policy=EndPolicy.CLIP)
    assert np.isclose(tt[-1], 1.0)
    assert steps[-1] <= 0.33 + 1e-12
    assert info.shortened_last == (not np.isclose(steps[-1], 0.33))

@pytest.mark.parametrize("t_start,t_end,dt", [
    (0.0, 0.0, 0.1),
    (1.0, 1.0, 0.1),
])
def test_zero_span_invalid(t_start, t_end, dt):
    with pytest.raises(ValueError):
        build_time_grid(t_start, t_end, dt)