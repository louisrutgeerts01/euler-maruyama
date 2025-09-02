# app.py
import math
import io
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from numpy.random import default_rng
from em.solver import euler_maruyama_scalar, RunInfo
from em.timegrid import EndPolicy
from typing import Callable, Mapping

# --- drift/diffusion presets -------------------------------------------------
Params = Mapping[str, float]

def ou_drift(t: float, x: float, θ: Params) -> float:
    return θ["kappa"] * (θ["mu"] - x)

def ou_diff(t: float, x: float, θ: Params) -> float:
    return θ["sigma"]

def lin_drift(t: float, x: float, θ: Params) -> float:
    # dX = (a + b*x) dt + sigma dW
    return θ["a"] + θ["b"] * x

def const_diff(t: float, x: float, θ: Params) -> float:
    return θ["sigma"]

DRIFTS = {
    "Ornstein–Uhlenbeck: kappa*(mu - x)": (ou_drift, ["kappa", "mu", "sigma"]),
    "Linear: a + b*x": (lin_drift, ["a", "b", "sigma"]),
}
DIFFS = {
    "Use model’s default": None,               # paired with the drift choice
    "Constant: sigma": (const_diff, ["sigma"]),
}

# --- sidebar controls --------------------------------------------------------
st.set_page_config(page_title="Euler–Maruyama (1-D)", layout="wide")
st.title("Euler–Maruyama Simulator (1-D)")

with st.sidebar:
    st.header("Time & step")
    t_start = st.number_input("t_start", value=0.0, step=0.1, format="%.6f")
    t_end   = st.number_input("t_end", value=1.0, step=0.1, format="%.6f", min_value=t_start + 1e-12)
    dt      = st.number_input("dt", value=0.01, step=0.01, format="%.6f", min_value=1e-12)

    policy = st.selectbox("End policy", options=list(EndPolicy), index=0, format_func=lambda p: p.value)

    st.header("Initial condition & runs")
    x0 = st.number_input("x0", value=0.0, step=0.1)
    n_paths = st.number_input("Number of paths", value=1, min_value=1, max_value=500)
    seed = st.number_input("Seed (int)", value=42, step=1)
    abort_on_nan = st.checkbox("Abort on NaN/Inf", value=True)

    st.header("Model")
    drift_label = st.selectbox("Drift f(t,x,θ)", options=list(DRIFTS.keys()))
    drift_fn, drift_keys = DRIFTS[drift_label]

    diff_choice = st.selectbox("Diffusion g(t,x,θ)", options=list(DIFFS.keys()))
    if DIFFS[diff_choice] is None:
        # pair model’s default diffusion with drift preset
        if drift_label.startswith("Ornstein"):
            diff_fn, diff_keys = ou_diff, ["sigma"]
        else:
            diff_fn, diff_keys = const_diff, ["sigma"]
    else:
        diff_fn, diff_keys = DIFFS[diff_choice]

    st.subheader("Parameters θ")
    theta = {}
    # sensible defaults
    defaults = {"kappa": 1.0, "mu": 0.0, "sigma": 0.3, "a": 0.0, "b": -0.5}
    for k in sorted(set(drift_keys + diff_keys)):
        theta[k] = st.number_input(k, value=float(defaults.get(k, 0.1)), step=0.1)

run = st.button("Run simulation", type="primary")

# --- simulate ----------------------------------------------------------------
if run:
    try:
        rng_master = default_rng(int(seed))
        paths = []
        infos: list[RunInfo] = []
        for i in range(n_paths):
            # spawn independent streams
            rng = np.random.default_rng(rng_master.integers(0, 2**32 - 1))
            tt, X, info = euler_maruyama_scalar(
                x0=x0,
                t_start=t_start,
                t_end=t_end,
                dt=dt,
                drift=drift_fn,
                diffusion=diff_fn,
                theta=theta,
                rng=rng,
                abort_on_nan=abort_on_nan,
                policy=policy,
            )
            paths.append(X)
            infos.append(info)

        paths = np.vstack(paths)  # (n_paths, m)

        # --- plot
        fig, ax = plt.subplots(figsize=(8, 4))
        for i in range(n_paths):
            ax.plot(tt, paths[i], alpha=0.8 if n_paths <= 10 else 0.5, linewidth=1.6)
        ax.set_xlabel("t")
        ax.set_ylabel("X(t)")
        ax.set_title(f"{drift_label} — policy={policy.value}, dt={dt:g}")
        ax.grid(True, linewidth=0.6)
        st.pyplot(fig, clear_figure=True)

        # --- grid info & stats
        with st.expander("Run metadata", expanded=False):
            gi = infos[0].grid
            st.write(
                {
                    "policy": gi.policy.value,
                    "N (steps)": gi.N,
                    "dt_requested": gi.dt_requested,
                    "dt_effective": gi.dt_effective,
                    "last_step": gi.last_step,
                    "shortened_last": gi.shortened_last,
                    "rescaled": gi.rescaled,
                }
            )
            st.write({"paths": int(n_paths), "grid_points": int(gi.N + 1)})

        # --- download CSV
        csv = io.StringIO()
        header = ["t"] + [f"X_path{i+1}" for i in range(n_paths)]
        csv.write(",".join(header) + "\n")
        for j in range(tt.size):
            row = [f"{tt[j]:.12g}"] + [f"{paths[i, j]:.12g}" for i in range(n_paths)]
            csv.write(",".join(row) + "\n")
        st.download_button(
            "Download CSV",
            data=csv.getvalue().encode("utf-8"),
            file_name="em_paths.csv",
            mime="text/csv",
        )

    except Exception as e:
        st.error(f"Error: {e}")
else:
    st.info("Adjust parameters in the sidebar and click **Run simulation**.")