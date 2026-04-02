"""
Publication-quality figures for the LSM convergence experiments.

Each function accepts the dict returned by the corresponding function in
convergence.py and returns a matplotlib Figure.  No data is computed here —
computation lives entirely in convergence.py.

Styling: seaborn "whitegrid" theme throughout, consistent colour palette,
axis labels suitable for inclusion in a report or notebook.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns

# Shared palette — same order used across all plots.
_PALETTE = sns.color_palette("tab10")
_COLOR_LSM = _PALETTE[0]       # blue   — main LSM estimate
_COLOR_CN  = _PALETTE[1]       # orange — CN benchmark
_COLOR_ANTI = _PALETTE[2]      # green  — antithetic
_COLOR_CV   = _PALETTE[3]      # red    — control variate
_COLOR_REF  = "grey"           # dashed reference slope

sns.set_theme(style="whitegrid", font_scale=1.15)


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------

def _ref_slope_line(ax, xs, anchor_y, label=r"$1/\sqrt{n}$ slope"):
    """
    Draw a dashed reference line with slope -0.5 on a log-log axis, anchored
    so that its left end passes through (xs[0], anchor_y).
    """
    xs = np.asarray(xs, dtype=float)
    ys = anchor_y * np.sqrt(xs[0] / xs)
    ax.plot(xs, ys, ls="--", color=_COLOR_REF, lw=1.4, label=label, zorder=1)


# ---------------------------------------------------------------------------
# Plot 1: Convergence vs number of paths
# ---------------------------------------------------------------------------

def plot_convergence_vs_paths(results: dict) -> plt.Figure:
    """
    Two-panel figure for the experiment_1 results.

    Top panel  : mean LSM price ± 2σ band, CN benchmark.
    Bottom panel: log-log empirical std vs n_paths with 1/sqrt(n) reference.

    Parameters
    ----------
    results : dict
        Output of convergence.convergence_vs_paths().

    Returns
    -------
    fig : matplotlib Figure
    """
    ns = results["path_counts"]
    mean_p = results["mean_prices"]
    std_p = results["std_prices"]
    bench = results["benchmark_price"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 2]}
    )
    fig.suptitle("LSM Convergence vs Number of Paths", fontsize=14, fontweight="bold")

    # --- Top: price vs paths ---
    ax_top.plot(ns, mean_p, color=_COLOR_LSM, lw=2, marker="o", ms=5,
                label="LSM mean price")
    ax_top.fill_between(ns, mean_p - 2 * std_p, mean_p + 2 * std_p,
                         alpha=0.25, color=_COLOR_LSM, label=r"$\pm 2\sigma$ band")
    ax_top.axhline(bench, ls="--", color=_COLOR_CN, lw=1.8,
                   label=f"CN benchmark ({bench:.4f})")
    ax_top.set_xscale("log")
    ax_top.set_xlabel("Number of paths")
    ax_top.set_ylabel("Option price")
    ax_top.legend(loc="upper right", fontsize=10)
    ax_top.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}"
    ))

    # --- Bottom: log-log std ---
    ax_bot.plot(ns, std_p, color=_COLOR_LSM, lw=2, marker="o", ms=5,
                label="Empirical std")
    _ref_slope_line(ax_bot, ns, anchor_y=std_p[0])
    ax_bot.set_xscale("log")
    ax_bot.set_yscale("log")
    ax_bot.set_xlabel("Number of paths")
    ax_bot.set_ylabel("Std of price estimate")
    ax_bot.legend(loc="upper right", fontsize=10)
    ax_bot.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}"
    ))

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 2: Convergence vs number of time steps
# ---------------------------------------------------------------------------

def plot_convergence_vs_timesteps(results: dict) -> plt.Figure:
    """
    Single-panel figure for the experiment_2 results.

    Shows mean LSM price ± 2σ band and CN benchmark vs n_steps.  The price
    typically stabilises quickly, demonstrating that LSM with log-Euler GBM
    is relatively insensitive to time-step size.

    Parameters
    ----------
    results : dict
        Output of convergence.convergence_vs_timesteps().

    Returns
    -------
    fig : matplotlib Figure
    """
    ns = results["step_counts"]
    mean_p = results["mean_prices"]
    std_p = results["std_prices"]
    bench = results["benchmark_price"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("LSM Convergence vs Number of Time Steps",
                 fontsize=14, fontweight="bold")

    ax.plot(ns, mean_p, color=_COLOR_LSM, lw=2, marker="o", ms=5,
            label="LSM mean price")
    ax.fill_between(ns, mean_p - 2 * std_p, mean_p + 2 * std_p,
                    alpha=0.25, color=_COLOR_LSM, label=r"$\pm 2\sigma$ band")
    ax.axhline(bench, ls="--", color=_COLOR_CN, lw=1.8,
               label=f"CN benchmark ({bench:.4f})")
    ax.set_xlabel("Number of time steps")
    ax.set_ylabel("Option price")
    ax.legend(loc="lower right", fontsize=10)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 3: Convergence vs polynomial degree
# ---------------------------------------------------------------------------

def plot_convergence_vs_degree(results: dict) -> plt.Figure:
    """
    Two-panel figure for the experiment_3 results.

    Top panel   : mean LSM price ± 2σ band, CN benchmark vs degree.
    Bottom panel: mean LSM-reported SE vs degree.

    Parameters
    ----------
    results : dict
        Output of convergence.convergence_vs_degree().

    Returns
    -------
    fig : matplotlib Figure
    """
    degs = results["degrees"]
    mean_p = results["mean_prices"]
    std_p = results["std_prices"]
    mean_se = results["mean_se"]
    bench = results["benchmark_price"]

    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8, 7), gridspec_kw={"height_ratios": [3, 2]}
    )
    fig.suptitle("LSM Convergence vs Polynomial Degree",
                 fontsize=14, fontweight="bold")

    # --- Top: price vs degree ---
    ax_top.plot(degs, mean_p, color=_COLOR_LSM, lw=2, marker="o", ms=6,
                label="LSM mean price")
    ax_top.fill_between(degs, mean_p - 2 * std_p, mean_p + 2 * std_p,
                         alpha=0.25, color=_COLOR_LSM, label=r"$\pm 2\sigma$ band")
    ax_top.axhline(bench, ls="--", color=_COLOR_CN, lw=1.8,
                   label=f"CN benchmark ({bench:.4f})")
    ax_top.set_xlabel("Polynomial degree")
    ax_top.set_ylabel("Option price")
    ax_top.set_xticks(degs)
    ax_top.legend(loc="upper right", fontsize=10)

    # --- Bottom: mean SE vs degree ---
    ax_bot.plot(degs, mean_se, color=_PALETTE[4], lw=2, marker="s", ms=6,
                label="Mean LSM-reported SE")
    ax_bot.set_xlabel("Polynomial degree")
    ax_bot.set_ylabel("Mean SE")
    ax_bot.set_xticks(degs)
    ax_bot.legend(loc="upper right", fontsize=10)

    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Plot 4: Variance reduction comparison
# ---------------------------------------------------------------------------

def plot_variance_reduction_comparison(results: dict) -> plt.Figure:
    """
    Log-log plot of empirical standard deviation vs n_paths for three
    estimators: plain LSM, antithetic variates, and the European-put control
    variate.

    A 1/sqrt(n) reference line (anchored to the plain curve at the smallest
    path count) is drawn to confirm the expected Monte Carlo convergence rate.
    All three curves should be parallel to this reference; vertical offsets
    encode the variance reduction factor.

    Parameters
    ----------
    results : dict
        Output of convergence.convergence_vs_paths_with_vr().

    Returns
    -------
    fig : matplotlib Figure
    """
    ns = results["path_counts"]
    std_plain = results["std_plain"]
    std_anti  = results["std_antithetic"]
    std_cv    = results["std_cv"]
    bench = results["benchmark_price"]

    fig, ax = plt.subplots(figsize=(8, 5))
    fig.suptitle("Variance Reduction: Empirical Std vs Number of Paths",
                 fontsize=14, fontweight="bold")

    ax.plot(ns, std_plain, color=_COLOR_LSM,  lw=2, marker="o", ms=5,
            label="Plain LSM")
    ax.plot(ns, std_anti,  color=_COLOR_ANTI, lw=2, marker="s", ms=5,
            label="Antithetic variates")
    ax.plot(ns, std_cv,    color=_COLOR_CV,   lw=2, marker="^", ms=6,
            label="Control variate (BS Euro put)")
    _ref_slope_line(ax, ns, anchor_y=std_plain[0])

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Number of paths")
    ax.set_ylabel("Empirical std of price estimate")
    ax.xaxis.set_major_formatter(ticker.FuncFormatter(
        lambda x, _: f"{int(x):,}"
    ))
    ax.legend(fontsize=10)

    # Annotate benchmark price in the corner
    ax.text(0.02, 0.05, f"CN benchmark: {bench:.4f}",
            transform=ax.transAxes, fontsize=9, color="dimgrey",
            va="bottom")

    fig.tight_layout()
    return fig
