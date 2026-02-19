"""
Historical Decomposition for Chapter 3 -- VAR(10).

Two-panel figure:
  (a) Full HD -- shows BTC own-shock dominance
  (b) External contributions only -- shows Google Trends as main external driver
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
from statsmodels.tsa.api import VAR

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")
os.environ.setdefault("XDG_CACHE_HOME", "/tmp")
warnings.filterwarnings("ignore")

# ── 1. Data Preparation ─────────────────────────────────────────────────

DATA_PATH = Path(__file__).parent / "data2014-11-3.csv"
df = pd.read_csv(DATA_PATH)
df["date"] = pd.to_datetime(df["date"])

VARIABLES = {
    "btc": "BTC", "tv": "TV", "hr": "HR", "gg": "GG",
    "gold": "GOLD", "euro": "EURO", "vix": "VIX",
}
POLICY_COLS = ["c1", "c2", "c3", "el", "paypal"]
available_policy_cols = [c for c in POLICY_COLS if c in df.columns]

df_selected = df[["date"] + list(VARIABLES.keys())].rename(columns=VARIABLES)

# Use dataset dummies if present; otherwise recreate from policy dates
if len(available_policy_cols) == len(POLICY_COLS):
    df_selected = df_selected.join(df[available_policy_cols])
    exog_cols = available_policy_cols
else:
    policy_dates = {
        "C1": "2017-09-04", "C2": "2019-11-06", "C3": "2021-05-21",
        "EL": "2021-06-09", "PayPal": "2020-10-01",
    }
    for policy, date_str in policy_dates.items():
        df_selected[policy] = (df_selected["date"] >= pd.to_datetime(date_str)).astype(int)
    exog_cols = list(policy_dates.keys())

df_selected = df_selected.set_index("date")
endogenous_cols = list(VARIABLES.values())
transformed_cols = [f"dln_{col}" for col in endogenous_cols]

# Log-difference transformation
df_transformed = pd.DataFrame(index=df_selected.index)
for col in endogenous_cols:
    df_transformed[f"dln_{col}"] = np.log(df_selected[col].replace(0, 1e-9)).diff()
df_transformed = df_transformed.join(df_selected[exog_cols])
df_final = df_transformed.dropna()

endog_data = df_final[transformed_cols]
exog_data = df_final[exog_cols]

# ── 2. Fit VAR(10) ──────────────────────────────────────────────────────

LAG_ORDER = 10
model = VAR(endog_data, exog=exog_data)
var_results = model.fit(LAG_ORDER)
print(f"VAR({LAG_ORDER}) fitted: nobs={var_results.nobs}, k={var_results.neqs}")

# Residual whiteness check
port = var_results.test_whiteness(nlags=20, adjusted=False)
print(f"Portmanteau test (nlags=20): stat={port.test_statistic:.2f}, p={port.pvalue:.4f}")


# ── 3. Historical Decomposition ─────────────────────────────────────────

def compute_historical_decomposition(var_results):
    """Compute structural historical decomposition via Cholesky factorisation."""
    nobs = var_results.nobs
    k = var_results.neqs

    # Moving-average representation and Cholesky factor of error covariance
    ma_coefs = var_results.ma_rep(maxn=nobs)
    sigma_u = np.asarray(var_results.sigma_u)
    P = np.linalg.cholesky(sigma_u)
    P_inv = np.linalg.inv(P)

    # Orthogonalised MA coefficients and structural shocks
    orth_ma = np.einsum("sij,jk->sik", ma_coefs, P)
    resids = var_results.resid.values
    structural_shocks = (P_inv @ resids.T).T

    # Convolve each shock with MA weights to get per-variable contributions
    contributions = np.zeros((nobs, k, k))
    for i in range(k):
        for j in range(k):
            full_conv = np.convolve(orth_ma[:nobs, i, j],
                                    structural_shocks[:, j])
            contributions[:, i, j] = full_conv[:nobs]

    actual = var_results.model.endog[var_results.k_ar:]
    total_shocks = contributions.sum(axis=2)
    base = actual - total_shocks

    return contributions, base


# ── 4. Two-Panel Figure ─────────────────────────────────────────────────

def plot_thesis_hd(var_results, target_var: str = "dln_BTC",
                   resample_freq: str = "W",
                   save_path: Path | None = None):
    """Generate the two-panel historical decomposition figure."""
    names = var_results.names
    target_idx = names.index(target_var)

    name_map = {
        "dln_BTC": "BTC (own shock)",
        "dln_TV": "Trading volume",
        "dln_HR": "Hash rate",
        "dln_GG": "Google Trends",
        "dln_GOLD": "Gold",
        "dln_EURO": "Euro/USD",
        "dln_VIX": "VIX",
    }

    contributions, base = compute_historical_decomposition(var_results)
    target_contrib = contributions[:, target_idx, :]
    dates = var_results.resid.index

    df_contrib = pd.DataFrame(target_contrib, index=dates,
                              columns=[name_map.get(n, n) for n in names])

    actual = var_results.model.endog[var_results.k_ar:, target_idx]
    sr_actual = pd.Series(actual, index=dates)

    # Resample to weekly for visual clarity
    df_weekly = df_contrib.resample(resample_freq).sum()
    sr_actual_w = sr_actual.resample(resample_freq).sum()

    # Colour palette -- BTC orange first, then muted academic tones
    colors_all = ["#E8912D", "#7F8C8D", "#2EAD6B", "#2F7EBD",
                  "#D4A829", "#7D3C98", "#C0392B"]
    ext_cols = [c for c in df_weekly.columns if c != "BTC (own shock)"]
    colors_ext = colors_all[1:]

    policy_events = [
        ("2017-09-04", "C1"), ("2019-11-06", "C2"),
        ("2020-10-01", "PayPal"), ("2021-05-21", "C3"),
        ("2021-06-09", "EL"),
    ]

    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman"],
        "font.size": 11,
        "figure.dpi": 300,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10),
                                    gridspec_kw={"height_ratios": [1, 1],
                                                 "hspace": 0.30})

    def stacked_bars(ax, df, colors):
        """Draw positive/negative stacked bar chart."""
        bottom_pos = np.zeros(len(df))
        bottom_neg = np.zeros(len(df))
        for i, col in enumerate(df.columns):
            vals = df[col].values
            pos = np.where(vals > 0, vals, 0)
            neg = np.where(vals <= 0, vals, 0)
            ax.bar(df.index, pos, bottom=bottom_pos, width=5,
                   color=colors[i], label=col, edgecolor="none", alpha=0.85)
            ax.bar(df.index, neg, bottom=bottom_neg, width=5,
                   color=colors[i], edgecolor="none", alpha=0.85)
            bottom_pos += pos
            bottom_neg += neg

    def add_policy_lines(ax):
        ymin, ymax = ax.get_ylim()
        for date_str, label in policy_events:
            d = pd.to_datetime(date_str)
            ax.axvline(d, color="#CC3333", ls="--", lw=0.6, alpha=0.4)
            ax.text(d, ymax * 0.90, f" {label}", fontsize=7,
                    color="#CC3333", rotation=90, va="top", ha="left")

    def format_axis(ax):
        ax.axhline(0, color="black", lw=0.6)
        ax.xaxis.set_major_locator(mdates.YearLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
        ax.grid(True, axis="y", ls=":", alpha=0.25)
        ax.set_ylabel(r"Contribution to $\Delta \ln$ BTC", fontsize=11)

    # Panel (a): Full historical decomposition
    stacked_bars(ax1, df_weekly, colors_all)
    ax1.plot(sr_actual_w.index, sr_actual_w.values,
             color="black", lw=0.8, ls="--", label="Actual", alpha=0.5)
    format_axis(ax1)
    add_policy_lines(ax1)
    ax1.set_title("(a) Full historical decomposition",
                  fontsize=12, fontweight="bold", loc="left", pad=8)
    ax1.legend(loc="upper left", bbox_to_anchor=(1.01, 1),
               frameon=False, fontsize=9)

    # Panel (b): External contributions only (own shock removed)
    df_ext = df_weekly[ext_cols]
    stacked_bars(ax2, df_ext, colors_ext)
    ext_sum = df_ext.sum(axis=1)
    ax2.plot(ext_sum.index, ext_sum.values,
             color="black", lw=1.0, ls="-", label="Total external", alpha=0.6)
    format_axis(ax2)
    add_policy_lines(ax2)
    ax2.set_title("(b) External contributions (own shock removed)",
                  fontsize=12, fontweight="bold", loc="left", pad=8)
    ax2.legend(loc="upper left", bbox_to_anchor=(1.01, 1),
               frameon=False, fontsize=9)

    plt.tight_layout()

    if save_path is not None:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved: {save_path}")
    plt.close()

    # Variance contribution summary
    print("\n--- Variance Contribution (% of total) ---")
    daily_var = df_contrib.var()
    pct = (daily_var / daily_var.sum() * 100).round(2)
    for name, val in pct.items():
        print(f"  {name:25s} {val:6.2f}%")

    print("\n--- External Contributions (% of external total) ---")
    ext_var = df_contrib[ext_cols].var()
    ext_pct = (ext_var / ext_var.sum() * 100).round(2)
    for name, val in ext_pct.items():
        print(f"  {name:25s} {val:6.2f}%")

    return df_contrib


if __name__ == "__main__":
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    df_hd = plot_thesis_hd(
        var_results,
        target_var="dln_BTC",
        resample_freq="W",
        save_path=output_dir / "fig3_3_hist_decomp.png",
    )
    print("\nDone.")
