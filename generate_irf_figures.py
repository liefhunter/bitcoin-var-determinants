"""
Regenerate IRF figures for Chapter 3 using VAR(10).

Produces:
  - fig3_2_key_irfs.png       (Figure 3.2: 4 key IRF pairs, 2x2 layout)
  - fig3_A1_girf_matrix.png   (Appendix: full 7x7 GIRF matrix)
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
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
print(f"VAR({LAG_ORDER}) fitted: nobs={var_results.nobs}")

# ── 3. Common IRF setup ─────────────────────────────────────────────────

PERIODS = 10
NAME_MAP = {
    "dln_BTC": "Bitcoin Price",
    "dln_TV": "Trading Volume",
    "dln_HR": "Hash Rate",
    "dln_GG": "Google Trends",
    "dln_GOLD": "Gold Price",
    "dln_EURO": "Euro Exchange",
    "dln_VIX": "VIX",
}

# GIRFs (orth=False) as used in the thesis
irf = var_results.irf(periods=PERIODS)
irf_values = irf.irfs           # shape: (periods+1, k, k)
irf_stderr = irf.stderr()       # shape: (periods+1, k, k)
lower = irf_values - 1.96 * irf_stderr
upper = irf_values + 1.96 * irf_stderr
cols = var_results.names

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman"],
    "font.size": 11,
    "figure.dpi": 300,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# ── 4. Figure 3.2: Key IRF pairs (2x2) ─────────────────────────────────

def plot_key_irfs(save_path: Path) -> None:
    """Plot the four hypothesis-driven IRF pairs in a 2x2 grid."""
    key_paths = [
        ("dln_GG", "dln_BTC"),   # H1: Attention -> Price
        ("dln_BTC", "dln_GG"),   # Feedback: Price -> Attention
        ("dln_VIX", "dln_BTC"),  # H2: Risk -> Price
        ("dln_TV", "dln_HR"),    # Supply: Volume -> Hash Rate
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for idx, (shock_var, resp_var) in enumerate(key_paths):
        s_idx = cols.index(shock_var)
        r_idx = cols.index(resp_var)
        ax = axes[idx]

        x = np.arange(PERIODS + 1)
        ax.fill_between(x, lower[:, r_idx, s_idx], upper[:, r_idx, s_idx],
                        color="#BDC3C7", alpha=0.4, label="95% confidence interval")
        ax.plot(x, irf_values[:, r_idx, s_idx], color="#2C3E50", lw=2.2,
                label="GIRF")
        ax.axhline(0, color="black", lw=0.8)

        ax.set_title(
            f"Shock: {NAME_MAP[shock_var]} $\\rightarrow$\n"
            f"Response: {NAME_MAP[resp_var]}",
            fontweight="bold", fontsize=11, pad=12)
        ax.set_xlabel("Days after shock", fontsize=10)
        ax.set_ylabel("Response amplitude", fontsize=10)
        ax.grid(True, ls=":", alpha=0.3)
        if idx == 0:
            ax.legend(loc="lower right", fontsize=9)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ── 5. Appendix: Full 7x7 GIRF matrix ───────────────────────────────────

def plot_girf_matrix(save_path: Path) -> None:
    """Plot all 49 pairwise GIRFs in a 7x7 grid."""
    n_vars = len(cols)
    fig, axes = plt.subplots(n_vars, n_vars, figsize=(22, 18))

    for i in range(n_vars):       # shock (column)
        for j in range(n_vars):   # response (row)
            ax = axes[j, i]
            x = np.arange(PERIODS + 1)

            ax.fill_between(x, lower[:, j, i], upper[:, j, i],
                            color="#BDC3C7", alpha=0.4)
            ax.plot(x, irf_values[:, j, i], color="#2C3E50", lw=1.3)
            ax.axhline(0, color="black", lw=0.7)

            if j == 0:
                ax.set_title(NAME_MAP.get(cols[i], cols[i]),
                             fontsize=9, fontweight="bold", pad=8)
            if i == 0:
                ax.set_ylabel(NAME_MAP.get(cols[j], cols[j]),
                              fontsize=8, fontweight="bold")
            ax.tick_params(labelsize=6)
            ax.grid(True, ls=":", alpha=0.2)

    # Row/column super-labels
    fig.text(0.5, 1.01, r"Shock to $\rightarrow$",
             ha="center", fontsize=14, fontweight="bold")
    fig.text(-0.01, 0.5, r"$\leftarrow$ Response of",
             va="center", rotation="vertical", fontsize=14, fontweight="bold")

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved: {save_path}")


# ── 6. Entry point ──────────────────────────────────────────────────────

if __name__ == "__main__":
    output_dir = Path(__file__).parent / "figures"
    output_dir.mkdir(exist_ok=True)

    plot_key_irfs(output_dir / "fig3_2_key_irfs.png")
    plot_girf_matrix(output_dir / "fig3_A1_girf_matrix.png")

    print("\nDone. Both figures regenerated with VAR(10).")
