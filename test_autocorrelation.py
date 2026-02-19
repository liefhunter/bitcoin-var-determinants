"""
Test residual autocorrelation across different VAR lag orders.

Uses the Portmanteau (Ljung-Box) test and Durbin-Watson statistics to justify
the lag-10 specification in Chapter 3.
"""

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.stats.stattools import durbin_watson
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

# ── 2. Lag Selection Criteria ────────────────────────────────────────────

model_sel = VAR(endog_data, exog=exog_data)
lag_results = model_sel.select_order(maxlags=15)

print("=" * 70)
print("LAG ORDER SELECTION CRITERIA")
print("=" * 70)
print(lag_results.summary())
print(f"\nAIC selects: {lag_results.aic}")
print(f"BIC selects: {lag_results.bic}")
print(f"HQIC selects: {lag_results.hqic}")
print(f"FPE selects: {lag_results.fpe}")

# ── 3. Autocorrelation Tests at Each Lag Order ───────────────────────────

print("\n" + "=" * 70)
print("RESIDUAL AUTOCORRELATION TESTS BY LAG ORDER")
print("=" * 70)

test_lags = range(1, 16)
results_rows = []

for p in test_lags:
    var_model = VAR(endog_data, exog=exog_data)
    try:
        var_res = var_model.fit(p)
    except Exception as e:
        print(f"Lag {p}: fit failed -- {e}")
        continue

    # Portmanteau (Ljung-Box) test for multivariate autocorrelation
    # H0: no autocorrelation up to `nlags`
    test_nlags = max(10, 2 * p)
    try:
        port_test = var_res.test_whiteness(nlags=test_nlags, signif=0.05,
                                            adjusted=False)
        port_stat = port_test.test_statistic
        port_pval = port_test.pvalue
        port_conclusion = "NO autocorr" if port_pval > 0.05 else "AUTOCORR **"
    except Exception as e:
        port_stat, port_pval, port_conclusion = np.nan, np.nan, f"error: {e}"

    # Durbin-Watson per equation (ideal ~ 2.0)
    dw_stats = durbin_watson(var_res.resid)
    dw_min = min(dw_stats)
    dw_max = max(dw_stats)
    dw_range = f"[{dw_min:.3f}, {dw_max:.3f}]"

    aic_val = var_res.aic
    bic_val = var_res.bic

    results_rows.append({
        "Lags": p,
        "AIC": round(aic_val, 2),
        "BIC": round(bic_val, 2),
        "Portmanteau stat": round(port_stat, 2) if not np.isnan(port_stat) else "N/A",
        "Portmanteau p-val": round(port_pval, 4) if not np.isnan(port_pval) else "N/A",
        "DW range": dw_range,
        "Conclusion": port_conclusion,
    })

    print(f"\nLag {p:2d} | AIC={aic_val:.2f} | BIC={bic_val:.2f}")
    print(f"         Portmanteau(nlags={test_nlags}): stat={port_stat:.2f}, "
          f"p={port_pval:.4f}  => {port_conclusion}")
    print(f"         Durbin-Watson range: {dw_range}")

    # Per-variable Durbin-Watson (flag values outside [1.8, 2.2])
    for vname, dw in zip(transformed_cols, dw_stats):
        flag = "" if 1.8 < dw < 2.2 else " <--"
        print(f"           {vname}: DW={dw:.4f}{flag}")

# ── 4. Summary Table ─────────────────────────────────────────────────────

print("\n" + "=" * 70)
print("SUMMARY TABLE")
print("=" * 70)
df_summary = pd.DataFrame(results_rows)
print(df_summary.to_string(index=False))

# ── 5. Recommendation ───────────────────────────────────────────────────

print("\n" + "=" * 70)
print("RECOMMENDATION")
print("=" * 70)

for row in results_rows:
    if row["Conclusion"] == "NO autocorr":
        print(f"First lag order with no autocorrelation: {row['Lags']}")
        break
else:
    print("No lag order up to 15 fully eliminates autocorrelation.")
