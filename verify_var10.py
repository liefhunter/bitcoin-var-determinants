#!/usr/bin/env python3
"""
Verify Chapter 3 VAR(10) results against thesis tables.

Replicates the analysis with 7 endogenous variables (log-differenced)
and 5 exogenous policy dummies. Outputs:
  - Exogenous dummy coefficients (Table 3.2 comparison)
  - Full 7x7 Granger causality matrix with significance stars
  - LaTeX-ready table rows for both
"""

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.api import VAR

warnings.filterwarnings("ignore")

# ── 1. Load and prepare data ────────────────────────────────────────────

print("=" * 80)
print("CHAPTER 3 VAR(10) VERIFICATION")
print("=" * 80)

data_path = Path(__file__).parent / "data2014-11-3.csv"
df = pd.read_csv(data_path)
df["date"] = pd.to_datetime(df["date"])
df = df.set_index("date")

print(f"\nOriginal data shape: {df.shape}")
print(f"Date range: {df.index.min()} to {df.index.max()}")
print(f"Columns: {df.columns.tolist()}")

# ── 2. Log-difference transformation ────────────────────────────────────

print("\n" + "=" * 80)
print("STEP 1: Creating log-differenced variables")
print("=" * 80)

# Replace zeros with small value before log transformation
df_log = df.replace(0, 1e-9)

endogenous_vars = ["dln_BTC", "dln_TV", "dln_HR", "dln_GG", "dln_GOLD", "dln_EURO", "dln_VIX"]
raw_cols = ["btc", "tv", "hr", "gg", "gold", "euro", "vix"]

for dln_name, raw_name in zip(endogenous_vars, raw_cols):
    df[dln_name] = np.log(df_log[raw_name]).diff()

df = df.dropna()
print(f"After differencing and dropping NaN: {df.shape}")
print(f"Date range: {df.index.min()} to {df.index.max()}")

# ── 3. Exogenous policy dummies ─────────────────────────────────────────

print("\n" + "=" * 80)
print("STEP 2: Creating exogenous policy dummies")
print("=" * 80)

policy_dates = {
    "C1": "2017-09-04",     # China ban
    "C2": "2019-11-06",
    "C3": "2021-05-21",
    "EL": "2021-06-09",     # El Salvador
    "PayPal": "2020-10-01",
}

exogenous_vars = list(policy_dates.keys())

for name, date_str in policy_dates.items():
    policy_date = pd.to_datetime(date_str)
    df[name] = (df.index >= policy_date).astype(int)
    n_ones = df[name].sum()
    print(f"{name:8} ({date_str}): {n_ones} observations with dummy=1")

endog = df[endogenous_vars]
exog = df[exogenous_vars]

print(f"\nEndogenous variables: {endogenous_vars}")
print(f"Exogenous variables: {exogenous_vars}")

# ── 4. Fit VAR(10) ──────────────────────────────────────────────────────

print("\n" + "=" * 80)
print("STEP 3: Fitting VAR(10) model")
print("=" * 80)

var_model = VAR(endog, exog=exog)
var_result = var_model.fit(maxlags=10, ic=None)

print(f"\nNumber of observations: {var_result.nobs}")
print(f"Number of parameters per equation: {var_result.params.shape[0]}")
print(f"AIC: {var_result.aic:.4f}")
print(f"BIC: {var_result.bic:.4f}")
print(f"Log-likelihood: {var_result.llf:.4f}")

# ── 5a. Exogenous dummy coefficients (Table 3.2) ────────────────────────

print("\n" + "=" * 80)
print("STEP 4a: EXOGENOUS DUMMY COEFFICIENTS (Table 3.2 comparison)")
print("=" * 80)

params = var_result.params
tvalues = var_result.tvalues

print("\nExogenous dummy coefficients and t-statistics:")
print("-" * 80)

for dummy in exogenous_vars:
    print(f"\n{dummy}:")
    print(f"{'Equation':<12} {'Coefficient':>12} {'t-statistic':>12} {'Significance':>12}")
    print("-" * 60)

    for eq in endogenous_vars:
        coef = params.loc[dummy, eq]
        tval = tvalues.loc[dummy, eq]

        if abs(tval) > 2.576:
            sig = "***"
        elif abs(tval) > 1.96:
            sig = "**"
        elif abs(tval) > 1.645:
            sig = "*"
        else:
            sig = ""

        print(f"{eq:<12} {coef:12.6f} {tval:12.4f} {sig:>12}")

# Alternative format: by equation (matches thesis Table 3.2 layout)
print("\n" + "=" * 80)
print("ALTERNATIVE FORMAT: By Equation (for Table 3.2 comparison)")
print("=" * 80)

for eq in endogenous_vars:
    print(f"\n{eq} equation:")
    print(f"{'Dummy':<10} {'Coefficient':>12} {'t-statistic':>12} {'Significance':>12}")
    print("-" * 60)

    for dummy in exogenous_vars:
        coef = params.loc[dummy, eq]
        tval = tvalues.loc[dummy, eq]

        if abs(tval) > 2.576:
            sig = "***"
        elif abs(tval) > 1.96:
            sig = "**"
        elif abs(tval) > 1.645:
            sig = "*"
        else:
            sig = ""

        print(f"{dummy:<10} {coef:12.6f} {tval:12.4f} {sig:>12}")

# ── 5b. Standard errors for LaTeX table ──────────────────────────────────

print("\n" + "=" * 80)
print("STEP 4a-2: STANDARD ERRORS FOR TABLE 3.2")
print("=" * 80)

stderr = var_result.stderr
# Thesis table order: BTC, TV, EURO, GOLD, VIX, HR, GG
thesis_order = ["dln_BTC", "dln_TV", "dln_EURO", "dln_GOLD", "dln_VIX", "dln_HR", "dln_GG"]
thesis_labels = ["BTC", "TV", "EURO", "GOLD", "VIX", "HR", "GG"]

print("\nLaTeX-ready Table 3.2 values (thesis column order):")
for dummy in exogenous_vars:
    coefs = [f"{params.loc[dummy, eq]:.6f}" for eq in thesis_order]
    ses = [f"({stderr.loc[dummy, eq]:.6f})" for eq in thesis_order]
    tvals = [f"[{tvalues.loc[dummy, eq]:.3f}]" for eq in thesis_order]
    print(f"\n{dummy}:")
    print(f"  Coef: {' & '.join(coefs)}")
    print(f"  SE:   {' & '.join(ses)}")
    print(f"  t:    {' & '.join(tvals)}")

# ── 6. Full 7x7 Granger causality matrix ────────────────────────────────

print("\n" + "=" * 80)
print("STEP 4b: FULL 7x7 GRANGER CAUSALITY MATRIX")
print("=" * 80)

print("\nNote: Using VAR model's test_causality method (Wald F-test)")
print("H0: The 'causing' variable does NOT Granger-cause the 'caused' variable")
print("Rows = From (cause), Columns = To (effect)")
print("-" * 80)

# Build p-value matrix
granger_pvals = pd.DataFrame(index=thesis_labels, columns=thesis_labels, dtype=float)

for i, (cause_var, cause_label) in enumerate(zip(thesis_order, thesis_labels)):
    for j, (effect_var, effect_label) in enumerate(zip(thesis_order, thesis_labels)):
        if cause_var == effect_var:
            granger_pvals.loc[cause_label, effect_label] = np.nan
            continue
        try:
            gc_result = var_result.test_causality(effect_var, cause_var, kind="f")
            granger_pvals.loc[cause_label, effect_label] = gc_result.pvalue
        except Exception as e:
            print(f"  Error for {cause_label}->{effect_label}: {e}")
            granger_pvals.loc[cause_label, effect_label] = np.nan

print("\nP-value matrix:")
print(granger_pvals.to_string(float_format=lambda x: f"{x:.3f}" if not np.isnan(x) else "---"))

# Print with significance stars
print("\nP-values with significance stars:")
print(f"{'From/To':<8}", end="")
for label in thesis_labels:
    print(f"{label:>14}", end="")
print()
print("-" * (8 + 14 * 7))

for cause_label in thesis_labels:
    print(f"{cause_label:<8}", end="")
    for effect_label in thesis_labels:
        pval = granger_pvals.loc[cause_label, effect_label]
        if np.isnan(pval):
            print(f"{'---':>14}", end="")
        else:
            if pval < 0.01:
                star = "***"
            elif pval < 0.05:
                star = "**"
            elif pval < 0.10:
                star = "*"
            else:
                star = ""
            print(f"{pval:.3f}{star:>5}".rjust(14), end="")
    print()

# LaTeX-ready Granger table rows
print("\n\nLaTeX-ready Granger table rows:")
for cause_label in thesis_labels:
    row_parts = []
    for effect_label in thesis_labels:
        pval = granger_pvals.loc[cause_label, effect_label]
        if np.isnan(pval):
            row_parts.append("---")
        else:
            if pval < 0.01:
                row_parts.append(f"{pval:.3f}$^{{***}}$")
            elif pval < 0.05:
                row_parts.append(f"{pval:.3f}$^{{**}}$")
            elif pval < 0.10:
                row_parts.append(f"{pval:.3f}$^{{*}}$")
            else:
                row_parts.append(f"{pval:.3f}")
    print(f"            {cause_label:<14}& " + " & ".join(row_parts) + " \\\\")

print("\n" + "=" * 80)
print("VERIFICATION COMPLETE")
print("=" * 80)
