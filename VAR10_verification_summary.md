# Chapter 3 VAR(10) Verification Summary

**Date:** 2026-02-07
**Script:** `verify_var10.py`

## Model Specification

- **Endogenous variables (7):** dln_BTC, dln_TV, dln_HR, dln_GG, dln_GOLD, dln_EURO, dln_VIX
- **Exogenous variables (5 policy dummies):** C1, C2, C3, EL, PayPal
- **Lag order:** 10
- **Sample size:** 1,747 observations (2014-11-04 to 2022-01-21)
- **AIC:** -44.9230
- **BIC:** -43.2585

## Policy Dummy Activation

| Dummy  | Date       | Event                | N obs with dummy=1 |
|--------|------------|----------------------|--------------------|
| C1     | 2017-09-04 | China ban            | 1,062              |
| C2     | 2019-11-06 |                      | 548                |
| C3     | 2021-05-21 |                      | 167                |
| EL     | 2021-06-09 | El Salvador          | 155                |
| PayPal | 2020-10-01 | PayPal announcement  | 322                |

## Exogenous Dummy Coefficients (Table 3.2 comparison)

### dln_BTC equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | -0.002043   | -0.7246     |              |
| C2     | 0.000425    | 0.1092      |              |
| C3     | -0.014061   | -0.9393     |              |
| EL     | 0.007516    | 0.5051      |              |
| PayPal | 0.006123    | 1.1956      |              |

### dln_TV equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | -0.003097   | -0.6369     |              |
| C2     | -0.001767   | -0.2632     |              |
| C3     | 0.005830    | 0.2258      |              |
| EL     | 0.004469    | 0.1741      |              |
| PayPal | -0.007934   | -0.8982     |              |

### dln_HR equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | 0.002095    | 0.4678      |              |
| C2     | -0.011416   | -1.8473     | *            |
| C3     | -0.010065   | -0.4233     |              |
| EL     | 0.012419    | 0.5254      |              |
| PayPal | -0.001029   | -0.1265     |              |

### dln_GG equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | -0.005453   | -0.6356     |              |
| C2     | -0.001142   | -0.0964     |              |
| C3     | -0.055255   | -1.2129     |              |
| EL     | 0.032997    | 0.7287      |              |
| PayPal | 0.022608    | 1.4506      |              |

### dln_GOLD equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | -0.000006   | -0.0119     |              |
| C2     | 0.001028    | 1.3929      |              |
| C3     | -0.000556   | -0.1958     |              |
| EL     | 0.000062    | 0.0219      |              |
| PayPal | -0.000966   | -0.9943     |              |

### dln_EURO equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | -0.000073   | -0.2513     |              |
| C2     | 0.000509    | 1.2628      |              |
| C3     | -0.000528   | -0.3406     |              |
| EL     | -0.000191   | -0.1241     |              |
| PayPal | -0.000104   | -0.1951     |              |

### dln_VIX equation
| Dummy  | Coefficient | t-statistic | Significance |
|--------|-------------|-------------|--------------|
| C1     | 0.000491    | 0.1002      |              |
| C2     | 0.004014    | 0.5931      |              |
| C3     | -0.029416   | -1.1299     |              |
| EL     | 0.035383    | 1.3671      |              |
| PayPal | -0.005634   | -0.6325     |              |

**Note:** Only C2 in the dln_HR equation shows marginal significance (10% level).

## Full 7x7 Granger Causality Matrix (p-values)

Rows = From (cause), Columns = To (effect). Wald F-test via `var_result.test_causality()`.

|      | BTC       | TV        | EURO      | GOLD  | VIX       | HR        | GG        |
|------|-----------|-----------|-----------|-------|-----------|-----------|-----------|
| BTC  | ---       | 0.000***  | 0.848     | 0.362 | 0.211     | 0.322     | 0.000***  |
| TV   | 0.548     | ---       | 0.857     | 0.528 | 0.017**   | 0.000***  | 0.332     |
| EURO | 0.420     | 0.392     | ---       | 0.683 | 0.707     | 0.188     | 0.456     |
| GOLD | 0.549     | 0.735     | 0.067*    | ---   | 0.789     | 0.291     | 0.326     |
| VIX  | 0.473     | 0.327     | 0.869     | 0.768 | ---       | 0.660     | 0.288     |
| HR   | 0.388     | 0.439     | 0.526     | 0.239 | 0.586     | ---       | 0.534     |
| GG   | 0.005***  | 0.077*    | 0.568     | 0.230 | 0.032**   | 0.124     | ---       |

### Significant pairs (p < 0.05):
1. **BTC→TV** (p=0.000): Price Granger-causes trading volume
2. **BTC→GG** (p=0.000): Price Granger-causes Google Trends
3. **GG→BTC** (p=0.005): Google Trends Granger-causes price (bidirectional)
4. **TV→VIX** (p=0.017): Trading volume Granger-causes VIX
5. **TV→HR** (p=0.000): Trading volume Granger-causes hash rate
6. **GG→VIX** (p=0.032): Google Trends Granger-causes VIX

### Marginally significant (0.05 < p < 0.10):
7. **GOLD→EURO** (p=0.067): Gold marginally Granger-causes Euro
8. **GG→TV** (p=0.077): Google Trends marginally Granger-causes trading volume

### Key findings:
1. **Bidirectional causality between GG and BTC**: Both directions highly significant
2. **TV→HR is the strongest link**: Trading volume Granger-causes hash rate at 0.1% level
3. **GG does NOT Granger-cause HR**: p=0.124, mining responds to economic incentives (TV) not search interest
4. **VIX does NOT Granger-cause BTC**: No safe-haven or risk-appetite transmission
5. **No macro variables Granger-cause BTC**: Gold, Euro, VIX all insignificant

## Summary Statistics

|         | dln_BTC  | dln_TV   | dln_HR   | dln_GG   | dln_GOLD | dln_EURO | dln_VIX  |
|---------|----------|----------|----------|----------|----------|----------|----------|
| count   | 1757     | 1757     | 1757     | 1757     | 1757     | 1757     | 1757     |
| mean    | 0.002688 | 0.000629 | -        | -        | -        | -0.000055| 0.000383 |
| std     | 0.048358 | 0.096783 | -        | -        | -        | 0.004978 | 0.084320 |
| min     | -0.490299| -0.561118| -        | -        | -        | -0.026724| -0.299831|
| max     | 0.234472 | 0.475292 | -        | -        | -        | 0.030643 | 0.768245 |

## Changes Made to Thesis (2026-02-07)

### Table 3.2 (Dummy Coefficients)
- Replaced all 35 coefficient/SE/t-stat cells with Python VAR(10) values
- **Key change**: Three previously significant effects (C2→VIX t=2.47, C3→GG t=-2.24, EL→HR t=2.17) all become insignificant
- Only C2→HR reaches 10% significance (t=-1.85)

### Granger Causality Table
- Replaced all 42 p-values with Python VAR(10) results
- **Key change**: GG→HR 0.044** → 0.124 (loses significance)
- **New**: GG→TV 0.093 → 0.077* (gains marginal significance)
- All other significant pairs remain significant with similar p-values

### Text Passages Updated
1. **Line 213 (Results, dummy interpretation)**: Rewrote to reflect no significant dummies; noted multicollinearity from C3/EL overlap
2. **Lines 250-254 (Results, Granger text)**: Changed "both TV and GG Granger-cause HR" to "only TV Granger-causes HR"; added GG→TV marginal result
3. **Line 316 (Discussion, indirect channels)**: Updated to reflect only TV→HR link
4. **Lines 322-330 (Discussion, policy transmission)**: Rewrote to present coefficient signs as suggestive but not confirmed; removed claims of C2→VIX, C3→GG, EL→HR significance
5. **Line 11 (Introduction summary)**: Replaced "China's mining ban reduces Google Trends while El Salvador raises hash rate" with null-result framing
6. **Lines 337, 341 (Conclusion)**: Updated RQ1 and RQ3 summaries to match new results

## Notes

- **Dummy coding:** Dummies = 1 when date >= policy_date, 0 otherwise (step function)
- **Log transformation:** Used `np.log(x.replace(0, 1e-9)).diff()` to handle zeros
- **Significance levels:** * = 10%, ** = 5%, *** = 1% (two-tailed)
- **Data range:** Daily data from 2014-11-04 to 2022-01-21 (7+ years)
