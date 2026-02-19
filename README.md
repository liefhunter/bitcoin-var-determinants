# Bitcoin VAR Determinants

Replication code for Chapter 3 of *Bitcoin in the Macroeconomic Landscape: Price Determinants, Regime Dynamics, and Volatility Modelling*.

## Background

This chapter investigates the determinants of Bitcoin price using a Vector Autoregression (VAR) model with 10 lags. The model includes 7 endogenous variables -- Bitcoin price, trading volume, hash rate, Google Trends search interest, gold price, Euro/USD exchange rate, and the VIX volatility index -- all log-differenced for stationarity. Five exogenous policy dummy variables capture structural breaks from major regulatory events (China crypto bans, El Salvador legal tender adoption, PayPal crypto integration).

The analysis examines dynamic interdependencies through Granger causality tests, Generalized Impulse Response Functions (GIRF), and historical decomposition of Bitcoin returns.

## Data

The raw data file is **not included** in this repository. Run `download_data.py`
to reproduce it (see instructions below).

- **Output file:** `data2014-11-3.csv`
- **Time period:** 2014-11-03 to 2022-01-21 (daily frequency)
- **Observations:** 1,757 after log-differencing
- **Endogenous variables (7):** BTC (Bitcoin price), TV (trading volume), HR (hash rate), GG (Google Trends), GOLD (gold price), EURO (Euro/USD), VIX (volatility index)
- **Exogenous dummies (5):** C1 (China ban, 2017-09-04), C2 (2019-11-06), C3 (2021-05-21), EL (El Salvador, 2021-06-09), PayPal (2020-10-01)

### Data sources

| Variable | Column | Provider | Method |
|----------|--------|----------|--------|
| Bitcoin price | `btc` | Yahoo Finance (`BTC-USD`) | `yfinance` — automatic |
| Trading volume | `tv` | Yahoo Finance (`BTC-USD`) | `yfinance` — automatic |
| Hash rate | `hr` | blockchain.com public API | `requests` — automatic; fallback: save `hash_rate.csv` manually |
| Google Trends | `gg` | Google Trends | **Manual download required** (see note) |
| EUR/USD rate | `euro` | FRED (`DEXUSEU`) | `requests` — automatic, no API key needed |
| Gold price | `gold` | Yahoo Finance (`GC=F`) | `yfinance` — automatic |
| S&P 500 | `sp500` | Yahoo Finance (`^GSPC`) | `yfinance` — automatic |
| VIX | `vix` | Yahoo Finance (`^VIX`) | `yfinance` — automatic |
| Policy dummies | `c1`–`paypal` | Hardcoded event dates | Generated in script |

**Google Trends — manual step required:**
1. Go to <https://trends.google.com/trends/explore>
2. Search term: `Bitcoin`, region: Worldwide, time range: 2014-11-03 to 2022-01-21
3. Download the CSV and save it as `google_trends_bitcoin.csv` in this directory
4. Then run `download_data.py`

**Hash rate — if automatic download fails:**
Download the CSV from <https://api.blockchain.info/charts/hash-rate?timespan=all&format=csv>,
save it as `hash_rate.csv` in this directory, then run `download_data.py`.

### Reproduce the dataset

```bash
pip install yfinance pandas requests
python download_data.py
```

## Repository Structure

```
.
├── README.md                          # This file
├── requirements.txt                   # Python dependencies
├── download_data.py                   # Reproducible data download script
├── .gitignore                         # Excludes raw data and generated figures
├── replication_determinants.ipynb     # Main replication notebook (full analysis)
├── verify_var10.py                    # Verify VAR(10) coefficients and Granger causality
├── test_autocorrelation.py            # Lag selection and residual diagnostics
├── generate_irf_figures.py            # Generate IRF figures (key paths + full matrix)
├── historical_decomposition.py        # Historical decomposition of Bitcoin returns
└── VAR10_verification_summary.md      # Detailed verification results and thesis changes
```

`data2014-11-3.csv` is not tracked. Run `python download_data.py` to generate it.

## How to Run

**Python version:** 3.9+

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

2. Download the data (see Data section for the Google Trends manual step):
   ```bash
   python download_data.py
   ```

3. Run the main notebook:
   ```bash
   jupyter notebook replication_determinants.ipynb
   ```

4. Or run individual scripts:
   ```bash
   python verify_var10.py                  # Replicate Table 3.2 and Granger matrix
   python test_autocorrelation.py          # Lag selection diagnostics
   python generate_irf_figures.py          # Generate IRF figures
   python historical_decomposition.py      # Generate historical decomposition figure
   ```

   Scripts that produce figures will save them to a `figures/` subdirectory.

## Key Findings

- **Bidirectional causality between Google Trends and BTC:** Both GG->BTC (p=0.005) and BTC->GG (p=0.000) are highly significant, confirming the attention-price feedback loop.
- **Trading volume drives hash rate:** TV->HR is the strongest causal link (p=0.000), indicating that mining responds to economic incentives rather than search interest.
- **No macro-to-BTC transmission:** Gold, Euro/USD, and VIX do not Granger-cause Bitcoin price, suggesting decoupling from traditional risk factors during the sample period.
- **BTC own-shock dominance:** Historical decomposition shows Bitcoin's own shock explains over 97% of forecast error variance, with Google Trends as the largest external contributor.
- **Policy dummies largely insignificant:** Only C2->HR reaches marginal significance (10% level); previously reported significant effects (C2->VIX, C3->GG, EL->HR) all become insignificant under VAR(10).

## Thesis Reference

Chapter 3: *Determinants of Bitcoin Price Formation: A VAR Analysis of Market Dynamics and Policy Influences*
