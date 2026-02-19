"""
Download and assemble the dataset for Chapter 3: Bitcoin VAR Determinants.

Sources:
  - Bitcoin price (btc) & trading volume (tv): Yahoo Finance — BTC-USD
  - Gold price (gold):                          Yahoo Finance — GC=F (Gold Futures)
  - EUR/USD exchange rate (euro):               FRED — DEXUSEU
  - VIX (vix):                                  Yahoo Finance — ^VIX
  - Hash rate (hr):                             blockchain.com public CSV
  - Google Trends (gg):                         Manual download required (see note below)
  - S&P 500 (sp500):                            Yahoo Finance — ^GSPC
  - Policy dummies (c1,c2,c3,el,paypal):        Hardcoded event dates

NOTE — Google Trends (gg column):
  pytrends is rate-limited and unreliable for long historical pulls.
  Download manually:
    1. Go to https://trends.google.com/trends/explore
    2. Search term: "Bitcoin"
    3. Set time range: 2014-11-03 to 2022-01-21, region: Worldwide
    4. Download CSV → rename to google_trends_bitcoin.csv
    5. Place it alongside this script before running.

NOTE — Hash Rate (hr column):
  blockchain.com provides a free daily hash rate CSV.
  If the direct download below fails (URL may change), download manually:
    https://api.blockchain.info/charts/hash-rate?timespan=all&format=csv
    Save as hash_rate.csv alongside this script.

NOTE — Original CSV columns beyond the 7 endogenous variables:
  The original data2014-11-3.csv also contains: mp, twe, ad, abr, sp500, teu, t,
  gbtc/geuro/ggold/gsp500/gteu/gtwe/gtv/ghr/ggg/gabr (log-differences), and dvix.
  These are NOT used in the VAR model. This script reproduces only the columns
  that the replication notebook actually uses:
    btc, tv, hr, gg, euro, gold, vix, c1, c2, c3, el, paypal

Usage:
    pip install yfinance pandas requests
    python download_data.py

Output:
    data2014-11-3.csv  (date range 2014-11-03 to 2022-01-21, daily)
"""

import sys
from io import StringIO
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

# ── Date range (matches original dataset) ────────────────────────────────
START = "2014-11-03"
END = "2022-01-21"

# ── Policy dummy dates (step function: 1 when date >= event date) ─────────
POLICY_DATES = {
    "c1": "2017-09-04",   # China crypto ban
    "c2": "2019-11-06",   # Second China regulatory tightening
    "c3": "2021-05-21",   # China mining ban announcement
    "el": "2021-06-09",   # El Salvador legal tender adoption
    "paypal": "2020-10-01",  # PayPal crypto integration announcement
}


def download_yahoo(ticker: str, column: str, label: str) -> pd.Series:
    """Download a single price/volume series from Yahoo Finance."""
    print(f"Downloading {label} from Yahoo Finance ({ticker})...")
    raw = yf.download(ticker, start=START, end=END, auto_adjust=True, progress=False)
    if raw.empty:
        raise RuntimeError(f"Yahoo Finance returned no data for {ticker}")
    series = raw[column].squeeze()
    series.name = label
    return series


def download_fred(series_id: str, label: str) -> pd.Series:
    """Download a FRED series via their public CSV endpoint (no API key needed)."""
    url = (
        f"https://fred.stlouisfed.org/graph/fredgraph.csv"
        f"?id={series_id}&vintage_date={END}&observation_start={START}"
    )
    print(f"Downloading {label} from FRED ({series_id})...")
    response = requests.get(url, timeout=30)
    response.raise_for_status()
    df = pd.read_csv(StringIO(response.text), parse_dates=["DATE"], index_col="DATE")
    df.index.name = "date"
    series = pd.to_numeric(df.iloc[:, 0], errors="coerce")
    series.name = label
    return series


def download_hash_rate() -> pd.Series:
    """Download Bitcoin hash rate from blockchain.com public API."""
    url = (
        "https://api.blockchain.info/charts/hash-rate"
        "?timespan=all&format=csv&sampled=true"
    )
    print("Downloading hash rate from blockchain.com...")
    try:
        response = requests.get(url, timeout=60)
        response.raise_for_status()
        df = pd.read_csv(
            StringIO(response.text),
            names=["date", "hr"],
            parse_dates=["date"],
            index_col="date",
        )
        series = df["hr"].squeeze()
        series.name = "hr"
        return series
    except requests.RequestException as exc:
        # Fall back to local file if it was downloaded manually
        local_path = Path("hash_rate.csv")
        if local_path.exists():
            print(f"  blockchain.com request failed ({exc}). Loading {local_path}.")
            df = pd.read_csv(
                local_path,
                names=["date", "hr"],
                parse_dates=["date"],
                index_col="date",
            )
            return df["hr"].squeeze().rename("hr")
        raise RuntimeError(
            "Hash rate download failed and no local hash_rate.csv found.\n"
            "Download manually from:\n"
            "  https://api.blockchain.info/charts/hash-rate?timespan=all&format=csv\n"
            "Save as hash_rate.csv and re-run."
        ) from exc


def load_google_trends() -> pd.Series:
    """Load Google Trends data from a manually downloaded CSV."""
    candidates = [
        Path("google_trends_bitcoin.csv"),
        Path("multiTimeline.csv"),  # default name from Google Trends export
    ]
    for path in candidates:
        if path.exists():
            print(f"Loading Google Trends from {path}...")
            # Google Trends CSV has a 2-row header; the data starts at row 3
            df = pd.read_csv(path, skiprows=2, parse_dates=[0], index_col=0)
            df.index.name = "date"
            series = pd.to_numeric(df.iloc[:, 0], errors="coerce")
            series.name = "gg"
            return series

    raise FileNotFoundError(
        "Google Trends CSV not found.\n"
        "Download manually from https://trends.google.com/trends/explore\n"
        "  Search term: 'Bitcoin'\n"
        "  Time range:  2014-11-03 to 2022-01-21\n"
        "  Region:      Worldwide\n"
        "Save the downloaded file as google_trends_bitcoin.csv and re-run."
    )


def build_policy_dummies(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Build step-function dummies: 1 when date >= event date, 0 before."""
    dummies = {}
    for col, date_str in POLICY_DATES.items():
        threshold = pd.Timestamp(date_str)
        dummies[col] = (index >= threshold).astype(int)
    return pd.DataFrame(dummies, index=index)


def main() -> None:
    # ── Download endogenous variables ─────────────────────────────────────
    btc_close = download_yahoo("BTC-USD", "Close", "btc")
    btc_volume = download_yahoo("BTC-USD", "Volume", "tv")
    gold = download_yahoo("GC=F", "Close", "gold")
    vix = download_yahoo("^VIX", "Close", "vix")
    sp500 = download_yahoo("^GSPC", "Close", "sp500")

    euro = download_fred("DEXUSEU", "euro")

    hr = download_hash_rate()
    gg = load_google_trends()

    # ── Align to a common daily index ─────────────────────────────────────
    # Use BTC-USD as the anchor index (crypto trades 7 days/week).
    # FRED and traditional-market series have gaps on weekends/holidays;
    # forward-fill up to 3 days to carry Friday values through the weekend.
    date_range = pd.date_range(start=START, end=END, freq="D")

    def align(series: pd.Series) -> pd.Series:
        return (
            series
            .reindex(date_range)
            .ffill(limit=3)
        )

    btc_aligned = align(btc_close).rename("btc")
    tv_aligned = align(btc_volume).rename("tv")
    gold_aligned = align(gold).rename("gold")
    vix_aligned = align(vix).rename("vix")
    sp500_aligned = align(sp500).rename("sp500")
    euro_aligned = align(euro).rename("euro")
    hr_aligned = align(hr).rename("hr")
    gg_aligned = align(gg).rename("gg")

    # ── Assemble final dataframe ──────────────────────────────────────────
    df = pd.concat(
        [btc_aligned, tv_aligned, hr_aligned, gg_aligned,
         euro_aligned, gold_aligned, sp500_aligned, vix_aligned],
        axis=1,
    )

    # Add policy dummies
    dummies = build_policy_dummies(date_range)
    df = pd.concat([df, dummies], axis=1)

    # Drop rows where BTC price is missing (weekdays only for cross-check)
    df = df.dropna(subset=["btc"])

    # ── Clip to original date range ───────────────────────────────────────
    df = df.loc[START:END]

    # ── Write output ──────────────────────────────────────────────────────
    out_path = Path("data2014-11-3.csv")
    df.index.name = "date"
    df.to_csv(out_path, date_format="%Y/%m/%d", float_format="%.7g")

    print(f"\nDone. {len(df)} rows written to {out_path}")
    print(f"Date range: {df.index[0].date()} to {df.index[-1].date()}")
    print(f"Columns: {list(df.columns)}")

    # Warn if row count differs significantly from original (1,758 rows)
    expected_rows = 1758
    if abs(len(df) - expected_rows) > 10:
        print(
            f"\nWARNING: Got {len(df)} rows; original had ~{expected_rows}.\n"
            "The Google Trends CSV may use weekly resolution or a different date range.\n"
            "Check that gg column covers the full period before running the notebook."
        )


if __name__ == "__main__":
    main()
