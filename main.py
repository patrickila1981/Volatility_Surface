"""Data fetching and preprocessing pipeline for options data."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

import functions as f

# Schema for implied volatility results - ensures consistent columns even when empty
IV_COLUMNS = [
    "ContractSymbol", "StrikePrice", "TimeToExpiry", "ImpliedVolatility",
    "OptionType", "Expiration", "Volume", "OpenInterest", "SpreadPct",
]


@st.cache_data(show_spinner="Fetching spot price…", ttl=900)
def get_stock_data(
    ticker_symbol: str = "SPY", 
    period: str = "5d"
) -> tuple[pd.DataFrame, float]:
    """Fetch recent price history and derive the spot price.

    Args:
        ticker_symbol: Stock ticker symbol
        period: Yahoo Finance history period parameter

    Returns:
        Tuple of (spot_prices DataFrame, current spot_price float)

    Raises:
        ValueError: If no price data is available for the ticker
    """
    hist = yf.Ticker(ticker_symbol).history(period=period)
    if hist.empty or "Close" not in hist or hist["Close"].dropna().empty:
        raise ValueError(
            f"No price data available for '{ticker_symbol}'. "
            "Check the ticker symbol or try again later."
        )

    spot_prices = hist["Close"].dropna().to_frame()
    spot_price = float(spot_prices["Close"].iloc[-1])
    return spot_prices, spot_price


@st.cache_data(show_spinner="Fetching option chains…", ttl=900)
def get_options_data(ticker_symbol: str) -> tuple[pd.DataFrame, tuple]:
    """Download every call and put option chain for a ticker, in parallel.

    Args:
        ticker_symbol: Stock ticker symbol

    Returns:
        Tuple of (combined options DataFrame, tuple of expiration dates)
    """
    expirations = tuple(yf.Ticker(ticker_symbol).options)
    if not expirations:
        return pd.DataFrame(), expirations

    def fetch(date: str) -> Optional[pd.DataFrame]:
        """Fetch option chain for a single expiration date."""
        try:
            chain = yf.Ticker(ticker_symbol).option_chain(date)
            calls = chain.calls.copy()
            calls["optionType"] = "C"
            puts = chain.puts.copy()
            puts["optionType"] = "P"
            both = pd.concat([calls, puts], ignore_index=True)
            both["expiration"] = date
            return both
        except Exception:
            return None

    max_workers = min(8, len(expirations))
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        frames = [c for c in executor.map(fetch, expirations)
                  if c is not None and not c.empty]

    options_all = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return options_all, expirations


@st.cache_data(show_spinner=False)
def prepare_options(
    options_data: pd.DataFrame, 
    spot_price: float, 
    min_time_to_expiry: float = 0.07
) -> pd.DataFrame:
    """Prepare options data by selecting OTM contracts and computing derived fields.

    Selects out-of-the-money options (puts with strike <= spot, calls with strike > spot)
    because these are typically more liquid and informative. Computes time to expiry,
    mid-price, and relative bid-ask spread.

    Args:
        options_data: Raw options DataFrame from yfinance
        spot_price: Current underlying asset price
        min_time_to_expiry: Minimum time to expiry in years (filters out very short-dated)

    Returns:
        Prepared DataFrame with OTM options and derived columns
    """
    if options_data.empty:
        return options_data

    df = options_data.copy()

    now = datetime.now()
    tte_by_date = {
        date: f.calculate_time_to_expiration(date, now=now)
        for date in df["expiration"].unique()
    }
    df["TimeToExpiry"] = df["expiration"].map(tte_by_date)
    df = df[df["TimeToExpiry"] >= min_time_to_expiry].copy()

    # OTM blend: puts at/below spot, calls above spot.
    is_otm = np.where(df["optionType"].values == "P",
                      df["strike"].values <= spot_price,
                      df["strike"].values > spot_price)
    df = df[is_otm].copy()

    bid = df["bid"]
    ask = df["ask"]
    mid = 0.5 * (bid + ask)
    quoted = (bid > 0) & (ask > 0)
    df["midPrice"] = np.where(quoted, mid, df["lastPrice"])
    df["SpreadPct"] = np.where(quoted & (mid > 0), 100.0 * (ask - bid) / mid, np.nan)
    df["Volume"] = df.get("volume", pd.Series(index=df.index, dtype=float)).fillna(0)
    df["OpenInterest"] = df.get("openInterest", pd.Series(index=df.index, dtype=float)).fillna(0)

    return df.reset_index(drop=True)


@st.cache_data(show_spinner="Computing implied volatilities…")
def calculate_implied_volatility(
    prepared_options: pd.DataFrame,
    spot_price: float,
    risk_free_rate: float,
    dividend_yield: float,
) -> pd.DataFrame:
    """Compute implied volatility for all options in the prepared dataset.

    Args:
        prepared_options: DataFrame with preprocessed options data
        spot_price: Current underlying asset price
        risk_free_rate: Risk-free interest rate
        dividend_yield: Continuous dividend yield

    Returns:
        DataFrame with implied volatilities and relevant columns
    """
    if prepared_options.empty:
        return pd.DataFrame(columns=IV_COLUMNS)

    S = float(spot_price)
    symbols = prepared_options["contractSymbol"].to_numpy()
    strikes = prepared_options["strike"].to_numpy(dtype=float)
    times = prepared_options["TimeToExpiry"].to_numpy(dtype=float)
    prices = prepared_options["midPrice"].to_numpy(dtype=float)
    kinds = prepared_options["optionType"].to_numpy()
    expirations = prepared_options["expiration"].to_numpy()
    volumes = prepared_options["Volume"].to_numpy(dtype=float)
    ois = prepared_options["OpenInterest"].to_numpy(dtype=float)
    spreads = prepared_options["SpreadPct"].to_numpy(dtype=float)

    rows = []
    for sym, strike, T, price, kind, exp, vol, oi, spr in zip(
        symbols, strikes, times, prices, kinds, expirations, volumes, ois, spreads
    ):
        if not (np.isfinite(price) and price > 0):
            continue
        if not (np.isfinite(T) and T > 0):
            continue
        iv = f.calculate_implied_volatility(S, strike, risk_free_rate, T, price, kind, dividend_yield)
        if np.isfinite(iv):
            rows.append((sym, strike, T, iv, kind, exp, vol, oi, spr))

    return pd.DataFrame(rows, columns=IV_COLUMNS)


def filter_iv_data(
    iv_data: pd.DataFrame,
    min_strike_price: float,
    max_strike_price: float,
    min_volume: int = 0,
    min_open_interest: int = 0,
    max_spread_pct: Optional[float] = None,
) -> pd.DataFrame:
    """Filter implied volatility data by strike range and liquidity metrics.

    Args:
        iv_data: DataFrame with implied volatility data
        min_strike_price: Minimum strike price
        max_strike_price: Maximum strike price
        min_volume: Minimum trading volume
        min_open_interest: Minimum open interest
        max_spread_pct: Maximum bid-ask spread percentage (None to disable)

    Returns:
        Filtered DataFrame matching the criteria
    """
    if iv_data.empty:
        return iv_data

    mask = (
        (iv_data["StrikePrice"] >= min_strike_price)
        & (iv_data["StrikePrice"] <= max_strike_price)
        & (iv_data["Volume"] >= min_volume)
        & (iv_data["OpenInterest"] >= min_open_interest)
    )
    if max_spread_pct is not None:
        mask &= iv_data["SpreadPct"].isna() | (iv_data["SpreadPct"] <= max_spread_pct)

    return iv_data[mask].reset_index(drop=True)
