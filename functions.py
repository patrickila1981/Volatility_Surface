
"""Black-Scholes option pricing and implied volatility calculations."""

from datetime import datetime
from typing import Optional

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


def black_scholes_call(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    vol: float,
    dividend_yield: float,
) -> float:
    """Calculate the price of a European call option using Black-Scholes formula.

    Args:
        spot: Current underlying asset price
        strike: Option strike price
        rate: Risk-free interest rate
        time_to_expiry: Time to maturity in years
        vol: Implied volatility
        dividend_yield: Continuous dividend yield

    Returns:
        Call option price, or NaN if inputs are invalid
    """
    if spot <= 0 or strike <= 0:
        return np.nan

    if time_to_expiry <= 0:
        return max(spot - strike, 0.0)

    if vol <= 0:
        return max(spot * np.exp(-dividend_yield * time_to_expiry) 
                   - strike * np.exp(-rate * time_to_expiry), 0.0)

    sqrt_t = np.sqrt(time_to_expiry)
    d1 = (np.log(spot / strike) + (rate - dividend_yield + 0.5 * vol ** 2) * time_to_expiry) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    return spot * np.exp(-dividend_yield * time_to_expiry) * norm.cdf(d1) \
           - strike * np.exp(-rate * time_to_expiry) * norm.cdf(d2)


def call_price_bounds(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    dividend_yield: float,
) -> tuple[float, float]:
    """Return arbitrage bounds for a European call option price."""
    lower = max(spot * np.exp(-dividend_yield * time_to_expiry) 
                - strike * np.exp(-rate * time_to_expiry), 0.0)
    upper = spot * np.exp(-dividend_yield * time_to_expiry)
    return lower, upper


def put_price_bounds(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    dividend_yield: float,
) -> tuple[float, float]:
    """Return arbitrage bounds for a European put option price."""
    lower = max(strike * np.exp(-rate * time_to_expiry) 
                - spot * np.exp(-dividend_yield * time_to_expiry), 0.0)
    upper = strike * np.exp(-rate * time_to_expiry)
    return lower, upper


def implied_volatility_call(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    call_price: float,
    dividend_yield: float,
    vol_lower: float = 1e-6,
    vol_upper: float = 5.0,
    tolerance: float = 1e-6,
) -> float:
    """Calculate implied volatility for a European call option using Brent's method.

    Args:
        spot: Current underlying asset price
        strike: Option strike price
        rate: Risk-free interest rate
        time_to_expiry: Time to maturity in years
        call_price: Market price of the call option
        dividend_yield: Continuous dividend yield
        vol_lower: Lower bound for volatility search
        vol_upper: Upper bound for volatility search
        tolerance: Convergence tolerance

    Returns:
        Implied volatility, or NaN if no solution exists or inputs are invalid
    """
    if time_to_expiry <= 0 or spot <= 0 or strike <= 0:
        return np.nan

    low, high = call_price_bounds(spot, strike, rate, time_to_expiry, dividend_yield)
    if not (low <= call_price <= high):
        return np.nan

    def objective(vol: float) -> float:
        return call_price - black_scholes_call(spot, strike, rate, time_to_expiry, vol, dividend_yield)

    try:
        result = brentq(objective, a=vol_lower, b=vol_upper, xtol=tolerance)
        return np.nan if result <= tolerance else result
    except ValueError:
        return np.nan



def black_scholes_put(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    vol: float,
    dividend_yield: float,
) -> float:
    """Calculate the price of a European put option using Black-Scholes formula.

    Args:
        spot: Current underlying asset price
        strike: Option strike price
        rate: Risk-free interest rate
        time_to_expiry: Time to maturity in years
        vol: Implied volatility
        dividend_yield: Continuous dividend yield

    Returns:
        Put option price, or NaN if inputs are invalid
    """
    if spot <= 0 or strike <= 0:
        return np.nan
    if time_to_expiry <= 0:
        return max(strike - spot, 0.0)
    if vol <= 0:
        return max(strike * np.exp(-rate * time_to_expiry) 
                   - spot * np.exp(-dividend_yield * time_to_expiry), 0.0)

    sqrt_t = np.sqrt(time_to_expiry)
    d1 = (np.log(spot / strike) + (rate - dividend_yield + 0.5 * vol ** 2) * time_to_expiry) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t

    return strike * np.exp(-rate * time_to_expiry) * norm.cdf(-d2) \
           - spot * np.exp(-dividend_yield * time_to_expiry) * norm.cdf(-d1)


def implied_volatility_put(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    put_price: float,
    dividend_yield: float,
    vol_lower: float = 1e-6,
    vol_upper: float = 5.0,
    tolerance: float = 1e-6,
) -> float:
    """Calculate implied volatility for a European put option using Brent's method.

    Args:
        spot: Current underlying asset price
        strike: Option strike price
        rate: Risk-free interest rate
        time_to_expiry: Time to maturity in years
        put_price: Market price of the put option
        dividend_yield: Continuous dividend yield
        vol_lower: Lower bound for volatility search
        vol_upper: Upper bound for volatility search
        tolerance: Convergence tolerance

    Returns:
        Implied volatility, or NaN if no solution exists or inputs are invalid
    """
    if time_to_expiry <= 0 or spot <= 0 or strike <= 0:
        return np.nan

    low, high = put_price_bounds(spot, strike, rate, time_to_expiry, dividend_yield)
    if not (low <= put_price <= high):
        return np.nan

    def objective(vol: float) -> float:
        return put_price - black_scholes_put(spot, strike, rate, time_to_expiry, vol, dividend_yield)

    try:
        result = brentq(objective, a=vol_lower, b=vol_upper, xtol=tolerance)
        return np.nan if result <= tolerance else result
    except ValueError:
        return np.nan


def calculate_implied_volatility(
    spot: float,
    strike: float,
    rate: float,
    time_to_expiry: float,
    option_price: float,
    option_type: str,
    dividend_yield: float,
) -> float:
    """Calculate implied volatility for a call or put option.

    This is a unified interface that dispatches to the appropriate function
    based on option type.

    Args:
        spot: Current underlying asset price
        strike: Option strike price
        rate: Risk-free interest rate
        time_to_expiry: Time to maturity in years
        option_price: Market price of the option
        option_type: 'C' for call, 'P' for put (case-insensitive)
        dividend_yield: Continuous dividend yield

    Returns:
        Implied volatility, or NaN if inputs are invalid or option_type is unrecognized
    """
    option_type = str(option_type).upper()
    if option_type == 'C':
        return implied_volatility_call(spot, strike, rate, time_to_expiry, option_price, dividend_yield)
    if option_type == 'P':
        return implied_volatility_put(spot, strike, rate, time_to_expiry, option_price, dividend_yield)
    return np.nan


# Aliases for backward compatibility with existing tests and code
Call_BS_Value = black_scholes_call
Put_BS_Value = black_scholes_put
Call_IV = implied_volatility_call
Put_IV = implied_volatility_put
Calculate_IV_Call_Put = calculate_implied_volatility


def calculate_time_to_expiration(expiration_date_str: str, now: Optional[datetime] = None) -> float:
    """Calculate the time to expiration in years from a reference instant.

    Args:
        expiration_date_str: Expiration date in the format 'YYYY-MM-DD'
        now: Reference instant. Pass a single value when mapping over many rows
            so every row shares the same "now" -- otherwise datetime.now() is
            re-sampled per call and drifts, giving rows on the SAME expiration
            date slightly different times-to-expiry.

    Returns:
        Time to expiration in years (never negative)
    """
    expiration_date = datetime.strptime(expiration_date_str, "%Y-%m-%d")

    if now is None:
        now = datetime.now()

    dt = expiration_date - now
    T = dt.total_seconds() / (365.0 * 24 * 3600)

    return max(T, 0.0)

