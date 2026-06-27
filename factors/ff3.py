"""
Fama-French 3-factor data loader and exposure calculator.
Data sourced from Ken French Data Library via pandas-datareader (free, no API key).
"""
import pandas as pd
import pandas_datareader.data as web
import numpy as np
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant


def load_ff3_factors(start: str, end: str) -> pd.DataFrame:
    """
    Load daily Fama-French 3-factor data from Ken French Data Library.
    Returns DataFrame with columns: Mkt-RF, SMB, HML, RF (all as decimals, not %).
    """
    raw = web.DataReader("F-F_Research_Data_Factors_daily", "famafrench",
                          start=start, end=end)[0]
    df = raw.copy()
    df.index = pd.to_datetime(df.index.astype(str))
    df = df / 100  # convert from % to decimal
    df.index.name = "Date"
    return df


def compute_factor_exposures(portfolio_returns: pd.Series,
                              factors: pd.DataFrame) -> dict:
    """
    OLS regression: portfolio_return - RF = alpha + beta_mkt*(Mkt-RF) + beta_smb*SMB + beta_hml*HML

    Returns dict with: alpha (annualised), beta_mkt, beta_smb, beta_hml,
    t-stats, p-values, r_squared.
    """
    portfolio_returns, factors = portfolio_returns.align(factors, join="inner")
    if len(portfolio_returns) == 0:
        raise ValueError("No overlapping dates between portfolio_returns and factors.")
    if len(portfolio_returns) < 10:
        raise ValueError(f"Need at least 10 observations, got {len(portfolio_returns)}.")
    excess_ret = portfolio_returns.values - factors["RF"].values
    X = add_constant(factors[["Mkt-RF", "SMB", "HML"]].values)
    model  = OLS(excess_ret, X).fit()

    alpha_daily = model.params[0]
    return {
        "alpha":       alpha_daily * 252,       # annualised
        "alpha_daily": alpha_daily,
        "beta_mkt":    model.params[1],
        "beta_smb":    model.params[2],
        "beta_hml":    model.params[3],
        "t_alpha":     model.tvalues[0],
        "t_mkt":       model.tvalues[1],
        "t_smb":       model.tvalues[2],
        "t_hml":       model.tvalues[3],
        "p_alpha":     model.pvalues[0],
        "r_squared":   model.rsquared,
        "n_obs":       int(model.nobs),
    }
