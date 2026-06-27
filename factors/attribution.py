"""Decompose portfolio returns into factor contributions."""
import pandas as pd
import numpy as np
from factors.ff3 import compute_factor_exposures


def decompose_returns(portfolio_returns: pd.Series,
                      factors: pd.DataFrame) -> dict:
    """
    Decompose cumulative portfolio return into:
      alpha contribution, market contribution, SMB, HML, residual.
    All contributions are cumulative (annualised approximation).
    """
    exp = compute_factor_exposures(portfolio_returns, factors)

    n_years = len(portfolio_returns) / 252
    total_return = float((1 + portfolio_returns).prod() - 1)

    mkt_contribution = exp["beta_mkt"] * float(factors["Mkt-RF"].mean() * 252 * n_years)
    smb_contribution = exp["beta_smb"] * float(factors["SMB"].mean() * 252 * n_years)
    hml_contribution = exp["beta_hml"] * float(factors["HML"].mean() * 252 * n_years)
    alpha_contribution = exp["alpha"] * n_years
    residual = total_return - (alpha_contribution + mkt_contribution
                               + smb_contribution + hml_contribution)

    return {
        "total_return":        total_return,
        "alpha_contribution":  alpha_contribution,
        "mkt_contribution":    mkt_contribution,
        "smb_contribution":    smb_contribution,
        "hml_contribution":    hml_contribution,
        "residual":            residual,
        "exposures":           exp,
    }


def rolling_alpha(portfolio_returns: pd.Series,
                  factors: pd.DataFrame,
                  window: int = 252) -> pd.Series:
    """Compute rolling 12-month annualised alpha."""
    alphas = []
    idx    = []
    dates  = portfolio_returns.index

    for i in range(window, len(dates)):
        port_w = portfolio_returns.iloc[i-window:i]
        fact_w = factors.reindex(port_w.index).dropna()
        port_w = port_w.reindex(fact_w.index)
        if len(port_w) < window // 2:
            continue
        try:
            exp = compute_factor_exposures(port_w, fact_w)
            alphas.append(exp["alpha"])
            idx.append(dates[i])
        except (ValueError, np.linalg.LinAlgError):
            pass

    return pd.Series(alphas, index=idx, name="rolling_alpha")
