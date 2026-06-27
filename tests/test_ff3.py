import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

import pandas as pd
import numpy as np
import pytest
from factors.ff3 import load_ff3_factors, compute_factor_exposures
from factors.attribution import decompose_returns


def sample_portfolio_returns(n=252):
    rng = np.random.default_rng(42)
    idx = pd.date_range("2020-01-01", periods=n, freq="B")
    return pd.Series(rng.normal(0.0005, 0.01, n), index=idx, name="portfolio")


def test_load_ff3_factors_returns_dataframe():
    factors = load_ff3_factors(start="2020-01-01", end="2021-01-01")
    assert isinstance(factors, pd.DataFrame)
    assert "Mkt-RF" in factors.columns
    assert "SMB" in factors.columns
    assert "HML" in factors.columns
    assert "RF" in factors.columns


def test_compute_factor_exposures_returns_dict():
    portfolio = sample_portfolio_returns()
    factors   = load_ff3_factors(start="2020-01-01", end="2021-01-01")
    aligned   = factors.reindex(portfolio.index).dropna()
    port_al   = portfolio.reindex(aligned.index)
    result    = compute_factor_exposures(port_al, aligned)
    assert "alpha" in result
    assert "beta_mkt" in result
    assert "beta_smb" in result
    assert "beta_hml" in result
    assert "r_squared" in result


def test_decompose_returns_sums_to_total():
    portfolio = sample_portfolio_returns()
    factors   = load_ff3_factors(start="2020-01-01", end="2021-01-01")
    aligned   = factors.reindex(portfolio.index).dropna()
    port_al   = portfolio.reindex(aligned.index)
    decomp    = decompose_returns(port_al, aligned)
    total     = (decomp["alpha_contribution"] + decomp["mkt_contribution"]
                 + decomp["smb_contribution"] + decomp["hml_contribution"]
                 + decomp["residual"])
    assert abs(total - decomp["total_return"]) < 0.001


def test_decompose_returns_has_all_keys():
    portfolio = sample_portfolio_returns()
    factors   = load_ff3_factors(start="2020-01-01", end="2021-01-01")
    aligned   = factors.reindex(portfolio.index).dropna()
    port_al   = portfolio.reindex(aligned.index)
    decomp    = decompose_returns(port_al, aligned)
    for k in ["total_return", "alpha_contribution", "mkt_contribution",
              "smb_contribution", "hml_contribution", "residual", "exposures"]:
        assert k in decomp


def test_compute_factor_exposures_known_beta():
    """With returns = Mkt-RF, expect beta_mkt ≈ 1.0, others ≈ 0."""
    rng = np.random.default_rng(7)
    idx = pd.date_range("2020-01-01", periods=252, freq="B")
    mkt = pd.Series(rng.normal(0.0003, 0.01, 252), index=idx)
    smb = pd.Series(rng.normal(0.0001, 0.005, 252), index=idx)
    hml = pd.Series(rng.normal(0.0001, 0.005, 252), index=idx)
    rf  = pd.Series(np.full(252, 0.00005), index=idx)
    factors = pd.DataFrame({"Mkt-RF": mkt, "SMB": smb, "HML": hml, "RF": rf})
    # portfolio = pure market exposure + noise
    portfolio = mkt + rf + pd.Series(rng.normal(0, 0.001, 252), index=idx)
    result = compute_factor_exposures(portfolio, factors)
    assert abs(result["beta_mkt"] - 1.0) < 0.15
    assert abs(result["beta_smb"]) < 0.3
    assert abs(result["beta_hml"]) < 0.3
    assert result["r_squared"] > 0.8
