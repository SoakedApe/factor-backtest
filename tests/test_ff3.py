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
