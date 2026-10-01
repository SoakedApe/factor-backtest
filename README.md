# factor-backtest

[![CI](https://github.com/JanBoend/factor-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/JanBoend/factor-backtest/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)

Fama-French 3-factor attribution for a long-only equity portfolio: how much of the return is market beta, size, value, and how much is left over as alpha.

| Factor | Meaning |
|---|---|
| Mkt-RF | Excess market return (beta) |
| SMB | Small minus big — size premium |
| HML | High minus low — value premium |
| Alpha | Whatever the factors don't explain |

```python
from factors.ff3 import load_ff3_factors, compute_factor_exposures

factors = load_ff3_factors("2019-01-01", "2024-12-31")
exp     = compute_factor_exposures(portfolio_returns, factors)

# {'alpha': 0.024, 'beta_mkt': 1.12, 'beta_smb': -0.18, 'beta_hml': -0.31,
#  'r_squared': 0.94, 'n_obs': 1258}
```

2.4% annualised alpha here means the portfolio beat what its factor exposure alone would predict.

```python
from factors.attribution import decompose_returns

decomp = decompose_returns(portfolio_returns, factors)
# total: 18.5% = alpha 2.4% + market 11.2% + SMB 3.1% + HML 1.8% + residual 0%
```

Factor data comes from the Ken French Data Library via `pandas-datareader`.

## Run it

```bash
pip install -r requirements.txt
python -c "from factors.ff3 import load_ff3_factors; print(load_ff3_factors('2020-01-01','2021-01-01').head())"
```
