# factor-backtest

![Python](https://img.shields.io/badge/python-3.10+-blue.svg)
![License](https://img.shields.io/badge/license-MIT-green.svg)
![Tests](https://img.shields.io/badge/tests-passing-brightgreen.svg)

Fama-French 3-factor model for portfolio return attribution. Decomposes
a long-only equity portfolio return into alpha, market beta, size (SMB),
and value (HML) contributions.

## Factors

| Factor | Meaning |
|---|---|
| Mkt-RF | Excess market return (beta) |
| SMB | Small Minus Big — size premium |
| HML | High Minus Low — value premium |
| Alpha | Return unexplained by factors |

## Example

```python
from factors.ff3 import load_ff3_factors, compute_factor_exposures

factors = load_ff3_factors("2019-01-01", "2024-12-31")
exp     = compute_factor_exposures(portfolio_returns, factors)

# {'alpha': 0.024, 'beta_mkt': 1.12, 'beta_smb': -0.18, 'beta_hml': -0.31,
#  'r_squared': 0.94, 'n_obs': 1258}
```

Alpha of 2.4% annualised: the portfolio generated returns above what its
factor exposures alone would predict.

## Return decomposition

```python
from factors.attribution import decompose_returns

decomp = decompose_returns(portfolio_returns, factors)
# total: 18.5% = alpha 2.4% + market 11.2% + SMB 3.1% + HML 1.8% + residual 0%
```

## Data source

Ken French Data Library.
Accessed via `pandas-datareader`.

## Quick start

```bash
pip install -r requirements.txt
python -c "from factors.ff3 import load_ff3_factors; print(load_ff3_factors('2020-01-01','2021-01-01').head())"
```
