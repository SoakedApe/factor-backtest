# Changelog

## [1.1.0] - 2025-04-01
- Add `rolling_alpha` for 12-month rolling Fama-French alpha
- Add index alignment guard in `compute_factor_exposures`
- Add offline unit test with synthetic factor data

## [1.0.0] - 2025-01-20
- Initial release: Fama-French 3-factor model via Ken French Data Library
- OLS regression with alpha, betas, t-stats, p-values, R²
- Return decomposition: alpha + Mkt-RF + SMB + HML + residual
