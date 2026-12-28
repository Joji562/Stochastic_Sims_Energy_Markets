# mcmc-diagnostics Specification

## Purpose

The MCMC diagnostics tell if the draws of a Markov chain sampler can be trusted: the effective sample size gives the number of independent draws that a chain is worth, and R-hat tells if several chains agree.

## Requirements

### Requirement: Effective sample size

The system SHALL provide `effective_sample_size(draws)` in `stochastic_sims_energy_markets.calibration`, for the 1-D draws of one parameter from one chain. With N draws, ρ_k the autocorrelation at lag k (from the autocovariance divided by N, with ρ_0 = 1) and Γ_m = ρ_(2m) + ρ_(2m+1) for m = 0, 1, …, the function SHALL add the Γ_m up to, and without, the first Γ_m ≤ 0 (the initial positive sequence of Geyer, 1992), or up to the last complete pair. It SHALL return N / (−1 + 2 Σ Γ_m) as a float. The system SHALL raise `InvalidParameterError` if `draws` is not 1-D, has fewer than 4 values, has a value that is not finite, or has a variance of 0.

#### Scenario: ESS of independent draws

- **WHEN** `effective_sample_size` gets 100000 independent standard normal draws (seed 20261228)
- **THEN** the result is between 90000 and 110000

#### Scenario: ESS of an AR(1) chain

- **WHEN** `effective_sample_size` gets 100000 values of y_(i+1) = 0.5 y_i + z_i with y_0 = 0 and standard normal z_i (seed 20261228)
- **THEN** the result is within 10 % of 100000 · (1 − 0.5)/(1 + 0.5)

#### Scenario: Invalid ESS input

- **WHEN** `effective_sample_size` gets 3 values, or a 2-D array, or values with a NaN, or 10 equal values
- **THEN** each call raises `InvalidParameterError`


<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->

---
### Requirement: Gelman-Rubin R-hat

The system SHALL provide `r_hat(chains)` in `stochastic_sims_energy_markets.calibration`, for a 2-D array with one row for each chain and one column for each draw of one parameter. With m chains of n draws, W the mean of the chain variances (1 degree of freedom less) and B = n times the variance of the chain means (1 degree of freedom less), the function SHALL return √(((n − 1)/n · W + B/n) / W) as a float. The system SHALL raise `InvalidParameterError` if `chains` is not 2-D, has fewer than 2 rows or fewer than 2 columns, has a value that is not finite, or has W = 0.

#### Scenario: Agreeing chains

- **WHEN** `r_hat` gets 4 chains of 10000 independent standard normal draws (seed 20261228)
- **THEN** the result is less than 1.01

#### Scenario: Hand-computed R-hat

- **WHEN** `r_hat` gets the chains (0, 1, 2) and (3, 4, 5)
- **THEN** the result is √((2/3 · 1 + 13.5/3) / 1) = √(31/6), to a relative tolerance of 1e-12

#### Scenario: Chains that do not agree

- **WHEN** `r_hat` gets 4 chains of 1000 independent standard normal draws (seed 20261228), with 3 added to the last chain
- **THEN** the result is greater than 1.2

#### Scenario: Invalid R-hat input

- **WHEN** `r_hat` gets a 1-D array, or 1 chain of 10 draws, or 3 chains of 1 draw, or values with an inf, or 2 chains of 5 equal values
- **THEN** each call raises `InvalidParameterError`

<!-- @trace
source: 01-add-heston-mcmc
updated: 2026-12-28
code:
  - src/stochastic_sims_energy_markets/calibration/__init__.py
  - src/stochastic_sims_energy_markets/calibration/_gibbs.py
  - src/stochastic_sims_energy_markets/calibration/diagnostics.py
  - src/stochastic_sims_energy_markets/calibration/heston_mcmc.py
tests:
  - tests/calibration/test_diagnostics.py
  - tests/calibration/test_gibbs.py
  - tests/calibration/test_heston_mcmc.py
-->