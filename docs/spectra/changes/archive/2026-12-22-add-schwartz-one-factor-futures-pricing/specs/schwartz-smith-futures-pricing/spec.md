## MODIFIED Requirements

### Requirement: Closed-form Schwartz-Smith futures price

`SchwartzSmith.futures_price(state, *, tau)` SHALL return, for each path of `state` (shape (n_paths, 2)), the futures price `exp(e^(−kappa·tau)·χ + ξ + A(tau))` with:

`A(tau) = (mu_xi − lambda_xi)·tau − (1 − e^(−kappa·tau))·lambda_chi/kappa + ½·[(1 − e^(−2·kappa·tau))·sigma_chi²/(2·kappa) + sigma_xi²·tau + 2·(1 − e^(−kappa·tau))·rho·sigma_chi·sigma_xi/kappa]`

`tau` is the time to maturity in years. The result SHALL have the shape (n_paths,). The method SHALL raise `InvalidParameterError` if `tau` is less than 0 or not finite, and the error message SHALL contain `tau`.

#### Scenario: Known futures prices

- **WHEN** `futures_price` is called with the state `[[0.2, 4.0]]` for the valid parameters and for the priced parameters (`lambda_chi=0.1`, `lambda_xi=0.01`)
- **THEN** the values agree with the table to 6 decimal places

##### Example: three maturities

| tau | valid parameters | priced parameters |
| --- | ---------------- | ----------------- |
| 0 | 66.686331 | 66.686331 |
| 1 | 60.771508 | 57.130021 |
| 10 | 84.478753 | 71.509722 |

#### Scenario: One futures price for each path

- **WHEN** `futures_price` is called with the priced parameters, the state `[[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]]` and `tau=1.0`
- **THEN** the result has the shape (3,) and agrees with `[57.130021, 18.383465, 148.517634]` to 6 decimal places

#### Scenario: Futures price at maturity is the spot price

- **WHEN** `futures_price` is called with `tau=0.0` and the state `[[0.2, 4.0], [-0.4, 3.0], [0.0, 5.0]]`, for the priced parameters
- **THEN** the result equals `price` of the same state to a relative tolerance of 1e-12

#### Scenario: Futures price agrees with log-normal moments

- **WHEN** `futures_price` is called with the state `[[chi0, xi0]]` and `tau` equal to 0.5, 1 and 10, for the priced parameters
- **THEN** each result equals `exp(mean_log_price(tau) + variance_log_price(tau)/2)` to a relative tolerance of 1e-12

#### Scenario: Invalid maturity is rejected

- **WHEN** `futures_price` is called with `tau` equal to `-1.0`, `nan` or `inf`
- **THEN** the system raises `InvalidParameterError`, and the message contains `tau`
