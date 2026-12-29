# Stochastic simulations for energy markets

[![CI](https://github.com/Joji562/Stochastic_Sims_Energy_Markets/actions/workflows/ci.yml/badge.svg)](https://github.com/Joji562/Stochastic_Sims_Energy_Markets/actions/workflows/ci.yml)

A typed and tested Python library that simulates energy prices and calibrates the models to market data.
It contains six stochastic models, one shared simulation engine and the calibration code for each model.
The example calibrates all six models to WTI crude oil futures from 2010 to 2024.
The Heston models also have a Bayesian MCMC fit, with the diagnostics of the chains.

**Start here:** [the examples notebook](examples/simulation_and_calibration.ipynb) shows the equations, the fits, the diagnostics and the limits of each model.

![Simulated paths of the mean-reverting jump model](docs/images/mean_reverting_jump_paths.png)

*Paths of the mean-reverting jump model with example parameters: the price jumps, then returns to its level.*

## Models

| Model | Main property | Simulation | Calibration |
|---|---|---|---|
| Schwartz one-factor | Mean reversion | Exact | Kalman filter and maximum likelihood on the futures curve |
| Schwartz-Smith two-factor | Short-term deviation and long-term level | Exact | Kalman filter and maximum likelihood on the futures curve |
| Merton | Jumps | Exact | Maximum likelihood (Poisson mixture) |
| Mean-reverting jump diffusion (MRJD) | Mean reversion and jumps | Euler | Maximum likelihood (Poisson mixture) |
| Heston, with mean reversion | Stochastic volatility | Euler | Two-stage estimator, or Bayesian MCMC |
| Heston with jumps | Stochastic volatility, mean reversion and jumps | Euler | Jump detection, then the two-stage estimator, or Bayesian MCMC |

The Bayesian MCMC fit is a Gibbs sampler (Eraker, Johannes and Polson, 2003). It estimates the hidden variance path, the jumps and the parameters together, and gives draws from their joint posterior distribution.
The effective sample size and the Gelman-Rubin R-hat show if the chains have mixed.

The two Schwartz models also give futures prices in closed form, with the market price of risk.

## Results on WTI crude oil

The data is the daily price of the NYMEX contracts 1 to 4 from the U.S. Energy Information Administration (EIA).
The Schwartz models use 744 weekly futures curves. The other models use 3597 daily prices of contract 1.

- **Two factors describe the futures curve much better than one.** The log-likelihood increases from 7204 to 9454, with three more parameters.
- **The short-term deviations decay quickly.** In the Schwartz-Smith fit, half of a deviation disappears in approximately 10 weeks.
- **Jumps are important for daily returns.** The log-likelihood increases from 7776 for a geometric Brownian motion to 8591 for Merton.
- **Mean reversion adds only a little to Merton on oil.** The AIC of the MRJD model is 4.5 lower, and the half-life is approximately one year.
- **The MCMC fit removes the bias of the two-stage Heston estimator.** The volatility of the variance decreases from 2.38 to 0.93, and the Feller condition is met. The MCMC fit finds approximately 20 jumps; the two-stage fit flags 25.
- **The choice of model changes the risk.** The 95 % quantile of the price after one year is between 101 and 174 $/bbl.

![The filtered factors of the Schwartz-Smith model](docs/images/schwartz_smith_factors.png)

*The Kalman filter divides the WTI price into a long-term level and a short-term deviation.*

![The variance path and the jump probability of the MCMC fit](docs/images/mcmc_variance_and_jumps.png)

*The MCMC fit of Heston with jumps: the posterior mean of the hidden variance, and the probability of a jump on each day.*

![The price after one year for the calibrated models](docs/images/price_after_one_year.png)

*The price distribution one year after the last date of the data (5 April 2024). "Heston with jumps (MCMC)" mixes the paths of 200 posterior draws, so it includes the uncertainty of the parameters.*

## Quick start

You must have [uv](https://docs.astral.sh/uv/). It installs Python 3.13 if necessary.

```
git clone https://github.com/Joji562/Stochastic_Sims_Energy_Markets.git
cd Stochastic_Sims_Energy_Markets
uv sync
```

This example simulates 10 000 paths of one year and compares the mean with the exact value:

```python
import math

import numpy as np

from stochastic_sims_energy_markets.models import (
    CompoundPoissonJumps,
    MeanRevertingJump,
    MeanRevertingJumpParams,
    NormalJumpSizes,
)
from stochastic_sims_energy_markets.simulation import Scheme, TimeGrid, simulate

model = MeanRevertingJump(
    MeanRevertingJumpParams(s0=60.0, kappa=10.0, alpha=math.log(60.0), sigma=0.3),
    jumps=CompoundPoissonJumps(intensity=6.0, sizes=NormalJumpSizes(mean=0.2, std=0.1)),
)
result = simulate(
    model,
    TimeGrid.uniform(horizon=1.0, n_steps=252),
    n_paths=10_000,
    scheme=Scheme.EULER,
    rng=np.random.default_rng(42),
)

print(result.prices.shape)  # (10000, 253)
print(np.log(result.prices[:, -1]).mean(), model.mean_log_price(1.0))
```

### Run the notebook

1. Get a free [EIA API key](https://www.eia.gov/opendata/).
2. Write `EIA_API_KEY=<your key>` in a file with the name `.env` in the root of the repository.
3. Start Jupyter:

```
uv run --env-file .env --group examples jupyter lab
```

## Design

| Package | Content |
|---|---|
| `simulation` | The engine, the time grid and the abstract class `StochasticProcess` |
| `models` | The six models and the jump size distributions |
| `calibration` | The Kalman filter, the maximum likelihood fit with standard errors, the two-stage estimators, the MCMC sampler and the MCMC diagnostics |
| `market` | The futures panel, the weekly samples and the WTI contract calendar |
| `external` | The EIA loader, the only package that accepts untyped data |

- **One engine for all models.** A new model defines its drift, its diffusion and its price. It gets the Euler step from the base class.
- **Jumps are a separate part.** The three jump models use the same compound Poisson class, with normal or exponential jump sizes.
- **Results are reproducible.** The caller supplies the random number generator.

## Quality

The library has almost 500 tests. They include comparisons of simulated moments with exact formulas, and fits that must recover known parameters.
CI checks the format, the lint rules, the types (mypy strict, without `Any` outside `external`), the cognitive complexity and the tests.

```
uv run pytest
```

The specification and the design of each change are in [docs/spectra](docs/spectra).

## Limits

- The calibration uses oil data only. The models are not calibrated to power prices.
- All six models use the log price, so they cannot give negative prices. Power markets also need seasonality and faster decay for spikes.
- The two-stage Heston estimator has a known bias: the volatility of the variance is too high. In the WTI fit, the Feller condition is not met.
- The MCMC chains mix slowly for the volatility of the variance: 160 000 draws are worth only approximately 83 independent draws. All the chains start at the two-stage fit.
- The returns on the roll days of contract 1 are not corrected, so some jumps can be roll steps.
- Some measurement errors of the Schwartz fits are at their lower limit. The standard errors of these values are not reliable.
- The diagnostics are in-sample. There is no out-of-sample test.
- The EIA futures series end on 5 April 2024.

## Next steps

1. Calibrate a model with seasonality and spikes to European day-ahead power prices.
2. Add an out-of-sample comparison of the models.
3. Make the MCMC chains mix faster, with a step that moves the volatility of the variance and the variance path together.

## References

- Schwartz, E. S. (1997). The stochastic behavior of commodity prices. *Journal of Finance*, 52(3).
- Schwartz, E. S. and Smith, J. E. (2000). Short-term variations and long-term dynamics in commodity prices. *Management Science*, 46(7).
- Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. *Journal of Financial Economics*, 3(1-2).
- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies*, 6(2).
- Eraker, B., Johannes, M. and Polson, N. (2003). The impact of jumps in volatility and returns. *Journal of Finance*, 58(3).
