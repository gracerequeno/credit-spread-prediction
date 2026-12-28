# Corporate Credit Spread Prediction in JAX

Predicts corporate credit spreads (in basis points) from eight firm-level features, comparing a linear baseline against richer models with cross-validation. Everything, including the training loop, is written in JAX.

## Results

Mean cross-validated MSE (lower is better):

| Model | Mean CV MSE (bps²) |
|---|---|
| Linear baseline | 752.79 |
| **Expanded features** | **612.64** |
| Expanded features + ridge penalty | 614.84 |

The expanded-feature model reduced error by **19%** compared with the linear baseline. Adding a ridge penalty didn't improve on it, so the simpler expanded model was selected and refit on all development data to produce final predictions.

## Method

1. **Split and preprocess:** a seeded 80/20 train/validation split of the development data, then preprocessing of the eight features.
2. **Linear baseline:** a linear regression trained from scratch in JAX with a jitted update step, minibatches of 256 and the Adam optimizer (learning rate 0.01, 2,000 steps).
3. **Model comparison:** three models (linear; expanded with leverage², interest_coverage × liquidity and leverage × liquidity added; expanded + ridge) compared on the same cross-validation folds with fixed seeds, so the comparison is fair and reproducible.
4. **Refit and predict:** the selected model was refit on the full development set and used to predict the held-out test features.

## Tools

Python · JAX · Optax · NumPy · pandas · matplotlib

## Code and data

The code is not posted publicly because this was an individual graded course project; I'm happy to walk through it on request. The data was provided for the course and is not included.

*Course project (FIN 553), University of Illinois Urbana-Champaign, October 2026.*
