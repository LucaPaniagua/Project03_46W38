# Project03_46W38 – Wind power forecasting

`windforecast` is a small Python package that forecasts the power output of a
wind site one hour ahead. It loads hourly measurements for four sites,
builds features, trains three forecasting models and compares them on a
held-out year (2021) with MSE, MAE and RMSE.

DTU course 46W38, Project 3.
Author: Luca Paniagua.

## Results

RMSE on the test year 2021 (power is normalised, 0–1):

| Site | Persistence | Linear regression | Random forest |
| ---- | ----------- | ----------------- | ------------- |
| 1    | 0.03672     | **0.03556**       | 0.03689       |
| 2    | 0.02948     | **0.02927**       | 0.03040       |
| 3    | 0.03389     | **0.03373**       | 0.03439       |
| 4    | 0.02921     | **0.02869**       | 0.02990       |

Linear regression has the lowest RMSE at every site, but only 0.5–3.2 %
below persistence: with a lag-1 autocorrelation of about 0.99, the power one
hour ahead is very close to the current power.

## Repository structure

```
Project03_46W38/
├── examples/
│   └── main.py              # runs all functional requirements
├── inputs/                  # Location1.csv ... Location4.csv
├── outputs/                 # figures and tables written by main.py
├── src/
│   └── windforecast/
│       ├── data.py          # WindSite
│       ├── metrics.py       # mse, mae, rmse
│       ├── models.py        # ForecastModel and its subclasses
│       └── comparison.py    # ModelComparison
├── tests/                   # pytest test suite
├── pyproject.toml
└── README.md
```

## Architecture

The package is split by responsibility: one class handles the data, a family
of classes handles the forecasting, and one class runs the comparison.

```mermaid
classDiagram
    class WindSite {
        +site_index
        +path
        +data
        +plot_variable(variable_name, start, end)
        +make_features(horizon)
        +train_test_split(test_start, test_end, horizon)
    }
    class ForecastModel {
        <<abstract>>
        +name
        +fit(X_train, y_train)
        +predict(X)*
    }
    class PersistenceModel
    class LinearRegressionModel {
        +estimator
    }
    class RandomForestModel {
        +estimator
    }
    class ModelComparison {
        +site
        +models
        +results
        +run()
        +plot_prediction(model_name, start, end)
    }
    class metrics {
        <<module>>
        +mse(y_true, y_pred)
        +mae(y_true, y_pred)
        +rmse(y_true, y_pred)
    }

    ForecastModel <|-- PersistenceModel
    ForecastModel <|-- LinearRegressionModel
    ForecastModel <|-- RandomForestModel
    ModelComparison o-- WindSite : has a site
    ModelComparison o-- ForecastModel : has models
    ModelComparison ..> metrics : uses
```

Workflow: `WindSite` loads a CSV and returns train and test sets →
`ModelComparison` fits every model on the same split → each model predicts the
test year → `metrics` scores the predictions → the results table and plots
are saved to `outputs/`.

## Classes

### `WindSite` – `src/windforecast/data.py`

Represents one site. On creation it checks that the site index is 1–4 and
loads `inputs/Location<n>.csv` with the time column as a datetime index.

- `plot_variable(variable_name, start, end)` plots one variable over a
  period and returns `fig, ax`.
- `make_features(horizon=1)` returns the features X (wind speed at 10 m and
  100 m, current power, sine and cosine of the wind direction at 100 m) and
  the target y (power `horizon` hours ahead).
- `train_test_split(test_start, test_end, horizon)` splits chronologically:
  everything before `test_start` is training data, so no future information
  leaks into training.

Wind direction is encoded as sine and cosine so that 359° and 1° are close
to each other, instead of 358 units apart.

### `ForecastModel` – `src/windforecast/models.py`

Abstract base class that defines the interface every model follows: `fit`
and `predict`. Because `ModelComparison` only calls these two methods, a new
model can be added without changing the comparison code.

- `PersistenceModel`: predicts that the power in one hour equals the current
  power. Used as the baseline.
- `LinearRegressionModel`: wraps scikit-learn's `LinearRegression`.
- `RandomForestModel`: wraps scikit-learn's `RandomForestRegressor`
  (`random_state=0` for reproducible results).

### `ModelComparison` – `src/windforecast/comparison.py`

Takes a `WindSite` and a list of models, and splits the data once so that all
models are trained and tested on the same rows.

- `run()` fits each model, predicts the test period and returns a table with
  MSE, MAE and RMSE per model.
- `plot_prediction(model_name, start, end)` plots measured against
  predicted power for a chosen period.

### Metrics – `src/windforecast/metrics.py`

`mse`, `mae` and `rmse` take `(y_true, y_pred)`. They raise a `ValueError`
if the two arrays have different shapes, instead of letting NumPy
broadcasting return a wrong value.

## Installation

Requires Python 3.10 or newer.

```bash
git clone https://github.com/LucaPaniagua/Project03_46W38.git
cd Project03_46W38
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -e ".[dev]"
```

`-e` installs the package in editable mode, so changes in `src/` take effect
without reinstalling. `[dev]` adds the test and style tools.

## Usage

Run the full demonstration from the repository root:

```bash
python examples/main.py
```

It takes about 30 seconds and writes to `outputs/`:

- `site_power_2019-03.png` – power at site 1, first week of March 2019
- `results_site<n>.csv` – MSE, MAE and RMSE of each model for site n
- `site<n>_prediction.png` – best model against measured power, first week
  of March 2021

Minimal example:

```python
from windforecast.comparison import ModelComparison
from windforecast.data import WindSite
from windforecast.models import LinearRegressionModel, PersistenceModel

site = WindSite(1)
comparison = ModelComparison(site, [PersistenceModel(), LinearRegressionModel()])
print(comparison.run())
```

## Tests

```bash
pytest
pytest --cov=src tests/
```

29 tests, 100 % coverage of `src/`. Code is formatted with black (line
length 79) and checked with flake8 and pylint.

## AI assistance

This project was developed with the assistance of an AI tool and 
reviewed and edited by the author.

## License

MIT – see `LICENSE`.
