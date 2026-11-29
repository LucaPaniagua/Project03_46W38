"""Tests for the comparison module."""

import matplotlib.pyplot as plt
import pytest

from windforecast.comparison import ModelComparison
from windforecast.data import WindSite
from windforecast.models import PersistenceModel


def make_comparison():
    """Comparison of site 1 with the persistence model (fast to run)."""
    return ModelComparison(WindSite(1), [PersistenceModel()])


def test_run_returns_metrics_table():
    """run gives one row per model with the three metrics."""
    comparison = make_comparison()
    results = comparison.run()
    assert list(results.index) == ["Persistence"]
    assert list(results.columns) == ["MSE", "MAE", "RMSE"]
    assert results.loc["Persistence", "RMSE"] == pytest.approx(
        0.0367, abs=1e-4
    )


def test_plot_prediction_draws_real_and_forecast():
    """The plot has two lines (real and forecast) of one week each."""
    comparison = make_comparison()
    comparison.run()
    fig, ax = comparison.plot_prediction(
        "Persistence", "2021-03-01", "2021-03-07"
    )
    assert len(ax.lines) == 2
    assert len(ax.lines[0].get_xdata()) == 168
    assert len(ax.lines[1].get_xdata()) == 168
    plt.close(fig)


def test_plot_prediction_before_run_raises():
    """Plotting before run() raises a ValueError."""
    comparison = make_comparison()
    with pytest.raises(ValueError):
        comparison.plot_prediction("Persistence", "2021-03-01", "2021-03-07")


def test_plot_prediction_unknown_model_raises():
    """An unknown model name raises a ValueError."""
    comparison = make_comparison()
    comparison.run()
    with pytest.raises(ValueError):
        comparison.plot_prediction("Lineal", "2021-03-01", "2021-03-07")


def test_plot_prediction_outside_test_period_raises():
    """A period outside the test data raises a ValueError."""
    comparison = make_comparison()
    comparison.run()
    with pytest.raises(ValueError):
        comparison.plot_prediction("Persistence", "2019-03-01", "2019-03-07")
