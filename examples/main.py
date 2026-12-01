"""Demonstration of the windforecast package (46W38, Project 3).

The script shows, step by step, how each functional requirement is
used, and saves the figures and result tables in the outputs folder.

Run it from any folder with:
    python examples/main.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

from windforecast.comparison import ModelComparison
from windforecast.data import WindSite
from windforecast.metrics import mae, mse, rmse
from windforecast.models import (
    LinearRegressionModel,
    PersistenceModel,
    RandomForestModel,
)

ROOT = Path(__file__).resolve().parent.parent
INPUT_DIR = ROOT / "inputs"
OUTPUT_DIR = ROOT / "outputs"


def main():
    """Run the demostration of the seven funtional requirements"""
    OUTPUT_DIR.mkdir(exist_ok=True)

    # Req 1: add site (con input_dir=INPUT_DIR) and print
    print("=== Requirement 1: Load and parse the input data")
    site = WindSite(1, input_dir=INPUT_DIR)
    print(site)
    print(site.data.head())

    # Req 2: plot variable in a period and save the figure
    print("\n=== Requirement 2: plot variable in a period ===")
    fig, _ = site.plot_variable("Power", "2019-03-01", "2019-03-07")
    fig.savefig(OUTPUT_DIR / "site_power_2019-03.png")
    plt.close(fig)
    print("Saved outputs/site_power_2019-03.png")

    # Req 3: calculate MSE, MAE and RMSE for a small example and print them
    print("\n=== Requirement 3: MSE, MAE and RMSE ===")
    y_true = [0.5, 0.6, 0.8]
    y_pred = [0.5, 0.5, 0.5]
    print(f"Real values: {y_true}, forecast: {y_pred}")
    print(f"MSE = {mse(y_true, y_pred):.4f}")
    print(f"MAE = {mae(y_true, y_pred):.4f}")
    print(f"RMSE = {rmse(y_true, y_pred):.4f}")

    # Req 4: perform the split and print the size of train and test
    print("\n=== Requirement 4: split train/test ===")
    X_train, X_test, _, _ = site.train_test_split()
    print(f"Train size: {len(X_train)} hours, up to {X_train.index.max()}")
    print(
        f"Test size: {len(X_test)} hours, "
        f"from {X_test.index.min()} to {X_test.index.max()}"
    )
    print(f"Features: {list(X_train.columns)}")

    # Req 5, 6 and 7: for each site from 1 to 4:
    print("\n=== Requirement 5, 6 and 7: compare models ===")
    for site_index in WindSite.VALID_SITE_INDEX:
        site = WindSite(site_index, input_dir=INPUT_DIR)
        models = [
            PersistenceModel(),
            LinearRegressionModel(),
            RandomForestModel(),
        ]
        comparison = ModelComparison(site, models)
        results = comparison.run()

        print(f"\n=== Site {site_index} (test period: 2021)===")
        print(results.round(5))
        results.to_csv(OUTPUT_DIR / f"results_site{site_index}.csv")

        best_model = results["RMSE"].idxmin()
        print(f"Best model: {best_model}")
        fig, _ = comparison.plot_prediction(
            best_model, "2021-03-01", "2021-03-07"
        )
        fig.savefig(OUTPUT_DIR / f"site{site_index}_prediction.png")
        plt.close(fig)

    print(f"\nAll done! Results saved in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
