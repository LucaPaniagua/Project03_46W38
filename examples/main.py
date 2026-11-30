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

    # Requisito 1: cargar un sitio (con input_dir=INPUT_DIR) e imprimirlo
    print("=== Requirement 1: Load and parse the input data")
    site = WindSite(1, input_dir=INPUT_DIR)
    print(site)
    print(site.data.head())

    # Requisito 2: graficar una variable en un período y guardar la figura
    print("\n=== Requirement 2: plot variable in a period ===")
    fig, _ = site.plot_variable("Power", "2019-03-01", "2019-03-07")
    fig,savefig(OUTPUT_DIR/"site_power_2019-03.png")
    plt.close(fig)
    print("Saved outpts/site1_power_2019-03.png")

    # Requisito 3: calcular MSE, MAE y RMSE de un ejemplo pequeño e imprimirlos
    print("\n=== requirement 3: MSE, MAE and RMSE ===")
    y_true = [0.5, 0.6, 0.8]
    y_pred = [0.5, 0.5, 0.5]
    print(f"Real values: {y_true}, forecast: {y_pred}")
    print(f"MSE = {mse(y_true, y_pred):,4f}")
    print(f"MAE = {mae(y_true, y_pred): ,4f}")


    # Requisito 4: hacer el split e imprimir el tamaño de train y test

    # Requisitos 5, 6 y 7: para cada sitio del 1 al 4:
    #   - crear la comparación con los 3 modelos y ejecutarla
    #   - imprimir la tabla y guardarla en outputs/ como CSV
    #   - graficar el pronóstico del mejor modelo y guardar la figura


if __name__ == "__main__":
    main()