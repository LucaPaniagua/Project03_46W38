"""Comparison is the file to used automatice the models working with the same
values and compare de results with that"""

import pandas as pd
import matplotlib.pyplot as plt

from windforecast.metrics import mae, mse, rmse


class ModelComparison:
    """ "Model comparison it a class that compare the different models between
    and help you to brings an idea what it's precise"""

    def __init__(
        self,
        site,
        models,
        test_start="2021-01-01",
        test_end="2021-12-31",
        horizon=1,
    ):
        """Docstring"""
        self.site = site
        self.models = models
        self.X_train, self.X_test, self.y_train, self.y_test = (
            site.train_test_split(test_start, test_end, horizon)
        )
        self.prediction = {}
        self.results = None

    def run(self):
        """Train every model, forecast the test period and compare them

        Returns
        ----------
        pd.Dataframe
            One row per model with its MSE, MAE and RMSE

        """

        rows = []
        for model in self.models:
            model.fit(self.X_train, self.y_train)
            y_pred = model.predict(self.X_test)
            self.prediction[model.name] = y_pred
            rows.append(
                {
                    "model": model.name,
                    "MSE": mse(self.y_test, y_pred),
                    "MAE": mae(self.y_test, y_pred),
                    "RMSE": rmse(self.y_test, y_pred),
                }
            )
        self.results = pd.DataFrame(rows).set_index("model")
        return self.results

    def plot_prediction(self, model_name, start, end):
        """Plot the forecast of one model against the real power.

        Parameters
        ----------
        model_name : str
            Name of a model in the comparison, e.g. "Linear regression".
        start, end : str
            First and last day of the plotted period, inside the test period.

        Returns
        -------
        fig : matplotlib.figure.Figure
            The figure with the plot.
        ax : matplotlib.axes.Axes
            The axes with the real and forecast lines.
        """

        if self.results is None:
            raise ValueError("Run the comparison with run() first")

        if model_name not in self.prediction:
            raise ValueError(
                f"Unkown model '{model_name}',"
                f" Use on of {list(self.prediction)}"
            )

        predicted = pd.Series(
            self.prediction[model_name], index=self.y_test.index
        )
        real = self.y_test.loc[start:end]
        predicted = predicted.loc[start:end]

        if real.empty:
            raise ValueError(f"No test data between {start} and {end}")

        fig, ax = plt.subplots(figsize=(12, 6))
        real.plot(ax=ax, label="Real")
        predicted.plot(ax=ax, label=model_name)
        ax.set_xlabel("Time")
        ax.set_ylabel("Power [-]")
        ax.set_title(f"{model_name} forecast, site {self.site.site_index}")
        ax.legend()
        fig.tight_layout()

        return fig, ax
