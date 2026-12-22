"""Code shared by the notebooks of the Winterthur rent-gap project.

Contents, in order: where the files are; the panel's dimensions and the sample design;
the inputs of each model; the forecasting models (ridge, random forest, boosting) and the
Gaussian process; and three small writers, for the numbers, tables and figures that the
paper uses.

Written with Claude Code (Anthropic); see the declaration in the paper's appendix.
"""

import json
from itertools import product
from pathlib import Path

import matplotlib as mpl
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.linear_model import Ridge

# Files ---------------------------------------------------------------------------------------

CODE_DIR = Path(__file__).resolve().parent
REPO = CODE_DIR.parent
RAW = REPO / "data/raw"
PROCESSED = REPO / "data/processed"
RESULTS = REPO / "results"
TABLES = REPO / "results/tables"
FIGURES = REPO / "figures"
PANEL_FILE = PROCESSED / "panel.csv"

SEED = 2026

# Dimensions of the panel -------------------------------------------------------------------

# The seven districts (Stadtkreise) of Winterthur, in the order the city numbers them.
DISTRICTS = ["Stadt", "Oberwinterthur", "Seen", "Töss", "Veltheim", "Wülflingen", "Mattenbach"]
# Flats in the listings data: older stock vs. new or as-new ("neuwertig").
AGES = {"Wohnungen Altbestand": "older", "Neuwertige Wohnungen": "new"}
# The three things modelled, each in its own unit.
TARGETS = {
    "log_rent": "Log asking rent (CHF per m$^2$ per year)",
    "log_price": "Log asking price (CHF per m$^2$)",
    "gross_yield": "Gross rental yield (%)",
}
TARGET_LABELS = {"log_rent": "Asking rent", "log_price": "Asking price", "gross_yield": "Gross yield"}

FIRST_YEAR, LAST_TRAIN_YEAR, LAST_YEAR = 2016, 2022, 2024
TEST_YEARS = list(range(LAST_TRAIN_YEAR + 1, LAST_YEAR + 1))
# Each validation year is forecast by a model that has seen only the years before it.
VALIDATION_YEARS = list(range(2019, LAST_TRAIN_YEAR + 1))


def rows_with(panel, target):
    """The panel rows where `target` is observed (a few small cells have no price)."""
    return panel.dropna(subset=[target]).reset_index(drop=True)


def report_scale(target):
    """Errors in log points are reported x100 (about per cent); the yield is already in %."""
    return 100.0 if target.startswith("log_") else 1.0


def last_value_forecast(data, target, origin):
    """Benchmark: each cell keeps its latest value up to and including year `origin`."""
    history = data[data["year"] <= origin].sort_values("year")
    return history.groupby(["district", "age"])[target].last().rename("pred").reset_index()


# Inputs ------------------------------------------------------------------------------------

CATEGORICAL = ["district", "age"]
TREND = ["year"]
RATES = ["mortgage5", "bond10"]
VACANCY = ["vacancy"]
FEATURE_SETS = {"trend": TREND, "trend+rates": TREND + RATES, "trend+vacancy": TREND + VACANCY}
SET_LABELS = {"trend": "Trend only", "trend+rates": "Trend + rates", "trend+vacancy": "Trend + vacancy"}

def learn_levels(data):
    """The levels of district and flat age in `data`, alphabetically: one 0/1 column each."""
    return {col: sorted(data[col].unique()) for col in CATEGORICAL}


def design_matrix(data, numeric, centre, spread, levels):
    """The numeric inputs, standardised with `centre` and `spread`, followed by one indicator
    per level of district and flat age (a level not in `levels` gets no column)."""
    columns = [(data[numeric].to_numpy(dtype=float) - centre) / spread]
    for col in CATEGORICAL:
        values = data[col].to_numpy()
        columns.append(np.column_stack([values == level for level in levels[col]]).astype(float))
    return np.hstack(columns)


# Forecasting models ------------------------------------------------------------------------

MODEL_LABELS = {
    "last_value": "Last value",
    "ridge": "Ridge",
    "random_forest": "Random forest",
    "boosting": "Boosting",
    "gp": "Gaussian process",
}
MODELS = ["ridge", "random_forest", "boosting"]

# Hyperparameter grids searched by cross-validation. They are small on purpose: with 42 to 98
# training rows and seven years there is more room to overfit the validation years than to
# gain from a fine search. The trees stay shallow, with leaves small enough to separate cells
# (boosting's default minimum leaf of 20 rows would leave it almost nothing to split).
GRIDS = {
    "ridge": {"alpha": [float(a) for a in np.logspace(-3, 2, 11)]},
    "random_forest": {"max_depth": [3, 6, None], "min_samples_leaf": [1, 3, 6],
                      "max_features": [0.5, 1.0]},
    "boosting": {"learning_rate": [0.05, 0.1], "max_depth": [2, 3], "max_iter": [100, 300],
                 "min_samples_leaf": [3, 6]},
}


def candidate_settings(kind):
    """Every combination in the model's grid, the last setting varying fastest.

    The order matters: when two settings tie in cross-validation, the first one is kept.
    """
    names, choices = zip(*GRIDS[kind].items())
    return [dict(zip(names, combination)) for combination in product(*choices)]


class Forecaster:
    """One model (`kind`) on one set of numeric inputs plus the cell indicators.

    The numeric inputs are standardised with the mean and population standard deviation of
    the rows the model is fitted on, and the indicator columns are those of the levels seen
    there, so nothing about the forecast years leaks in. The trees
    are unaffected by this; for ridge it puts all inputs on the same footing for the penalty.
    """

    def __init__(self, kind, numeric, settings, seed=SEED):
        self.kind, self.numeric, self.settings, self.seed = kind, list(numeric), dict(settings), seed

    def _new_estimator(self):
        if self.kind == "ridge":
            return Ridge(**self.settings)
        if self.kind == "random_forest":
            return RandomForestRegressor(n_estimators=300, random_state=self.seed, **self.settings)
        if self.kind == "boosting":
            return HistGradientBoostingRegressor(random_state=self.seed, **self.settings)
        raise ValueError(f"unknown model {self.kind!r}")

    def fit(self, data, target):
        values = data[self.numeric].to_numpy(dtype=float)
        self.centre_ = values.mean(axis=0)
        self.spread_ = np.where(values.std(axis=0) > 0, values.std(axis=0), 1.0)
        self.levels_ = learn_levels(data)
        self.estimator_ = self._new_estimator().fit(self._matrix(data), data[target].to_numpy())
        return self

    def _matrix(self, data):
        return design_matrix(data, self.numeric, self.centre_, self.spread_, self.levels_)

    def predict(self, data):
        return self.estimator_.predict(self._matrix(data))

    def input_coefficients(self):
        """Ridge only: the coefficient of each numeric input, per standard deviation."""
        return dict(zip(self.numeric, self.estimator_.coef_[: len(self.numeric)]))


def chosen_settings():
    """What 04_models chose: {model: {target: {input set: {"settings", "cv_rmse"}}}}."""
    return json.loads((RESULTS / "chosen_settings.json").read_text(encoding="utf-8"))


class TrendGP:
    """A Gaussian process on top of a linear base, as in the proposal.

    1. A ridge base (cell levels and a common linear trend in the year) is fitted first, so
       the GP does not have to learn the trend, which it could not extrapolate.
    2. A GP with an anisotropic RBF kernel models what is left. Its inputs are the numeric
       inputs given (the year, or the rates, or the vacancy rate) and the district and
       flat-age indicators, so the deviation from the trend can differ between cells.
    3. The noise of each observation is the sampling noise of the median it comes from
       (`noise_var`, from the number of listings and the interquartile range), plus a
       common nugget that is estimated.
    """

    def __init__(self, numeric, base_alpha=1.0, seed=SEED):
        self.numeric, self.base_alpha, self.seed = list(numeric), base_alpha, seed

    def _matrix(self, data):
        return design_matrix(data, self.numeric, self.centre_, self.spread_, self.levels_)

    def fit(self, data, target, noise_var):
        self.base_ = Forecaster("ridge", TREND, {"alpha": self.base_alpha}).fit(data, target)
        resid = data[target].to_numpy() - self.base_.predict(data)
        values = data[self.numeric].to_numpy(dtype=float)
        self.centre_, self.spread_ = values.mean(axis=0), values.std(axis=0)
        self.levels_ = learn_levels(data)
        X = self._matrix(data)
        kernel = (ConstantKernel(np.var(resid), (1e-6, 1e2))
                  * RBF(length_scale=np.ones(X.shape[1]), length_scale_bounds=(1e-2, 1e3))
                  + WhiteKernel(1e-2 * np.var(resid), (1e-8, 1e1)))
        self.gp_ = GaussianProcessRegressor(kernel=kernel, alpha=np.asarray(noise_var),
                                            n_restarts_optimizer=5, random_state=self.seed)
        self.gp_.fit(X, resid)
        return self

    def predict(self, data, return_std=False):
        mean, sd = self.gp_.predict(self._matrix(data), return_std=True)
        mean = mean + self.base_.predict(data)
        return (mean, sd) if return_std else mean

    def length_scales(self):
        """Fitted RBF length scales of the numeric inputs, by name."""
        scales = np.atleast_1d(self.gp_.kernel_.k1.k2.length_scale)
        return dict(zip(self.numeric, scales[: len(self.numeric)]))


# Outputs for the paper -----------------------------------------------------------------------

class PaperNumbers:
    """results/numbers.json, the single place for every number quoted in the paper's text.

    Use it like a dictionary: `numbers["panel_rows"] = 126` stores the value at once, so a
    notebook that stops half-way still leaves the numbers it got to.
    """

    path = RESULTS / "numbers.json"

    def __setitem__(self, key, value):
        stored = json.loads(self.path.read_text(encoding="utf-8")) if self.path.exists() else {}
        stored[key] = value
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(stored, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
                             encoding="utf-8")


def latex_table(df, name, caption, label, digits=2, formats=None, size="small", colsep="4pt"):
    """Write `df` to results/tables/<name>.tex with pandas' Styler, for \\input in the paper.

    `formats` maps a column to a format string that overrides `digits`; `size` is the LaTeX
    type size of the table and `colsep` the space on each side of a column.
    """
    styler = (df.style
              # Smaller type and narrower columns, so that the wide tables fit the text width.
              .set_table_styles([{"selector": size, "props": ":;"},
                                 {"selector": "setlength", "props": f":{{\\tabcolsep}}{{{colsep}}};"}])
              .format(precision=digits, na_rep="--", escape="latex", formatter=formats)
              .format_index(escape="latex", axis=0)
              .format_index(escape="latex", axis=1))
    tex = styler.to_latex(caption=caption, label=f"tab:{label}", position="htbp",
                          position_float="centering", hrules=True,
                          multirow_align="naive", multicol_align="c")
    TABLES.mkdir(exist_ok=True, parents=True)
    (TABLES / f"{name}.tex").write_text(tex, encoding="utf-8")


# One colour per model and per input set (matplotlib's default "tab" colours).
PALETTE = {"ridge": "tab:blue", "random_forest": "tab:green", "boosting": "tab:purple",
           "gp": "tab:red", "last_value": "tab:gray",
           "trend": "tab:blue", "trend+rates": "tab:orange", "trend+vacancy": "tab:green",
           "train": "tab:blue", "test": "tab:red", "older": "tab:blue", "new": "tab:orange"}


def use_figure_style():
    """seaborn's 'whitegrid' look from matplotlib's style library, in small print."""
    mpl.style.use(["seaborn-v0_8-whitegrid", "seaborn-v0_8-paper"])
    mpl.rcParams.update({"savefig.dpi": 250, "savefig.bbox": "tight", "legend.frameon": False})


def export_figure(fig, name):
    """figures/<name>.pdf for the paper and .png for the slides and README.

    The files carry no creation date, so an unchanged figure gives an unchanged file.
    """
    FIGURES.mkdir(exist_ok=True)
    for suffix, no_stamp in (("pdf", {"CreationDate": None}), ("png", {"Software": None})):
        fig.savefig(FIGURES / f"{name}.{suffix}", metadata=no_stamp)
