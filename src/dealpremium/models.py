"""Fit and evaluate premium models.

Target: log(1 + premium). Premiums are right-skewed (most deals land at
20-60%, a few biotech deals top 100%), and the log keeps those few deals from
dominating the fit. Predictions are converted back to percent.

Models compared with repeated k-fold cross-validation:
  * baseline_median  - always predict the training median premium
  * baseline_sector  - predict the training median for the target's sector
  * ols              - linear regression on the features in features.py
  * gbm              - gradient-boosted trees on the same features
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import RepeatedKFold

from .features import FEATURES, design_matrix, value_center_from

MODEL_NAMES = ["baseline_median", "baseline_sector", "ols", "gbm"]


def to_pct(log_premium):
    return 100 * np.expm1(log_premium)


def make_gbm(seed: int = 0) -> GradientBoostingRegressor:
    # Shallow trees, slow learning rate and subsampling: with ~70 deals,
    # anything more flexible memorises the training set.
    return GradientBoostingRegressor(
        n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
        min_samples_leaf=4, random_state=seed,
    )


def fit_ols(df: pd.DataFrame, value_center: float | None = None, robust: bool = True):
    """Fit OLS. Robust (HC3) standard errors for the reported model; plain fit inside CV,
    where only the predictions are used."""
    vc = value_center_from(df) if value_center is None else value_center
    X = sm.add_constant(design_matrix(df, vc), has_constant="add")
    model = sm.OLS(df["log_premium"].to_numpy(), X)
    res = model.fit(cov_type="HC3") if robust else model.fit()
    return res, vc


def _predict_ols(res, df: pd.DataFrame, vc: float) -> np.ndarray:
    X = sm.add_constant(design_matrix(df, vc), has_constant="add")
    return np.asarray(res.predict(X))


@dataclass
class CVResult:
    summary: pd.DataFrame     # one row per model: mean and spread across repeats
    oof: pd.DataFrame         # per-deal out-of-fold predictions averaged over repeats
    residuals: np.ndarray     # out-of-fold OLS residuals (log scale), all repeats pooled
    rank_deficient_folds: int = 0  # folds where a rare category was missing from training
    n_folds: int = 0


def cross_validate(df: pd.DataFrame, n_splits: int = 5, n_repeats: int = 20, seed: int = 7) -> CVResult:
    y = df["log_premium"].to_numpy()
    n = len(df)
    rkf = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)

    preds = {m: np.full((n_repeats, n), np.nan) for m in MODEL_NAMES}
    rank_deficient = 0
    for k, (tr, te) in enumerate(rkf.split(df)):
        rep = k // n_splits
        train, test = df.iloc[tr], df.iloc[te]

        preds["baseline_median"][rep, te] = np.median(train["log_premium"])

        sector_med = train.groupby("sector_group")["log_premium"].median()
        preds["baseline_sector"][rep, te] = (
            test["sector_group"].map(sector_med).fillna(np.median(train["log_premium"])).to_numpy()
        )

        # A rare category (e.g. the 4 mixed-consideration deals) can land entirely in the
        # test fold. OLS then falls back to the pseudo-inverse; we count those folds.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            res, vc = fit_ols(train, robust=False)
        rank_deficient += any("rank-deficient" in str(w.message) for w in caught)
        preds["ols"][rep, te] = _predict_ols(res, test, vc)

        gbm = make_gbm(seed + k)
        gbm.fit(design_matrix(train, vc), train["log_premium"])
        preds["gbm"][rep, te] = gbm.predict(design_matrix(test, vc))

    rows = []
    for m in MODEL_NAMES:
        p = preds[m]
        abs_err = np.abs(to_pct(p) - to_pct(y))          # error in premium points
        sse = ((p - y) ** 2).sum(axis=1)
        sst = ((y - y.mean()) ** 2).sum()
        r2 = 1 - sse / sst                                 # pooled out-of-fold R², per repeat
        mae = abs_err.mean(axis=1)
        rows.append({
            "model": m,
            "mae_pp": mae.mean(),
            "mae_pp_sd": mae.std(),
            "median_ae_pp": np.median(abs_err, axis=1).mean(),
            "r2_log": r2.mean(),
            "r2_log_sd": r2.std(),
        })
    summary = pd.DataFrame(rows).set_index("model")

    oof = pd.DataFrame({"deal_id": df["deal_id"].to_numpy()})
    for m in MODEL_NAMES:
        oof[f"pred_{m}_pct"] = to_pct(preds[m].mean(axis=0))
    residuals = (y[None, :] - preds["ols"]).ravel()
    return CVResult(summary=summary, oof=oof, residuals=residuals,
                    rank_deficient_folds=int(rank_deficient), n_folds=n_splits * n_repeats)


def coefficient_table(res) -> pd.DataFrame:
    ci = res.conf_int(alpha=0.05)
    tab = pd.DataFrame({
        "coef": res.params,
        "std_err": res.bse,
        "p_value": res.pvalues,
        "ci_low": ci.iloc[:, 0] if hasattr(ci, "iloc") else ci[:, 0],
        "ci_high": ci.iloc[:, 1] if hasattr(ci, "iloc") else ci[:, 1],
    })
    tab.index = ["const"] + FEATURES
    # exp(coef) - 1: the % change in (1 + premium) when the feature switches on
    tab["effect_pct"] = 100 * np.expm1(tab["coef"])
    return tab
