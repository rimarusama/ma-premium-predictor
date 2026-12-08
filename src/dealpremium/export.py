"""Write the files the web app reads at runtime: model.json and deals.json."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from .clean import RATE_HIKE_START
from .features import FEATURE_LABELS, FEATURES
from .models import CVResult, coefficient_table, make_gbm
from .features import design_matrix


def _r(x, nd=4):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), nd)


def build_model_json(df: pd.DataFrame, res, value_center: float, cv: CVResult) -> dict:
    coefs = coefficient_table(res)
    q = np.quantile(cv.residuals, [0.10, 0.25, 0.50, 0.75, 0.90])

    gbm = make_gbm(0).fit(design_matrix(df, value_center), df["log_premium"])
    importances = dict(zip(FEATURES, gbm.feature_importances_))

    return {
        "schema": 1,
        "package_version": __version__,
        "trained_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "target": "log(1 + premium_pct/100)",
        "n_deals": int(len(df)),
        "date_range": [df["announce_date"].min().strftime("%Y-%m-%d"),
                       df["announce_date"].max().strftime("%Y-%m-%d")],
        "value_center_log": _r(value_center, 6),
        "value_center_bn": _r(float(np.exp(value_center)), 3),
        "value_range_bn": [_r(df["deal_value_bn"].min(), 3), _r(df["deal_value_bn"].max(), 3)],
        "rate_hike_start": RATE_HIKE_START.strftime("%Y-%m-%d"),
        "features": FEATURES,
        "feature_labels": FEATURE_LABELS,
        "intercept": _r(coefs.loc["const", "coef"], 6),
        "coefficients": {f: _r(coefs.loc[f, "coef"], 6) for f in FEATURES},
        "coef_table": [
            {"feature": f, "label": FEATURE_LABELS.get(f, "Intercept"),
             "coef": _r(r.coef, 4), "std_err": _r(r.std_err, 4), "p_value": _r(r.p_value, 4),
             "ci_low": _r(r.ci_low, 4), "ci_high": _r(r.ci_high, 4), "effect_pct": _r(r.effect_pct, 1)}
            for f, r in coefs.iterrows()
        ],
        "fit": {"r2_in_sample": _r(res.rsquared), "adj_r2": _r(res.rsquared_adj),
                "resid_sd_log": _r(float(np.sqrt(res.scale)))},
        "interval": {
            "method": "Out-of-fold OLS errors from repeated 5-fold CV; band = 10th to 90th percentile",
            "q10": _r(q[0]), "q25": _r(q[1]), "q50": _r(q[2]), "q75": _r(q[3]), "q90": _r(q[4]),
        },
        "cv": {m: {k: _r(v, 3) for k, v in row.items()} for m, row in cv.summary.iterrows()},
        "gbm_importance": {k: _r(v, 4) for k, v in importances.items()},
    }


def build_deals_json(df: pd.DataFrame, cv: CVResult) -> list[dict]:
    merged = df.merge(cv.oof, on="deal_id", how="left")
    keep = ["deal_id", "announce_date", "target", "acquirer", "sector", "sector_group", "buyer_type",
            "consideration", "cvr", "offer_price", "premium_pct", "premium_basis", "deal_value_bn",
            "use_in_model", "source_url", "notes", "pred_ols_pct", "pred_gbm_pct"]
    out = []
    for r in merged[keep].to_dict("records"):
        r["announce_date"] = pd.Timestamp(r["announce_date"]).strftime("%Y-%m-%d")
        for k, v in list(r.items()):
            if isinstance(v, float):
                r[k] = None if np.isnan(v) else round(v, 2)
            elif isinstance(v, (np.integer,)):
                r[k] = int(v)
        r["notes"] = r["notes"] or ""
        out.append(r)
    return out


def write_json(obj, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=1, ensure_ascii=False))
