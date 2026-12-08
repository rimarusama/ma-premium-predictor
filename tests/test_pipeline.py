"""Data validation, features, models and export."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dealpremium.clean import DataError, load_deals, validate
from dealpremium.cli import predict_from_model
from dealpremium.export import build_model_json
from dealpremium.features import FEATURES, design_matrix, value_center_from
from dealpremium.models import cross_validate, fit_ols

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "deals_seed.csv"


@pytest.fixture(scope="module")
def deals():
    return load_deals(DATA, model_rows_only=True)


def test_seed_file_is_valid():
    raw = pd.read_csv(DATA)
    validate(raw)
    assert len(raw) >= 60
    assert raw["source_url"].str.startswith("http").all()


def test_validation_catches_bad_rows():
    raw = pd.read_csv(DATA).head(3).copy()
    raw.loc[0, "consideration"] = "bitcoin"
    raw.loc[1, "premium_pct"] = 999
    with pytest.raises(DataError) as e:
        validate(raw)
    assert "consideration" in str(e.value) and "premium_pct" in str(e.value)


def test_implied_reference_price(deals):
    splunk = deals.set_index("target").loc["Splunk"]
    assert splunk.implied_reference_price == pytest.approx(157 / 1.31, abs=0.01)


def test_design_matrix_matches_for_frame_and_dicts(deals):
    vc = value_center_from(deals)
    a = design_matrix(deals, vc)
    b = design_matrix(deals.to_dict("records"), vc)
    assert list(a.columns) == FEATURES
    pd.testing.assert_frame_equal(a, b)
    # one-hot groups never fire twice
    assert (a[["sector_biopharma", "sector_healthcare", "sector_other"]].sum(axis=1) <= 1).all()
    assert abs(np.median(a["log_value_c"])) < 1e-9


def test_ols_fits_and_cv_beats_naive(deals):
    res, _ = fit_ols(deals)
    assert len(res.params) == len(FEATURES) + 1
    cv = cross_validate(deals, n_repeats=3, seed=1)
    s = cv.summary
    assert s.loc["ols", "mae_pp"] < s.loc["baseline_median", "mae_pp"]
    assert cv.oof["pred_ols_pct"].notna().all()


def test_exported_model_reproduces_statsmodels(deals):
    res, vc = fit_ols(deals)
    cv = cross_validate(deals, n_repeats=2, seed=1)
    model = json.loads(json.dumps(build_model_json(deals, res, vc, cv)))
    X = design_matrix(deals, vc)
    sm_pred = 100 * np.expm1(res.predict(np.column_stack([np.ones(len(X)), X.to_numpy()])))
    for i, d in deals.head(15).iterrows():
        p = predict_from_model(model, sector_group=d.sector_group, buyer_type=d.buyer_type,
                               consideration=d.consideration, cvr=d.cvr, deal_value_bn=d.deal_value_bn,
                               high_rate_era=d.high_rate_era)
        assert p["premium_pct"] == pytest.approx(sm_pred[i], abs=0.01)
        assert p["low_pct"] < p["premium_pct"] < p["high_pct"]
