"""Turn deals into the numeric matrix the models use.

The same encoding is re-implemented in the web app (app/index.html, the
`model-core` script), and tests/test_parity.py checks the two agree.
"""

from __future__ import annotations

from typing import Iterable, Mapping

import numpy as np
import pandas as pd

# Baselines (left out of the matrix): sector "tech", buyer "strategic",
# consideration "cash", no CVR, announced before the 2022 rate hikes.
FEATURES = [
    "sector_biopharma",
    "sector_healthcare",
    "sector_other",
    "buyer_financial",
    "consideration_stock",
    "consideration_mixed",
    "has_cvr",
    "log_value_c",       # log(deal value in $bn), centred on the training median
    "high_rate_era",
]
# Not a feature: premium_basis. Only 2 deals quote the premium against a multi-day
# average, too few to estimate a separate effect. The basis is kept in the data
# so you can filter or re-fit once the scraper adds more deals.

FEATURE_LABELS = {
    "sector_biopharma": "Target is biopharma (vs tech)",
    "sector_healthcare": "Target is other healthcare (vs tech)",
    "sector_other": "Target is financials / energy / consumer (vs tech)",
    "buyer_financial": "Buyer is a private equity sponsor",
    "consideration_stock": "Paid all in stock (vs cash)",
    "consideration_mixed": "Paid in cash and stock (vs cash)",
    "has_cvr": "Includes a contingent value right",
    "log_value_c": "Deal size: per 1 log-unit (≈2.7x) larger",
    "high_rate_era": "Announced after March 2022 rate hikes",
}


def _row(deal: Mapping, value_center: float) -> list[float]:
    sector = deal["sector_group"]
    return [
        float(sector == "biopharma"),
        float(sector == "healthcare"),
        float(sector == "other"),
        float(deal["buyer_type"] == "financial"),
        float(deal["consideration"] == "stock"),
        float(deal["consideration"] == "mixed"),
        float(int(deal["cvr"]) == 1),
        float(np.log(float(deal["deal_value_bn"])) - value_center),
        float(int(deal["high_rate_era"]) == 1),
    ]


def design_matrix(deals: pd.DataFrame | Iterable[Mapping], value_center: float) -> pd.DataFrame:
    records = deals.to_dict("records") if isinstance(deals, pd.DataFrame) else list(deals)
    return pd.DataFrame([_row(d, value_center) for d in records], columns=FEATURES)


def value_center_from(df: pd.DataFrame) -> float:
    return float(np.median(np.log(df["deal_value_bn"])))
