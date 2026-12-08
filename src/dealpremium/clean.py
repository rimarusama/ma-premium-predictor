"""Load, validate and enrich the deal dataset.

Every row is one announced acquisition of a US-listed public company. The target
variable is the offer premium: how much more than the pre-deal share price the
buyer agreed to pay, in percent.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

REQUIRED = [
    "deal_id", "announce_date", "target", "acquirer", "sector", "buyer_type",
    "consideration", "cvr", "offer_price", "premium_pct", "premium_basis",
    "deal_value_bn", "value_type", "use_in_model", "source_url",
]

SECTORS = {"biopharma", "healthcare", "tech", "financials", "energy", "consumer", "industrials", "other"}
BUYER_TYPES = {"strategic", "financial"}
CONSIDERATIONS = {"cash", "stock", "mixed"}
BASES = {
    "last_close",        # close on the last trading day before announcement
    "unaffected_close",  # close before leaks or rumours moved the stock
    "vwap_5d", "vwap_10d", "vwap_30d", "vwap_60d", "vwap_90d",
    "avg_10d", "avg_20d", "avg_30d",
    "post_leak_close",   # close after rumours had already moved the stock
    "unstated",
}
AVERAGE_BASES = {b for b in BASES if b.startswith(("vwap", "avg"))}

# The first US rate hike of the 2022 cycle. Deals after this date were priced
# with far more expensive debt, which matters most for sponsor buyers.
RATE_HIKE_START = pd.Timestamp("2022-03-16")

# Sectors with only a handful of deals are pooled so the model does not fit
# a separate effect from two or three observations.
SECTOR_GROUP = {
    "biopharma": "biopharma",
    "healthcare": "healthcare",
    "tech": "tech",
    "financials": "other",
    "energy": "other",
    "consumer": "other",
    "industrials": "other",
    "other": "other",
}


class DataError(ValueError):
    """Raised when the deal file breaks a rule the model depends on."""


def validate(df: pd.DataFrame) -> None:
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise DataError(f"missing columns: {missing}")

    problems: list[str] = []

    def bad(mask: pd.Series, msg: str) -> None:
        for i in df.index[mask]:
            problems.append(f"row {i + 2} (deal_id {df.at[i, 'deal_id']}): {msg}")

    bad(df["deal_id"].duplicated(), "duplicate deal_id")
    bad(~df["sector"].isin(SECTORS), "unknown sector")
    bad(~df["buyer_type"].isin(BUYER_TYPES), "buyer_type must be strategic or financial")
    bad(~df["consideration"].isin(CONSIDERATIONS), "consideration must be cash, stock or mixed")
    bad(~df["premium_basis"].isin(BASES), "unknown premium_basis")
    bad(~df["cvr"].isin([0, 1]), "cvr must be 0 or 1")
    bad(~df["use_in_model"].isin([0, 1]), "use_in_model must be 0 or 1")
    bad(df["premium_pct"].isna() | (df["premium_pct"] <= -50) | (df["premium_pct"] > 400),
        "premium_pct missing or outside -50..400")
    bad(df["deal_value_bn"].isna() | (df["deal_value_bn"] <= 0), "deal_value_bn must be positive")
    dates = pd.to_datetime(df["announce_date"], errors="coerce")
    bad(dates.isna(), "announce_date is not a date")
    bad(~df["source_url"].astype(str).str.startswith("http"), "source_url must be a link")

    if problems:
        raise DataError("deal file failed validation:\n  " + "\n  ".join(problems))


def enrich(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["announce_date"] = pd.to_datetime(out["announce_date"])
    out["year"] = out["announce_date"].dt.year
    out["sector_group"] = out["sector"].map(SECTOR_GROUP)
    out["high_rate_era"] = (out["announce_date"] >= RATE_HIKE_START).astype(int)
    out["basis_average"] = out["premium_basis"].isin(AVERAGE_BASES).astype(int)
    out["log_value_bn"] = np.log(out["deal_value_bn"])
    # Back out the reference share price the premium was measured against.
    out["implied_reference_price"] = (out["offer_price"] / (1 + out["premium_pct"] / 100)).round(2)
    out["log_premium"] = np.log1p(out["premium_pct"] / 100)
    return out


def load_deals(path: str | Path, model_rows_only: bool = False) -> pd.DataFrame:
    df = pd.read_csv(path)
    validate(df)
    df = enrich(df)
    if model_rows_only:
        df = df[df["use_in_model"] == 1].reset_index(drop=True)
    return df
