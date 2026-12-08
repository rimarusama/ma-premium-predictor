"""Command line entry points.

    python -m dealpremium scrape  --email you@mail.com --from 2024Q1 --to 2024Q4
    python -m dealpremium train   --data data/deals_seed.csv
    python -m dealpremium predict --sector biopharma --buyer strategic --consideration cash --value 2.5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------- scrape
def _quarters(start: str, end: str):
    y, q = int(start[:4]), int(start[-1])
    y2, q2 = int(end[:4]), int(end[-1])
    while (y, q) <= (y2, q2):
        yield y, q
        y, q = (y + 1, 1) if q == 4 else (y, q + 1)


def cmd_scrape(a) -> None:
    from .edgar import EdgarClient, sector_from_sic
    from .extract import extract_deal

    client = EdgarClient(f"{a.name} {a.email}")
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["announce_date", "target", "acquirer", "sector", "buyer_type", "consideration", "cvr",
            "offer_price", "premium_pct", "premium_basis", "deal_value_bn", "use_in_model",
            "needs_review", "review_reasons", "all_premiums", "form", "filing_date", "filing_url",
            "cik", "sic", "sic_description", "tickers", "exchanges"]
    n = 0
    with out.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        seen: set[int] = set()
        for year, quarter in _quarters(a.start, a.end):
            entries = list(client.form_index(year, quarter, a.forms))
            print(f"{year}Q{quarter}: {len(entries)} filings")
            for e in entries:
                if a.limit and n >= a.limit:
                    break
                if e.cik in seen:       # one row per target company
                    continue
                seen.add(e.cik)
                try:
                    text = client.filing_text(e)
                    prof = client.company_profile(e.cik)
                except Exception as err:  # keep going; one bad filing should not stop a run
                    print(f"  skip {e.company}: {err}", file=sys.stderr)
                    continue
                ex = extract_deal(text)
                row = ex.to_row()
                date = ex.agreement_date and datetime.strptime(ex.agreement_date, "%B %d, %Y").strftime("%Y-%m-%d")
                row.update({
                    "announce_date": date or e.date_filed,
                    "target": e.company.title(),
                    "acquirer": "",
                    "sector": sector_from_sic(prof["sic"]),
                    "use_in_model": 0,          # flip to 1 after you check the row against the filing
                    "form": e.form, "filing_date": e.date_filed, "filing_url": e.url,
                    "cik": e.cik, **prof,
                })
                w.writerow(row)
                n += 1
                print(f"  {n:>4} {e.company[:40]:<40} premium={row['premium_pct']} basis={row['premium_basis']}")
            if a.limit and n >= a.limit:
                break
    print(f"wrote {n} candidate rows to {out}. Review each one before adding it to the training data.")


# ---------------------------------------------------------------- train
def cmd_train(a) -> None:
    from .clean import load_deals
    from .export import build_deals_json, build_model_json, write_json
    from .models import coefficient_table, cross_validate, fit_ols

    all_deals = load_deals(a.data)
    df = all_deals[all_deals["use_in_model"] == 1].reset_index(drop=True)
    print(f"{len(df)} deals in model ({len(all_deals) - len(df)} excluded)")

    res, vc = fit_ols(df)
    cv = cross_validate(df, n_repeats=a.repeats, seed=a.seed)
    model = build_model_json(df, res, vc, cv)
    model["cv_rank_deficient_folds"] = cv.rank_deficient_folds

    deals = build_deals_json(all_deals, cv)
    out = Path(a.out_dir)
    write_json(model, out / "model.json")
    write_json(deals, out / "deals.json")

    coefs = coefficient_table(res)
    report = render_report(df, res, coefs, cv, model)
    Path(a.report).parent.mkdir(parents=True, exist_ok=True)
    Path(a.report).write_text(report)
    print(cv.summary.round(3).to_string())
    print(f"wrote {out/'model.json'}, {out/'deals.json'}, {a.report}")


def render_report(df, res, coefs, cv, model) -> str:
    s = cv.summary
    lines = [
        "# Model report", "",
        f"Trained {model['trained_at']} on {len(df)} deals announced {model['date_range'][0]} to {model['date_range'][1]}.",
        "", f"## Out-of-sample accuracy (repeated 5-fold CV, {cv.n_folds // 5} repeats)", "",
        "| Model | MAE (premium points) | Median abs. error | R² (log premium) |",
        "|---|---|---|---|",
    ]
    names = {"baseline_median": "Always predict the median", "baseline_sector": "Median of the target's sector",
             "ols": "OLS regression", "gbm": "Gradient boosting"}
    for m, r in s.iterrows():
        lines.append(f"| {names[m]} | {r.mae_pp:.1f} ± {r.mae_pp_sd:.1f} | {r.median_ae_pp:.1f} | {r.r2_log:.2f} |")
    lines += ["", "## OLS coefficients (target: log(1 + premium); HC3 robust standard errors)", "",
              "| Term | Coef | Std err | p | Effect on (1+premium) |", "|---|---|---|---|---|"]
    for f, r in coefs.iterrows():
        lines.append(f"| {f} | {r.coef:.3f} | {r.std_err:.3f} | {r.p_value:.3f} | {r.effect_pct:+.1f}% |")
    lines += ["", f"In-sample R² {res.rsquared:.2f} (adjusted {res.rsquared_adj:.2f}).",
              f"Prediction band: 10th-90th percentile of out-of-fold errors, "
              f"{model['interval']['q10']:+.3f} to {model['interval']['q90']:+.3f} in log points.",
              f"CV folds where a rare category was missing from training: {cv.rank_deficient_folds} of {cv.n_folds}.",
              ""]
    return "\n".join(lines)


# ---------------------------------------------------------------- predict
def predict_from_model(model: dict, *, sector_group: str, buyer_type: str, consideration: str,
                       cvr: int, deal_value_bn: float, high_rate_era: int) -> dict:
    x = {
        "sector_biopharma": float(sector_group == "biopharma"),
        "sector_healthcare": float(sector_group == "healthcare"),
        "sector_other": float(sector_group == "other"),
        "buyer_financial": float(buyer_type == "financial"),
        "consideration_stock": float(consideration == "stock"),
        "consideration_mixed": float(consideration == "mixed"),
        "has_cvr": float(cvr == 1),
        "log_value_c": float(np.log(deal_value_bn) - model["value_center_log"]),
        "high_rate_era": float(high_rate_era == 1),
    }
    eta = model["intercept"] + sum(model["coefficients"][k] * v for k, v in x.items())
    iv = model["interval"]
    pct = lambda z: 100 * (np.exp(z) - 1)
    return {"premium_pct": pct(eta), "low_pct": pct(eta + iv["q10"]), "high_pct": pct(eta + iv["q90"])}


def cmd_predict(a) -> None:
    from .clean import SECTOR_GROUP
    model = json.loads(Path(a.model).read_text())
    r = predict_from_model(model, sector_group=SECTOR_GROUP[a.sector], buyer_type=a.buyer,
                           consideration=a.consideration, cvr=int(a.cvr), deal_value_bn=a.value,
                           high_rate_era=0 if a.pre_2022 else 1)
    print(f"Predicted premium {r['premium_pct']:.0f}%  (80% band {r['low_pct']:.0f}% to {r['high_pct']:.0f}%)")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="dealpremium")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("scrape", help="pull candidate deals from SEC EDGAR filings")
    s.add_argument("--email", required=True, help="your email; SEC requires a contact in the User-Agent")
    s.add_argument("--name", default="deal-premium-research")
    s.add_argument("--from", dest="start", required=True, help="first quarter, e.g. 2023Q1")
    s.add_argument("--to", dest="end", required=True, help="last quarter, e.g. 2024Q4")
    s.add_argument("--forms", nargs="+", default=["DEFM14A", "SC 14D9"])
    s.add_argument("--limit", type=int, default=0, help="stop after this many filings (0 = no limit)")
    s.add_argument("--out", default=str(ROOT / "data" / "scraped_candidates.csv"))
    s.set_defaults(func=cmd_scrape)

    t = sub.add_parser("train", help="fit models and write the app's model.json and deals.json")
    t.add_argument("--data", default=str(ROOT / "data" / "deals_seed.csv"))
    t.add_argument("--out-dir", default=str(ROOT / "app"))
    t.add_argument("--report", default=str(ROOT / "reports" / "model_report.md"))
    t.add_argument("--repeats", type=int, default=20)
    t.add_argument("--seed", type=int, default=7)
    t.set_defaults(func=cmd_train)

    pr = sub.add_parser("predict", help="predict a premium from the exported model")
    pr.add_argument("--model", default=str(ROOT / "app" / "model.json"))
    pr.add_argument("--sector", required=True,
                    choices=["biopharma", "healthcare", "tech", "financials", "energy", "consumer", "industrials", "other"])
    pr.add_argument("--buyer", required=True, choices=["strategic", "financial"])
    pr.add_argument("--consideration", required=True, choices=["cash", "stock", "mixed"])
    pr.add_argument("--value", type=float, required=True, help="deal value in $ billions")
    pr.add_argument("--cvr", action="store_true")
    pr.add_argument("--pre-2022", action="store_true", help="price the deal in the pre-rate-hike environment")
    pr.set_defaults(func=cmd_predict)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
