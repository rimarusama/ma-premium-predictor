"""Draw the four charts used in reports/what_drives_premiums.md.

Run from the repo root after `python -m dealpremium train`:
    python reports/make_note_charts.py
"""

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "reports" / "charts"
BLUE, GREY, INK, INK2 = "#257de0", "#b9b9b9", "#191919", "#666666"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": "#cccccc",
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.titlesize": 13, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 26,
})

deals = pd.read_csv(ROOT / "data" / "deals_seed.csv")
deals = deals[deals.use_in_model == 1]
rng = np.random.default_rng(7)


def save(fig, name, source=True):
    if source:
        fig.axes[0].annotate(f"Source: SEC filings and deal announcements, {len(deals)} US public-target deals, 2018-2025",
                             (0, 0), xycoords="axes fraction", xytext=(0, -50), textcoords="offset points",
                             fontsize=8.5, color=INK2)
    fig.savefig(OUT / name, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def strip(ax, groups, order, labels):
    """Every deal as a grey dot, the group median as a blue bar with its value."""
    for i, g in enumerate(order):
        y = groups.get_group(g).premium_pct.to_numpy()
        ax.scatter(y, i + rng.uniform(-0.18, 0.18, len(y)), s=28, color=GREY,
                   edgecolor="white", linewidth=0.8, zorder=2)
        med = np.median(y)
        ax.plot([med, med], [i - 0.32, i + 0.32], color=BLUE, lw=3, solid_capstyle="round", zorder=3)
    meds = [np.median(groups.get_group(g).premium_pct) for g in order]
    ax.set_yticks(range(len(order)), [f"{l}\nmedian {m:.0f}%" for l, m in zip(labels, meds)])
    ax.invert_yaxis()
    ax.set_xlabel("Premium over pre-deal share price (%)")
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    ax.tick_params(axis="y", length=0)


def chart_sector():
    g = deals.groupby("sector")
    order = g.premium_pct.median().sort_values(ascending=False).index.tolist()
    labels = [f"{s.capitalize() if s != 'biopharma' else 'Biopharma'}  (n={len(g.get_group(s))})" for s in order]
    fig, ax = plt.subplots(figsize=(8, 4.6))
    strip(ax, g, order, labels)
    ax.set_title("Biopharma targets get the biggest premiums")
    ax.text(0, 1.02, "Each dot is one deal; blue bar = median", transform=ax.transAxes, color=INK2, fontsize=10)
    save(fig, "1_sector.png")


def chart_consideration():
    g = deals.groupby("consideration")
    order = ["cash", "mixed", "stock"]
    names = {"cash": "All cash", "mixed": "Cash + stock", "stock": "All stock"}
    labels = [f"{names[c]}  (n={len(g.get_group(c))})" for c in order]
    fig, ax = plt.subplots(figsize=(8, 3.4))
    strip(ax, g, order, labels)
    ax.set_title("Stock deals pay far smaller headline premiums")
    ax.text(0, 1.03, "Each dot is one deal; blue bar = median", transform=ax.transAxes, color=INK2, fontsize=10)
    save(fig, "2_consideration.png")


def chart_size():
    x, y = deals.deal_value_bn.to_numpy(), deals.premium_pct.to_numpy()
    fig, ax = plt.subplots(figsize=(8, 4.6))
    ax.scatter(x, y, s=30, color=BLUE, alpha=0.75, edgecolor="white", linewidth=0.8, zorder=2)
    # Simple log-linear trend for the picture; the regression in chart 4 adds the controls.
    b, a = np.polyfit(np.log(x), np.log1p(y / 100), 1)
    xs = np.geomspace(x.min(), x.max(), 100)
    ax.plot(xs, np.expm1(a + b * np.log(xs)) * 100, color=INK, lw=2, zorder=3)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 0.3, 1, 3, 10, 30], ["$0.1bn", "$0.3bn", "$1bn", "$3bn", "$10bn", "$30bn"])
    ax.set_xlabel("Deal value (log scale)")
    ax.set_ylabel("Premium (%)")
    ax.grid(color="#eeeeee", zorder=0)
    ax.set_title("Bigger deals pay smaller premiums")
    ax.text(0, 1.02, f"Each dot is one deal; line = trend (correlation of log size with premium: "
            f"{np.corrcoef(np.log(x), y)[0, 1]:.2f})", transform=ax.transAxes, color=INK2, fontsize=10)
    save(fig, "3_size.png")


def chart_drivers():
    model = json.loads((ROOT / "app" / "model.json").read_text())
    rows = [r for r in model["coef_table"] if r["feature"] != "const"]
    short = {
        "sector_biopharma": "Biopharma target (vs tech)",
        "sector_healthcare": "Other healthcare target (vs tech)",
        "sector_other": "Financials/energy/consumer (vs tech)",
        "buyer_financial": "Private equity buyer",
        "consideration_stock": "All-stock deal (vs cash)",
        "consideration_mixed": "Cash + stock deal (vs cash)",
        "has_cvr": "Includes a CVR",
        "log_value_c": "Deal size doubles",
        "high_rate_era": "After the 2022 rate hikes",
    }
    recs = []
    for r in rows:
        k = math.log(2) if r["feature"] == "log_value_c" else 1.0  # show size per doubling
        pct = lambda v: (math.exp(v * k) - 1) * 100
        recs.append((short[r["feature"]], pct(r["coef"]), pct(r["ci_low"]), pct(r["ci_high"]), r["p_value"]))
    recs.sort(key=lambda t: t[1])
    fig, ax = plt.subplots(figsize=(8, 4.8))
    for i, (name, eff, lo, hi, p) in enumerate(recs):
        c = BLUE if p < 0.05 else GREY
        ax.plot([lo, hi], [i, i], color=c, lw=2, solid_capstyle="round", zorder=2)
        ax.scatter([eff], [i], s=60, color=c, edgecolor="white", linewidth=1.5, zorder=3)
        ax.text(max(hi, eff) + 2, i, f"{eff:+.0f}%" + ("" if p < 0.05 else f"  (p={p:.2f})"),
                va="center", fontsize=9.5, color=INK)
    ax.axvline(0, color=INK2, lw=1, zorder=1)
    ax.set_yticks(range(len(recs)), [r[0] for r in recs])
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Effect on (1 + premium), holding the others fixed, with 95% interval")
    ax.grid(axis="x", color="#eeeeee", zorder=0)
    ax.set_xlim(-50, 55)
    ax.set_title("What moves the premium once everything else is held fixed")
    ax.text(0, 1.02, "OLS on log(1 + premium), robust standard errors. Blue = significant at 5%; grey = not",
            transform=ax.transAxes, color=INK2, fontsize=10)
    save(fig, "4_drivers.png")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    chart_sector(); chart_consideration(); chart_size(); chart_drivers()
    print("wrote", sorted(p.name for p in OUT.glob("*.png")))
