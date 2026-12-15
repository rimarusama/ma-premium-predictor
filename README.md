# M&A Deal Premium Predictor

[![Tests](https://github.com/rimarusama/ma-premium-predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/rimarusama/ma-premium-predictor/actions/workflows/tests.yml)

**Live app: [rimarusama.github.io/ma-premium-predictor](https://rimarusama.github.io/ma-premium-predictor/)**

Predicts the takeover premium a buyer will pay for a US-listed public company: how far above the
pre-deal share price the offer lands. It comes in three parts:

1. **A Python package** (`src/dealpremium`) that scrapes SEC EDGAR merger filings, extracts deal terms,
   validates the data, fits the models and exports them.
2. **A dataset** (`data/deals_seed.csv`) of 94 announced deals from 2018 to 2025 across biotech, tech, healthcare,
   financials, energy, consumer and industrials. Every row links to its source; 93 are used in the model.
3. **A web app** (`app/index.html`) that loads the fitted coefficients at runtime and prices a deal live,
   with a football-field chart against comparable transactions.

**Write-up: [What drives takeover premiums? Evidence from 93 US deals](reports/what_drives_premiums.md)**

## Headline results

Out-of-sample error from repeated 5-fold cross-validation (20 repeats, 93 deals):

| Model | Mean abs. error (premium points) | R² on log premium |
|---|---|---|
| Always predict the median | 23.8 | −0.08 |
| Median of the target's sector | 20.7 | 0.18 |
| **OLS regression (used in the app)** | **19.4** | **0.32** |
| Gradient boosting | 21.6 | 0.19 |

What the regression says, all else equal (effect on 1 + premium, robust standard errors):

* **Paying in stock cuts the premium by about 23%** (p = 0.002). Stock deals share the upside with the target's
  holders, so boards accept a smaller headline number.
* **Bigger deals pay smaller premiums**: about 3% less each time the deal size doubles (p < 0.001).
* **Biotech targets pay more (+10%, p = 0.07) and PE buyers pay less (−9%, p = 0.06)**, both just short of the
  usual 5% significance line.
* **Contingent value rights go with higher upfront premiums** (+14%, p = 0.09), mostly in biotech deals built
  around one binary drug readout.
* The post-2022 rate era (−5%) points the expected way but cannot be told apart from zero with 93 deals.

The full table is in `reports/model_report.md`, regenerated every time you train.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

python -m dealpremium train                             # fits, cross-validates, writes app/*.json + report
python -m dealpremium predict --sector biopharma --buyer strategic --consideration cash --value 2.5
pytest                                                  # 17 tests, incl. Python vs JavaScript parity

cd app && python -m http.server 8000                    # open http://localhost:8000
```

The app fetches `model.json` and `deals.json`, so open it through a local server, not by double-clicking the file.
Every push to `main` that touches `app/` redeploys the live site through GitHub Pages.

## Growing the dataset from EDGAR

```bash
python -m dealpremium scrape --email you@example.com --from 2024Q1 --to 2024Q4 --limit 50
```

**Or run it on GitHub, no local setup:** add your email as a repository secret named `SEC_CONTACT_EMAIL`
(Settings → Secrets and variables → Actions), then open **Actions → Scrape EDGAR → Run workflow**. The
candidate rows come back as a downloadable CSV attached to the run.

This reads EDGAR's quarterly form index and pulls two kinds of filing, each filed by the target company:

* **DEFM14A**, the definitive merger proxy for deals that shareholders vote on.
* **SC 14D9**, the target board's response to a tender offer. Most biotech deals use tender offers, so
  proxies alone would miss them.

For each filing it extracts the offer price, cash/stock/mixed consideration, exchange ratio, CVR, every premium
statement and what it is measured against, deal value and agreement date. It also guesses the buyer type and
looks up the target's SIC code to assign a sector. Output goes to `data/scraped_candidates.csv`.

**Every scraped row has `use_in_model = 0` and `needs_review = True`.** Workflow:

1. Open the filing link for each row and check the price, premium and basis against the text.
2. Fill in the acquirer, fix the buyer type if the keyword guess is wrong, drop rows that are not
   control acquisitions (minority squeeze-outs, reverse mergers).
3. Copy the checked rows into `data/deals_seed.csv` with `use_in_model = 1` and run `train` again.

SEC asks automated users to put a contact email in the User-Agent and stay under 10 requests per second.
The client does both.

**Status:** the extraction rules are tested against sample filing language (`tests/test_extract.py`), but the
scraper has not yet been run against live EDGAR from this project, because the environment it was built in could
not reach sec.gov. The GitHub workflow above is the quickest first live run; expect to tune a regex or two.

## Data dictionary (`data/deals_seed.csv`)

| Column | Meaning |
|---|---|
| `announce_date` | Date the definitive agreement was announced |
| `target`, `acquirer` | Company names |
| `sector` | biopharma, healthcare, tech, financials, energy, consumer, industrials, other |
| `buyer_type` | `strategic` (an operating company) or `financial` (a private equity sponsor) |
| `consideration` | `cash`, `stock` or `mixed` |
| `cvr` | 1 if holders also get a contingent value right |
| `offer_price` | Headline value per share at announcement (for stock deals, at the buyer's reference price) |
| `premium_pct` | Headline premium the parties announced, in % |
| `premium_basis` | What it is measured against: `last_close`, `unaffected_close` (before leaks), `vwap_5d` / `vwap_10d` / `vwap_30d` / `vwap_60d` / `vwap_90d`, `avg_10d` / `avg_20d` / `avg_30d`, `post_leak_close`, `unstated` |
| `deal_value_bn` | Deal value in $ billions as reported; `value_type` says equity or enterprise value |
| `use_in_model` | 0 excludes a row from fitting but keeps it in the app |
| `source_url`, `notes` | Where the numbers came from; notes give the reference date and any other premium the release quotes |

The first version had ten rows flagged "verify". Each was checked against a press release, an SEC filing or deal
coverage that states the figure, and corrected where needed (for example, Forma's premium is now the 49% against
the last close, and Hologic's 46% is recorded against the $79 maximum including its CVR). One soft spot remains:
Merck's Acceleron release states no premium, so that 34% comes from a deal roundup. Shockwave Medical is excluded
because its quoted premium was measured after takeover reports had already lifted the stock.

## Methodology

**Target variable.** `log(1 + premium)`. Premiums are skewed: most deals land between 20% and 60%, and a few
biotech deals pass 100% (Trillium, 204%). The log keeps those few deals from dominating the fit, and
coefficients read as percentage changes in (1 + premium).

**Features.** Sector (biopharma, other healthcare, a pooled financials/energy/consumer group, tech as baseline),
PE buyer, stock or mixed consideration, CVR, log deal size centred on the median, and an indicator for deals
after the first Fed hike of March 2022. Financials, energy, consumer and industrials are pooled into one group
because a handful of deals cannot support their own coefficient. The premium basis is recorded but left out of the
model: only six deals quote a multi-day average, still too few for a separate effect.

**Models.** OLS with HC3 heteroskedasticity-robust standard errors, and gradient-boosted trees (depth 2,
150 trees, subsampled) as a benchmark, both against two naive baselines.

**Validation.** Repeated 5-fold cross-validation, 20 repeats. Every reported error comes from deals the model did
not see in training. If a rare category falls entirely in a test fold, OLS uses the pseudo-inverse and the report
counts that fold; with 93 deals this happened in 0 of 100 folds.

**Prediction range.** The 10th to 90th percentile of the out-of-fold errors, added to the point estimate in log
space. The band reflects how wrong the model has actually been, not a textbook formula that assumes the model is
right.

**App parity.** The app re-implements the prediction in JavaScript. `tests/test_parity.py` runs that code in
Node for every deal and checks it matches Python to 1e-6.

## Limitations

* **Small sample, biotech-heavy.** 37 of 93 deals are biopharma. Effects for other sectors are rough.
* **One contested auction.** U.S. Steel (142% against the price before Cleveland-Cliffs' public bid) is the largest
  non-biotech premium and pulls the pooled sector group up.
* **Premium definitions differ.** Some are vs the last close, some vs the price before leaks. A leaked deal looks
  cheaper against the last close than it was.
* **Missing drivers.** Pre-deal stock run-down (distance from 52-week high), competing bidders, synergies,
  target size relative to buyer, go-shops and termination fees all matter and are not in the model yet.
* **Survivorship.** Only announced deals. Bids that boards rejected are invisible.
* It is a comps starting point, not a fairness opinion.

## Explaining it in an interview

**Sixty seconds.** "I wanted to know what drives takeover premiums. I put together a dataset of about 90 US deals,
each linked to its source, plus a scraper for SEC merger proxies and tender-offer filings that pulls the offer price
and the premium statement so the dataset can grow. A log-premium regression beats sector medians out of sample;
paying in stock cuts the premium by about a fifth, and bigger deals pay less. Gradient boosting did worse, which is
what you'd expect with 90-odd rows. The model runs in a web app with a football-field chart so you can price a deal
against comparables."

Once you have checked rows against the filings yourself (see below), say so: it is the strongest line in the pitch.

**Questions to expect:**

* *What is the unaffected price, and why does it matter?* The last price before news of the deal moved the stock.
  Measuring against a post-leak price understates the premium; Shockwave (5% vs the last close) is the example.
* *Why do stock deals pay less?* Target holders keep exposure to the combined company and its synergies, and the
  buyer's own shares are the currency, so the headline premium is lower. Often these are near mergers of equals.
* *Why not use the fancier model?* With 93 rows, trees memorise noise. Cross-validated error is the judge, and
  OLS wins. It is also explainable to a deal team.
* *What would you add next?* Distance from 52-week high, relative size, bidder count from the proxy's Background
  of the Merger section, and a larger sample from the scraper.
* *How do you know your numbers are right?* Every row links to a source, the scraper flags rows for review, the
  validator rejects impossible values, and the implied pre-deal price (offer ÷ (1 + premium)) can be compared
  with the reported close (Splunk: $119.85 implied vs $119.59 actual).

## Make it your own

* Run the scraper for one quarter, check 10 rows by hand, and add them. You'll learn where filings hide the premium.
* Spot-check ten rows against the SEC filing; the source links make it quick.
* Add one feature (52-week-high discount is the best candidate) and see whether cross-validated error falls.
* Read one Background of the Merger section end to end. It is the best primer on how deals are negotiated.

## Project layout

```
data/deals_seed.csv          the dataset
src/dealpremium/edgar.py     EDGAR index, filing text, SIC lookup
src/dealpremium/extract.py   regex extraction of price, consideration, premium and basis
src/dealpremium/clean.py     validation and derived columns
src/dealpremium/features.py  design matrix (mirrored in the app's JavaScript)
src/dealpremium/models.py    OLS, gradient boosting, baselines, cross-validation
src/dealpremium/export.py    model.json and deals.json for the app
src/dealpremium/cli.py       scrape / train / predict commands
app/index.html               the explorer (reads app/model.json, app/deals.json)
reports/model_report.md      metrics and coefficients from the last training run
tests/                       parser, pipeline and JavaScript parity tests
```
