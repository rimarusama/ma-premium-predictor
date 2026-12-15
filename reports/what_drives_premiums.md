# What drives takeover premiums? Evidence from 93 US deals

*By Sudam Majhi · data and code: [github.com/rimarusama/ma-premium-predictor](https://github.com/rimarusama/ma-premium-predictor)*

When a company buys a listed rival, it almost always pays more than the share price. That extra, the takeover premium, is the number shareholders vote on and bankers argue about. Textbooks put it at "30 to 40%". I wanted to know what actually moves it, so I built a dataset of 93 US public-company takeovers announced between 2018 and 2025, from SEC filings and deal announcements, and fitted a simple model to it.

The median deal in the sample paid **41%** over the pre-deal price. Half the deals fall between 27% and 59%, and the tails are wide: Chevron paid about 5% for Hess, while Pfizer paid about 204% for Trillium Therapeutics. Four things explain a good part of that spread.

## 1. Biopharma targets get the biggest premiums

![Premium by target sector](charts/1_sector.png)

Biopharma targets had a median premium of **60%**, almost double tech's 32%. Energy (14%) and bank (23%) targets sat at the bottom.

The reason is how the market prices a drug developer. A small biotech's value often rests on one or two drugs that have not been approved yet. The share price discounts that risk heavily. A large pharma buyer facing patent expiries sees the same drug through its own sales force and balance sheet, and can afford to pay for the version where it works. Energy and bank targets are the opposite: their assets are easy to value, so there is less room for buyer and market to disagree.

## 2. Paying in stock shrinks the headline premium

![Premium by form of payment](charts/2_consideration.png)

All-cash deals had a median premium of **46%**; all-stock deals had **17%**.

With stock, the target's shareholders do not walk away. They become owners of the combined company and keep part of any synergies, so boards accept a smaller number up front. In cash deals the buyer keeps all the upside and has to pay for it on day one.

One caution: 10 of the 11 all-stock deals in the sample are energy or bank mergers, such as Exxon–Pioneer and Capital One–Discover. Part of what looks like a payment effect could be an industry effect. The model in section 4 tries to separate the two, and the stock effect survives, but with this few stock deals it is not a clean split.

## 3. Bigger deals pay smaller premiums

![Premium against deal size](charts/3_size.png)

Deals under $2.6bn had a median premium of **52%**; deals over $14bn had **31%**.

Two forces push this way. First, premium is a percentage: 40% on a $50bn company is $20bn of value the buyer must justify to its own shareholders, so there is far less room to overpay. Second, only a handful of buyers can write a $50bn cheque, so big targets rarely see a real bidding war. Small targets get both more bidders and more mispricing to close.

## 4. Putting it together: what survives the controls

![Regression effects](charts/4_drivers.png)

Each of the patterns above overlaps with the others. Biotech deals are mostly small and mostly cash; stock deals are mostly large energy and bank deals. To separate them, I ran one regression on all the drivers at once (OLS on log(1 + premium), with robust standard errors). Holding everything else fixed:

- **An all-stock deal pays about 23% less** on (1 + premium) than a cash deal. This is the strongest effect in the data (p = 0.002).
- **Each doubling of deal size cuts it by about 3%** (p < 0.001). Going from a $1bn to a $30bn deal is about five doublings, or roughly 14%.
- **Biopharma (+10%), CVRs (+14%) and private equity buyers (−9%)** all point the expected way, but none clears the 5% significance line with 93 deals.
- **The 2022 rate hikes (−5%)** cannot be told apart from zero. Premiums did fall from a median of 61% in 2021 to 28% in 2024, but most of that drop is a change in deal mix, not a change in what buyers pay for a like-for-like target.

The private equity result is worth a second look. In raw medians, PE buyers paid 31% against 45% for strategic buyers, which looks like a big gap. But 20 of the 25 PE deals were for tech companies, and within tech, PE and strategic buyers paid almost the same (32% against 32%). Most of the raw gap is sector mix. That is exactly the kind of thing a simple average hides.

## How much does this explain?

Not all of it. In out-of-sample tests (5-fold cross-validation, repeated 20 times), the model misses the actual premium by **19 points** on average. Always guessing the median misses by 24. The model explains about a third of the variation in premiums.

For a deal where the model predicts 40%, the realistic range is roughly 14% to 69%. The rest comes from things a spreadsheet of deal terms cannot see: whether a rival bidder showed up, how hard the board negotiated, and whether the target's stock had already run up on rumours. Those are the details that are written in the "Background of the Merger" section of every merger proxy, and the next step for this project is to extract them.

## Limits of this data

- **93 deals is small.** Effects of 10% or so need a few hundred deals to pin down.
- **Biopharma and tech make up 71% of the sample.** Results for energy, banks and industrials rest on four to six deals each.
- **Premiums are measured against different prices.** 54 deals quote the last close before the announcement; 24 quote an earlier "unaffected" price before leaks. The second gives a cleaner number but is not available for every deal.
- **US only, and only announced deals.** Deals that broke down in negotiation never show up.

## Try it

The dataset, the scraper and the model are open source on [GitHub](https://github.com/rimarusama/ma-premium-predictor). There is also a [live app](https://rimarusama.github.io/ma-premium-predictor/) where you can price a hypothetical deal, and an [explorer](https://rimarusama.github.io/ma-premium-predictor/explore.html) to filter the 93 deals by sector, year and premium.

*Charts are produced by `reports/make_note_charts.py`; regression output is in `reports/model_report.md`.*
