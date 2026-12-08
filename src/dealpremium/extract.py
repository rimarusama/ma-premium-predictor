"""Pull deal terms out of merger filing text with regular expressions.

Works on the plain text of a merger proxy (DEFM14A) or a target's tender
offer recommendation (SC 14D9). Filings word things differently, so every
extracted row carries `needs_review`: check the number against the filing
before the row goes into the training data.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

MONTHS = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
DATE = rf"{MONTHS}\s+\d{{1,2}},\s+\d{{4}}"
NUM = r"\d{1,4}(?:,\d{3})*(?:\.\d+)?"

# "premium of approximately 31% to ..." / "a 53.2 percent premium to ..."
PREMIUM_PATTERNS = [
    re.compile(
        rf"premium\s+of\s+(?:approximately\s+|about\s+|roughly\s+|nearly\s+|~)?(?P<pct>{NUM})\s*(?:%|percent)"
        rf"(?=(?P<ref>[^.;]{{0,260}}))",  # look ahead: do not swallow the next premium
        re.I,
    ),
    re.compile(
        rf"(?:a|an)\s+(?:approximately\s+|about\s+)?(?P<pct>{NUM})\s*(?:%|percent)\s+premium"
        rf"(?=(?P<ref>[^.;]{{0,260}}))",  # look ahead: do not swallow the next premium
        re.I,
    ),
]

CASH_PRICE = [
    re.compile(rf"right\s+to\s+receive\s+\$(?P<px>{NUM})\s+(?:per\s+share\s+)?in\s+cash", re.I),
    re.compile(rf"\$(?P<px>{NUM})\s+per\s+share\s+in\s+cash", re.I),
    re.compile(rf"\$(?P<px>{NUM})\s+in\s+cash(?:,\s+without\s+interest)?", re.I),
    re.compile(rf"(?:offer|merger)\s+(?:price|consideration)\s+of\s+\$(?P<px>{NUM})\s+per\s+share", re.I),
]
EXCHANGE_RATIO = re.compile(
    rf"(?P<ratio>\d+\.\d+)\s+(?:shares?|of\s+a\s+share)\s+of\s+(?:[A-Z][\w.&,'\- ]{{1,60}}?\s+)?"
    rf"(?:common|ordinary)\s+(?:stock|shares)",
    re.I,
)
CVR = re.compile(r"contingent\s+value\s+right", re.I)
DEAL_VALUE = [
    re.compile(rf"(?:equity|enterprise|transaction|total|aggregate)\s+value\s+of\s+(?:approximately\s+|about\s+)?"
               rf"\$(?P<v>{NUM})\s+(?P<unit>billion|million)", re.I),
    re.compile(rf"valued\s+at\s+(?:approximately\s+|about\s+)?\$(?P<v>{NUM})\s+(?P<unit>billion|million)", re.I),
]
AGREEMENT_DATE = re.compile(
    rf"On\s+(?P<date>{DATE}),\s+.{{0,250}}?(?:entered\s+into|executed|signed)\s+(?:an|the)\s+"
    rf"(?:Agreement\s+and\s+Plan\s+of\s+Merger|merger\s+agreement)",
    re.I,
)

# Sponsors that show up repeatedly as buyers in US take-privates. Extend freely.
SPONSORS = [
    "Thoma Bravo", "Vista Equity", "Blackstone", "KKR", "Kohlberg Kravis", "Silver Lake", "Apollo",
    "Carlyle", "TPG", "Bain Capital", "Advent International", "Permira", "Hellman & Friedman",
    "Clayton, Dubilier", "CD&R", "Francisco Partners", "Clearlake", "Insight Partners",
    "Warburg Pincus", "GTCR", "Thomas H. Lee", "THL Partners", "Platinum Equity", "Veritas Capital",
    "Stone Point", "Brookfield", "Apax", "Cinven", "CVC", "Searchlight", "Siris Capital",
    "Turn/River", "Arcline", "Stonepeak", "Altaris", "Crown Laboratories", "Patient Square",
]
SPONSOR_PHRASES = re.compile(
    r"(investment\s+funds?\s+(?:managed|advised)\s+by|affiliates?\s+of\s+(?:funds|investment\s+funds)|"
    r"private\s+equity\s+(?:firm|fund|sponsor)|equity\s+commitment\s+letter)",
    re.I,
)


@dataclass
class Premium:
    pct: float
    basis: str
    reference_date: str | None
    context: str


@dataclass
class Extraction:
    offer_price: float | None = None
    consideration: str | None = None          # cash / stock / mixed
    exchange_ratio: float | None = None
    cvr: int = 0
    premium_pct: float | None = None
    premium_basis: str | None = None
    premium_reference_date: str | None = None
    buyer_type: str | None = None             # strategic / financial (a guess)
    deal_value_bn: float | None = None
    agreement_date: str | None = None
    all_premiums: list[dict] = field(default_factory=list)
    needs_review: bool = True
    review_reasons: list[str] = field(default_factory=list)

    def to_row(self) -> dict:
        d = asdict(self)
        d["all_premiums"] = "; ".join(f"{p['pct']}% {p['basis']}" for p in self.all_premiums)
        d["review_reasons"] = "; ".join(self.review_reasons)
        return d


def _num(s: str) -> float:
    return float(s.replace(",", ""))


def classify_basis(ref: str) -> str:
    """Name what a premium was measured against, from the words that follow it."""
    r = ref.lower()
    days = re.search(r"(\d{1,3})[\s-]*(?:trading[\s-]*)?day", r)
    n = days.group(1) if days else None
    if "volume weighted" in r or "volume-weighted" in r or "vwap" in r:
        return f"vwap_{n}d" if n else "vwap_30d"
    if "average" in r:
        return f"avg_{n}d" if n else "avg_30d"
    if "unaffected" in r or re.search(r"prior\s+to\s+(?:any\s+)?(?:media|press|public)\s+(?:reports|speculation)", r) \
            or "before reports" in r or "rumou" in r:
        return "unaffected_close"
    if "closing" in r or "close" in r or "share price on" in r or "stock price on" in r:
        return "last_close"
    return "unstated"


def find_premiums(text: str) -> list[Premium]:
    found: list[Premium] = []
    seen: set[tuple[float, int]] = set()
    for pat in PREMIUM_PATTERNS:
        for m in pat.finditer(text):
            pct = _num(m.group("pct"))
            if not 0 < pct <= 400:
                continue
            key = (pct, m.start() // 400)
            if key in seen:
                continue
            seen.add(key)
            # Stop at the next premium figure so "42% to the close ... and 55% to the VWAP"
            # does not label the 42% as a VWAP premium.
            ref = re.split(r"premium|\d+(?:\.\d+)?\s*(?:%|percent)", m.group("ref"), maxsplit=1, flags=re.I)[0]
            date = re.search(DATE, ref)
            found.append(Premium(pct, classify_basis(ref), date.group(0) if date else None,
                                 text[max(0, m.start() - 120): m.end()].strip()))
    return found


# Which premium to treat as the headline: the undisturbed price is the
# cleanest measure; a single close is next; averages last.
BASIS_RANK = {"unaffected_close": 0, "last_close": 1, "unstated": 2}


def pick_headline(premiums: list[Premium]) -> Premium | None:
    if not premiums:
        return None
    return sorted(premiums, key=lambda p: (BASIS_RANK.get(p.basis, 3), -p.pct))[0]


def find_cash_price(text: str) -> float | None:
    for pat in CASH_PRICE:
        prices = [_num(m.group("px")) for m in pat.finditer(text)]
        prices = [p for p in prices if 0.05 <= p <= 5000]
        if prices:
            # The most frequently repeated figure is almost always the deal price.
            return max(set(prices), key=prices.count)
    return None


def guess_buyer_type(text: str) -> str:
    head = text[:60000]
    sponsor_hits = sum(head.count(s) for s in SPONSORS)
    if sponsor_hits >= 3 or SPONSOR_PHRASES.search(head):
        return "financial"
    return "strategic"


def find_deal_value_bn(text: str) -> float | None:
    for pat in DEAL_VALUE:
        m = pat.search(text[:60000])
        if m:
            v = _num(m.group("v"))
            return v if m.group("unit").lower() == "billion" else v / 1000
    return None


def find_agreement_date(text: str) -> str | None:
    m = AGREEMENT_DATE.search(text)
    return m.group("date") if m else None


def extract_deal(text: str) -> Extraction:
    text = re.sub(r"\s+", " ", text)
    ex = Extraction()

    cash = find_cash_price(text)
    ratio_m = EXCHANGE_RATIO.search(text[:80000])
    ex.exchange_ratio = float(ratio_m.group("ratio")) if ratio_m else None
    ex.offer_price = cash
    if cash and ex.exchange_ratio:
        ex.consideration = "mixed"
    elif ex.exchange_ratio:
        ex.consideration = "stock"
    elif cash:
        ex.consideration = "cash"
    else:
        ex.review_reasons.append("no offer price found")

    ex.cvr = int(bool(CVR.search(text[:80000])))

    premiums = find_premiums(text)
    ex.all_premiums = [asdict(p) | {"context": p.context[:200]} for p in premiums]
    head = pick_headline(premiums)
    if head:
        ex.premium_pct, ex.premium_basis, ex.premium_reference_date = head.pct, head.basis, head.reference_date
    else:
        ex.review_reasons.append("no premium statement found")
    if len({p.pct for p in premiums}) > 3:
        ex.review_reasons.append("several different premiums quoted")

    ex.deal_value_bn = find_deal_value_bn(text)
    if ex.deal_value_bn is None:
        ex.review_reasons.append("deal value not found")
    ex.agreement_date = find_agreement_date(text)
    if ex.agreement_date is None:
        ex.review_reasons.append("announcement date not found; filing date used")

    ex.buyer_type = guess_buyer_type(text)
    ex.review_reasons.append("buyer type is a keyword guess")
    ex.needs_review = True
    return ex
