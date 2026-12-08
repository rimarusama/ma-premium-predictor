"""Parser tests on short filing-style passages (written for the tests, modelled on real wording)."""

from dealpremium.edgar import main_document_text, parse_form_index, sector_from_sic
from dealpremium.extract import classify_basis, extract_deal, find_premiums, pick_headline

CASH_TENDER = """
On March 3, 2024, Acme Therapeutics, Inc. entered into an Agreement and Plan of Merger with BigPharma Co.
Each share will be converted into the right to receive $48.00 per share in cash, without interest.
The offer price represents a premium of approximately 42% to the closing price of the Shares on
March 1, 2024, the last trading day before the announcement, and a premium of approximately 55% to the
30-trading day volume weighted average price. The transaction implies an equity value of approximately
$2.4 billion.
"""

STOCK_MERGER = """
Under the merger agreement, holders will receive 1.0192 shares of Buyer Financial common stock for each
share they own, representing a premium of 26.6% based on the Company's closing price of $110.49 on
February 16, 2024. The transaction is valued at approximately $35.3 billion.
"""

MIXED_LEAK = """
Shareholders may elect to receive $142.50 in cash or 0.2520 shares of Parent common stock for each share,
subject to proration. The blended consideration represents a 44% premium to the closing price on May 20,
2022, the last trading day prior to media speculation regarding a potential transaction.
"""

SPONSOR = """
Parent is an entity formed by investment funds managed by Thoma Bravo, L.P. Thoma Bravo has delivered an
equity commitment letter. Stockholders will receive $23.25 per share in cash, a premium of approximately
41.7 percent over the unaffected closing share price on September 19, 2025.
Contingent value right: none.
"""


def test_cash_tender_offer():
    ex = extract_deal(CASH_TENDER)
    assert ex.offer_price == 48.0
    assert ex.consideration == "cash"
    assert ex.premium_pct == 42
    assert ex.premium_basis == "last_close"
    assert ex.premium_reference_date == "March 1, 2024"
    assert ex.deal_value_bn == 2.4
    assert ex.agreement_date == "March 3, 2024"
    assert ex.buyer_type == "strategic"
    assert {p["basis"] for p in ex.all_premiums} == {"last_close", "vwap_30d"}


def test_stock_merger():
    ex = extract_deal(STOCK_MERGER)
    assert ex.consideration == "stock"
    assert ex.exchange_ratio == 1.0192
    assert ex.premium_pct == 26.6
    assert ex.premium_basis == "last_close"
    assert ex.deal_value_bn == 35.3


def test_mixed_with_leak_prefers_unaffected():
    ex = extract_deal(MIXED_LEAK)
    assert ex.consideration == "mixed"
    assert ex.premium_pct == 44
    assert ex.premium_basis == "unaffected_close"


def test_sponsor_buyer_and_percent_word():
    ex = extract_deal(SPONSOR)
    assert ex.buyer_type == "financial"
    assert ex.premium_pct == 41.7
    assert ex.premium_basis == "unaffected_close"
    assert ex.cvr == 1  # the phrase appears; the reviewer decides whether it is real
    assert ex.needs_review


def test_basis_classifier():
    assert classify_basis(" to the 90-day volume-weighted average price") == "vwap_90d"
    assert classify_basis(" over the 20-day average closing price") == "avg_20d"
    assert classify_basis(" to the unaffected share price") == "unaffected_close"
    assert classify_basis(" to Friday's closing price") == "last_close"
    assert classify_basis(" for shareholders") == "unstated"


def test_headline_prefers_unaffected_then_close():
    ps = find_premiums("a premium of 30% to the 30-day VWAP. A premium of 20% to the closing price. "
                       "A premium of 35% to the unaffected price.")
    assert pick_headline(ps).pct == 35


def test_no_premium_flags_review():
    ex = extract_deal("The parties signed a merger agreement. Holders receive $10.00 per share in cash.")
    assert ex.premium_pct is None
    assert "no premium statement found" in ex.review_reasons


def test_form_index_parsing():
    idx = (
        "Form Type   Company Name       CIK   Date Filed  File Name\n"
        "-----------------------------------------------------------------\n"
        "DEFM14A     Example Target Inc   1234567   2024-05-01  edgar/data/1234567/0001.txt\n"
        "DEFA14A     Other Co            222       2024-05-01  edgar/data/222/0002.txt\n"
        "SC 14D9     Bio Target Corp     333       2024-05-02  edgar/data/333/0003.txt\n"
        "SC 14D9/A   Bio Target Corp     333       2024-05-09  edgar/data/333/0004.txt\n"
    )
    rows = list(parse_form_index(idx))
    assert [(r.form, r.company, r.cik) for r in rows] == [
        ("DEFM14A", "Example Target Inc", 1234567),
        ("SC 14D9", "Bio Target Corp", 333),
    ]
    assert rows[0].url.endswith("edgar/data/1234567/0001.txt")


def test_main_document_strips_html_and_exhibits():
    raw = "<DOCUMENT><html><body><p>Main proxy text</p></body></html></DOCUMENT><DOCUMENT>Exhibit 99</DOCUMENT>"
    text = main_document_text(raw)
    assert "Main proxy text" in text and "Exhibit 99" not in text


def test_sic_mapping():
    assert sector_from_sic(2834) == "biopharma"
    assert sector_from_sic(3841) == "healthcare"
    assert sector_from_sic(7372) == "tech"
    assert sector_from_sic(6022) == "financials"
    assert sector_from_sic(1311) == "energy"
    assert sector_from_sic(2040) == "consumer"
    assert sector_from_sic(None) == "other"
