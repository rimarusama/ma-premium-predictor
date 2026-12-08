"""Minimal SEC EDGAR client: quarterly form index, filing text, company SIC code.

SEC rules for automated access: identify yourself in the User-Agent (name and
email) and stay under 10 requests per second.
See https://www.sec.gov/os/accessing-edgar-data
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Iterator

import requests
from bs4 import BeautifulSoup

ARCHIVES = "https://www.sec.gov/Archives/"
SUBMISSIONS = "https://data.sec.gov/submissions/CIK{cik:010d}.json"

# DEFM14A: definitive merger proxy (one-step mergers voted on by shareholders).
# SC 14D9: the target board's response to a tender offer (two-step deals,
#          common in biotech). Both state the price and the premium.
DEFAULT_FORMS = ("DEFM14A", "SC 14D9")


@dataclass
class IndexEntry:
    form: str
    company: str
    cik: int
    date_filed: str
    path: str

    @property
    def url(self) -> str:
        return ARCHIVES + self.path


class EdgarClient:
    def __init__(self, user_agent: str, min_interval: float = 0.15, retries: int = 3):
        if "@" not in user_agent:
            raise ValueError("SEC asks for a contact email in the User-Agent, e.g. 'Your Name you@mail.com'")
        self.s = requests.Session()
        self.s.headers.update({"User-Agent": user_agent, "Accept-Encoding": "gzip, deflate"})
        self.min_interval = min_interval
        self.retries = retries
        self._last = 0.0

    def get(self, url: str) -> requests.Response:
        for attempt in range(self.retries + 1):
            wait = self.min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()
            r = self.s.get(url, timeout=60)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < self.retries:
                time.sleep(2 ** attempt * 2)
                continue
            r.raise_for_status()
            return r
        raise RuntimeError("unreachable")

    def form_index(self, year: int, quarter: int, forms=DEFAULT_FORMS) -> Iterator[IndexEntry]:
        text = self.get(f"{ARCHIVES}edgar/full-index/{year}/QTR{quarter}/form.idx").text
        yield from parse_form_index(text, forms)

    def filing_text(self, entry: IndexEntry) -> str:
        raw = self.get(entry.url).text
        return main_document_text(raw)

    def company_profile(self, cik: int) -> dict:
        j = self.get(SUBMISSIONS.format(cik=cik)).json()
        return {
            "sic": int(j["sic"]) if j.get("sic") else None,
            "sic_description": j.get("sicDescription"),
            "tickers": ",".join(j.get("tickers") or []),
            "exchanges": ",".join(e for e in (j.get("exchanges") or []) if e),
            "state_of_incorporation": j.get("stateOfIncorporation"),
        }


def parse_form_index(text: str, forms=DEFAULT_FORMS) -> Iterator[IndexEntry]:
    """form.idx is fixed-width: form type, company, CIK, date, file path."""
    wanted = {f.upper() for f in forms}
    started = False
    for line in text.splitlines():
        if line.startswith("-----"):
            started = True
            continue
        if not started or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 5:
            continue
        path, date, cik = parts[-1], parts[-2], parts[-3]
        # Form types can contain spaces ("SC 14D9"); match the longest wanted prefix.
        form = next((f for f in sorted(wanted, key=len, reverse=True) if line.upper().startswith(f + " ")), None)
        if form is None or not cik.isdigit():
            continue
        company = " ".join(line[len(form):].split()[:-3])
        yield IndexEntry(form=form, company=company, cik=int(cik), date_filed=date, path=path)


def main_document_text(raw_submission: str) -> str:
    """A .txt submission bundles every exhibit; the filing itself is the first <DOCUMENT>."""
    first = raw_submission.split("</DOCUMENT>")[0]
    if "<html" in first.lower() or "<div" in first.lower():
        return BeautifulSoup(first, "lxml").get_text(" ")
    return first


def sector_from_sic(sic: int | None) -> str:
    if sic is None:
        return "other"
    if 2833 <= sic <= 2836 or sic == 8731:
        return "biopharma"
    if 3841 <= sic <= 3845 or sic == 3851 or 8000 <= sic <= 8099 or sic in (5047, 5122, 8071):
        return "healthcare"
    if 7370 <= sic <= 7379 or 3570 <= sic <= 3579 or 3660 <= sic <= 3679 or sic in (3825, 3826, 4899):
        return "tech"
    if 6000 <= sic <= 6799:
        return "financials"
    if sic in (1311, 1381, 1382, 1389, 2911, 4610, 4922, 4923, 4924, 4925, 4932):
        return "energy"
    if 2000 <= sic <= 2199 or 2840 <= sic <= 2844 or 5200 <= sic <= 5999 or 7000 <= sic <= 7099:
        return "consumer"
    if 3400 <= sic <= 3599 or 3700 <= sic <= 3799 or 1500 <= sic <= 1799:
        return "industrials"
    return "other"
