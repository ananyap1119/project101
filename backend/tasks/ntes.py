"""Live train running status on NTES (Indian Railways' enquiry site)."""
from __future__ import annotations

import re

from pydantic import BaseModel

DEFAULT_TRAIN_NUMBER = "22691"
STATUS_KEYWORDS = ("delay", "on time", "late", "running", "departed", "arrived", "yet to start")


def extract_status_string(text: str) -> str:
    """A short excerpt around the first status keyword, for the spoken reply."""
    compact = " ".join(text.split())
    lowered = compact.lower()
    for keyword in STATUS_KEYWORDS:
        idx = lowered.find(keyword)
        if idx >= 0:
            return compact[max(0, idx - 100) : idx + 180].strip()
    return compact[:280]


class NTESTask(BaseModel):
    name: str = "ntes"
    start_url: str = "https://enquiry.indianrail.gov.in/mntes/"
    train_number: str = DEFAULT_TRAIN_NUMBER
    headed: bool = False
    site_preflight: bool = True

    @property
    def objective(self) -> str:
        return (
            f"Check the live running status of train {self.train_number}. "
            "Find its current station and whether it is on time or delayed."
        )

    def success(self, page_text: str) -> bool:
        """The page shows this train's number together with a running-status phrase."""
        lowered = page_text.lower()
        digits = re.sub(r"\D", "", self.train_number)
        return bool(digits) and digits in lowered and any(k in lowered for k in STATUS_KEYWORDS)

    def extract_answer(self, page_text: str) -> str:
        return extract_status_string(page_text)
