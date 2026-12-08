"""Cooperative cancellation for one model operation."""

from dataclasses import dataclass, field
from threading import Event


class AnalysisCancelled(Exception):
    """The chat that owned the operation was closed."""


@dataclass
class AnalysisJob:
    chat_id: str | None
    cancelled: Event = field(default_factory=Event)
    finished: Event = field(default_factory=Event)

    def check_cancelled(self):
        if self.cancelled.is_set():
            raise AnalysisCancelled

    def worker_options(self):
        return {"check_cancelled": self.check_cancelled} if self.chat_id is not None else {}
