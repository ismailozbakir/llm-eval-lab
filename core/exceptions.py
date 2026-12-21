"""Shared exception types.

N8: ``DownloadCancelled`` was defined identically in both ``runner.py`` and
``installer.py``. A single shared definition keeps ``except`` clauses across
modules compatible.
"""
from __future__ import annotations


class DownloadCancelled(RuntimeError):
    """Raised when an in-flight download / benchmark is cancelled by the user."""


class RunStopped(RuntimeError):
    """Raised when a long-running probe is cancelled by the user mid-flight.

    Emitted by ``core.runner`` probe helpers (``fetch_openai_models`` port
    scan / auto-start wait / ``/v1/models`` query, ``ensure_local_api_server``)
    when their optional ``stop_check`` predicate (convention #2:
    ``make_stop_check(stop_event)``) reports a stop request — e.g. the user
    clicked the "⏹️ İptal Et / ⏹️ Cancel" button next to **🔎 List models**.

    Distinct from :class:`DownloadCancelled` (download / benchmark runs own
    partial-artifact cleanup): a probe persists nothing, so callers only need
    to recognize the type and surface a localized cancellation notice.
    """
