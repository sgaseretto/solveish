"""Account-scoped, in-memory Codex model discovery."""
from __future__ import annotations

import asyncio
import logging
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .llm.providers.openai_codex_provider import OpenAICodexProvider

logger = logging.getLogger(__name__)


def selectable_models(payload: dict) -> dict[str, str]:
    """Return unique slugs and display names in Codex preference order."""
    entries = payload.get("models")
    if not isinstance(entries, list):
        raise ValueError("Invalid Codex model list")
    ranked = []
    for entry in entries:
        if not isinstance(entry, dict) or entry.get("visibility") != "list":
            continue
        slug = entry.get("slug")
        if not isinstance(slug, str) or not slug.strip() or entry.get("disabled"):
            continue
        name = entry.get("display_name")
        priority = entry.get("priority")
        rank = priority if isinstance(priority, (int, float)) else float("inf")
        ranked.append((entry.get("is_default") is not True, rank, slug.strip(),
                       name.strip() if isinstance(name, str) and name.strip() else slug.strip()))
    models = {}
    for _, _, slug, name in sorted(ranked, key=lambda item: item[:2]):
        models.setdefault(slug, name)
    if not models:
        raise ValueError("No selectable Codex models returned")
    return models


class CodexModelCatalog:
    """Keep the last successful result across transient errors on one account."""

    def __init__(self):
        self._lock = asyncio.Lock()
        self.clear()

    def clear(self):
        self.models: dict[str, str] = {}
        self._account = None
        self._expires = 0.0

    @property
    def due(self) -> bool:
        return time.monotonic() >= self._expires

    async def refresh(self, provider: OpenAICodexProvider) -> None:
        async with self._lock:
            status = provider.auth.status()
            if not status["authenticated"]:
                self.clear()
                return
            account = (status["account_id"], status["source"])
            if account != self._account:
                self.clear()
                self._account = account
            if not self.due:
                return
            try:
                models = await asyncio.wait_for(provider.list_models(), timeout=12)
            except Exception as exc:
                logger.warning("Codex model discovery failed (%s)", type(exc).__name__)
                if self._account == account:
                    self._expires = time.monotonic() + 60
                return
            # Logout or a new authorization can invalidate an in-flight response.
            if self._account == account:
                self.models = models
                self._expires = time.monotonic() + 900
