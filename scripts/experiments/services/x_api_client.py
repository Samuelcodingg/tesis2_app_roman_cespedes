"""Small X API v2 Recent Search client."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import requests


RECENT_SEARCH_ENDPOINT = "https://api.x.com/2/tweets/search/recent"


class XApiError(RuntimeError):
    """Raised when the X API cannot satisfy a request safely."""


class XRateLimitError(XApiError):
    """Raised when X API rate limits are reached."""


@dataclass(frozen=True)
class RecentSearchResult:
    tweets: list[dict[str, Any]]
    result_count: int
    next_token: str | None


class XApiClient:
    def __init__(self, bearer_token: str, timeout_seconds: int = 30) -> None:
        if not bearer_token:
            raise ValueError("X_BEARER_TOKEN is required for live collection.")
        self._session = requests.Session()
        self._session.headers.update({"Authorization": f"Bearer {bearer_token}"})
        self._timeout_seconds = timeout_seconds

    def search_recent(self, query: str, next_token: str | None = None) -> RecentSearchResult:
        params: dict[str, Any] = {
            "query": query,
            "max_results": 100,
            "tweet.fields": "lang,possibly_sensitive,geo",
            "expansions": "geo.place_id",
            "place.fields": "country,country_code,full_name,name,place_type",
        }
        if next_token:
            params["next_token"] = next_token

        try:
            response = self._session.get(
                RECENT_SEARCH_ENDPOINT,
                params=params,
                timeout=self._timeout_seconds,
            )
        except requests.RequestException as exc:
            raise XApiError(f"Network error while calling X API: {exc}") from exc

        if response.status_code == 429:
            raise XRateLimitError("X API rate limit reached. Stopping collection safely.")
        if response.status_code == 401:
            raise XApiError("X API authentication failed: check X_BEARER_TOKEN.")
        if response.status_code == 403:
            raise XApiError("X API access forbidden: the token may not have Recent Search access.")
        if response.status_code >= 400:
            raise XApiError(f"X API returned HTTP {response.status_code}: {response.text[:300]}")

        payload = response.json()
        meta = payload.get("meta", {})
        return RecentSearchResult(
            tweets=payload.get("data", []) or [],
            result_count=int(meta.get("result_count", 0) or 0),
            next_token=meta.get("next_token"),
        )
