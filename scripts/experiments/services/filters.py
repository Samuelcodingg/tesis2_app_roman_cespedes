"""Compatibility wrapper for reusable filtering services."""

from services.filters import should_keep_post, should_keep_text

__all__ = ["should_keep_post", "should_keep_text"]
