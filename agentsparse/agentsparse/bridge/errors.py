"""The one error type of the bridge."""

from __future__ import annotations


class BridgeError(ValueError):
    """A capture, a specification or a replay request is malformed or inconsistent."""
