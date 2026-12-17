"""Per-user conversation state, per-user locks, and webhook de-duplication.

In-memory = single process only. In production swap for Redis (same interface):
lists for history, SET NX with TTL for de-dup, and a Redis lock if you run >1 worker.
"""

import asyncio
from collections import OrderedDict, defaultdict


class ConversationStore:
    def __init__(self, max_messages: int = 20):
        self.max_messages = max_messages
        self._data: dict[str, list[dict]] = {}
        self._locks: defaultdict[str, asyncio.Lock] = defaultdict(asyncio.Lock)

    def lock(self, user_id: str) -> asyncio.Lock:
        """Serialises messages from the same user so replies stay in order."""
        return self._locks[user_id]

    def get(self, user_id: str) -> list[dict]:
        return list(self._data.get(user_id, []))

    def save(self, user_id: str, messages: list[dict]) -> None:
        self._data[user_id] = trim_history(messages, self.max_messages)


def trim_history(messages: list[dict], max_messages: int) -> list[dict]:
    """Keep the tail, but always start on a plain user text turn - never in the
    middle of a tool_use / tool_result pair (the API would reject that)."""
    tail = messages[-max_messages:]
    while tail and not (tail[0]["role"] == "user" and isinstance(tail[0]["content"], str)):
        tail = tail[1:]
    return tail


class SeenIds:
    """Meta retries webhooks; process each message id once."""

    def __init__(self, capacity: int = 10_000):
        self.capacity = capacity
        self._ids: OrderedDict[str, None] = OrderedDict()

    def check_and_add(self, msg_id: str) -> bool:
        """True if new, False if already seen."""
        if msg_id in self._ids:
            return False
        self._ids[msg_id] = None
        if len(self._ids) > self.capacity:
            self._ids.popitem(last=False)
        return True
