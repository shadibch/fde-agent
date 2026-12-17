"""Tools the agent can call. Each tool = Pydantic input model + async handler.

Toolbox.call() never raises: validation errors, timeouts and backend failures are
returned to the model as `is_error` tool results so it can recover or apologise.
"""

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, Protocol

import httpx
from pydantic import BaseModel, ValidationError

from app.config import Settings
from app.http import with_retries
from app.models import BookAppointment, CheckAvailability, SearchKnowledgeBase

log = logging.getLogger(__name__)


class SearchesDocs(Protocol):
    async def search(self, query: str, k: int) -> list[dict]: ...


@dataclass
class Tool:
    name: str
    model: type[BaseModel]
    handler: Callable[[Any], Awaitable[Any]]

    def schema(self) -> dict:
        return {
            "name": self.name,
            "description": (self.model.__doc__ or "").strip(),
            "input_schema": self.model.model_json_schema(),
        }


class Toolbox:
    def __init__(self, http: httpx.AsyncClient, retriever: SearchesDocs | None, settings: Settings):
        self.http = http
        self.retriever = retriever
        self.s = settings
        self._tools = {
            t.name: t
            for t in [
                Tool("search_knowledge_base", SearchKnowledgeBase, self._search_kb),
                Tool("check_availability", CheckAvailability, self._check_availability),
                Tool("book_appointment", BookAppointment, self._book_appointment),
            ]
        }

    def schemas(self) -> list[dict]:
        return [t.schema() for t in self._tools.values()]

    async def call(self, name: str, raw_input: dict) -> tuple[str, bool]:
        """Returns (json_string_for_the_model, is_error)."""
        tool = self._tools.get(name)
        if tool is None:
            return _dump({"error": f"Unknown tool '{name}'"}), True
        try:
            args = tool.model.model_validate(raw_input)
        except ValidationError as e:
            return _dump(
                {"error": "Invalid arguments", "details": e.errors(include_url=False)}
            ), True
        try:
            async with asyncio.timeout(self.s.tool_timeout_seconds):
                result = await tool.handler(args)
        except TimeoutError:
            log.warning("tool %s timed out", name)
            return _dump({"error": "The system is slow right now, try again shortly"}), True
        except Exception as e:  # noqa: BLE001 - report every failure back to the model
            log.exception("tool %s failed", name)
            return _dump({"error": f"{type(e).__name__}: {e}"}), True
        return _dump(result), False

    # ---------- handlers ----------

    async def _search_kb(self, args: SearchKnowledgeBase) -> dict:
        if self.retriever is None:
            return {"results": [], "note": "Knowledge base not configured"}
        return {"results": await self.retriever.search(args.query, self.s.rag_top_k)}

    async def _check_availability(self, args: CheckAvailability) -> Any:
        return await self._backend(
            "GET", "/api/slots", params={"specialty": args.specialty, "date": args.date.isoformat()}
        )

    async def _book_appointment(self, args: BookAppointment) -> Any:
        # POST is not idempotent. Because we retry, send an idempotency key so a
        # retried request can never create a double booking (backend must honour it).
        key = hashlib.sha256(args.model_dump_json().encode()).hexdigest()[:32]
        return await self._backend(
            "POST", "/api/appointments", json=args.model_dump(), headers={"Idempotency-Key": key}
        )

    @with_retries
    async def _backend(self, method: str, path: str, **kwargs: Any) -> Any:
        headers = {
            "Authorization": f"Bearer {self.s.backend_api_token}",
            **kwargs.pop("headers", {}),
        }
        r = await self.http.request(
            method, f"{self.s.backend_api_url.rstrip('/')}{path}", headers=headers, **kwargs
        )
        r.raise_for_status()
        return r.json()


def _dump(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, default=str)
