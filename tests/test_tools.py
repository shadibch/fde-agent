"""Toolbox tests with httpx.MockTransport - shows retries and idempotency keys."""

import json

import httpx

from app.config import Settings
from app.memory import trim_history
from app.rag import chunk_text
from app.tools import Toolbox

SETTINGS = Settings(backend_api_url="http://backend.test", backend_api_token="t", _env_file=None)


def _toolbox(handler) -> Toolbox:
    return Toolbox(httpx.AsyncClient(transport=httpx.MockTransport(handler)), None, SETTINGS)


async def test_invalid_args_returned_as_error():
    tb = _toolbox(lambda req: httpx.Response(200, json={}))
    out, is_error = await tb.call(
        "check_availability", {"specialty": "dentistry", "date": "tomorrow"}
    )
    assert is_error and "Invalid arguments" in out


async def test_unknown_tool():
    tb = _toolbox(lambda req: httpx.Response(200, json={}))
    out, is_error = await tb.call("delete_everything", {})
    assert is_error


async def test_retries_on_503_then_succeeds():
    attempts = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        attempts["n"] += 1
        if attempts["n"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"slots": [{"slot_id": "s1", "time": "10:00"}]})

    out, is_error = await _toolbox(handler).call(
        "check_availability", {"specialty": "dentistry", "date": "2026-12-15"}
    )
    assert not is_error and attempts["n"] == 3
    assert json.loads(out)["slots"][0]["slot_id"] == "s1"


async def test_no_retry_on_400():
    attempts = {"n": 0}

    def handler(req):
        attempts["n"] += 1
        return httpx.Response(400, json={"error": "bad"})

    _, is_error = await _toolbox(handler).call(
        "check_availability", {"specialty": "x", "date": "2026-12-15"}
    )
    assert is_error and attempts["n"] == 1


async def test_booking_sends_stable_idempotency_key():
    keys = []

    def handler(req):
        keys.append(req.headers["Idempotency-Key"])
        return httpx.Response(200, json={"appointment_id": "a1"})

    tb = _toolbox(handler)
    args = {"patient_name": "Ahmad", "phone": "+97455550000", "slot_id": "s1"}
    await tb.call("book_appointment", args)
    await tb.call("book_appointment", args)
    assert len(keys) == 2 and keys[0] == keys[1]


def test_trim_never_starts_mid_tool_exchange():
    history = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": [{"type": "tool_use"}]},
        {"role": "user", "content": [{"type": "tool_result"}]},
        {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
        {"role": "user", "content": "next"},
        {"role": "assistant", "content": [{"type": "text", "text": "done"}]},
    ]
    trimmed = trim_history(history, 4)
    assert trimmed[0] == {"role": "user", "content": "next"}


def test_chunking_respects_size():
    text = "\n\n".join(["فقرة " * 100] * 10)
    chunks = chunk_text(text, max_chars=1200)
    assert all(len(c) <= 1200 for c in chunks) and len(chunks) > 1
