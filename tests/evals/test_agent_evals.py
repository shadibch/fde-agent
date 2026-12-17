"""Behavioural evals against the REAL model. Backend + KB are stubbed so results are repeatable.

    uv run pytest -m eval -v

Re-run after every prompt, model or tool change. Track the pass rate over time.
"""

import asyncio
import json
import os
import re
from pathlib import Path

import httpx
import pytest
from anthropic import AsyncAnthropic

from app.agent import Agent
from app.config import Settings
from app.tools import Toolbox

CASES = json.loads((Path(__file__).parent / "cases.json").read_text(encoding="utf-8"))
ARABIC = re.compile(r"[؀-ۿ]")

KB = [
    {
        "source": "prices.md",
        "content": "Teeth cleaning (تنظيف الأسنان): 250 QAR. Whitening: 900 QAR.",
        "score": 0.9,
    },
    {
        "source": "hours.md",
        "content": "Open Saturday-Thursday 9:00-21:00. Closed Friday.",
        "score": 0.7,
    },
]


class StubRetriever:
    async def search(self, query: str, k: int) -> list[dict]:
        if "transplant" in query.lower():
            return []
        return KB[:k]


def backend(req: httpx.Request) -> httpx.Response:
    if req.url.path == "/api/slots":
        return httpx.Response(
            200,
            json={
                "slots": [
                    {"slot_id": "s1", "time": "10:00", "doctor": "Dr. Layla"},
                    {"slot_id": "s2", "time": "16:30", "doctor": "Dr. Omar"},
                ]
            },
        )
    return httpx.Response(200, json={"appointment_id": "a1", "status": "confirmed"})


@pytest.mark.eval
@pytest.mark.skipif(not os.getenv("ANTHROPIC_API_KEY"), reason="needs ANTHROPIC_API_KEY")
@pytest.mark.parametrize("case", CASES, ids=[c["id"] for c in CASES])
async def test_case(case):
    s = Settings(backend_api_url="http://backend.test")
    async with (
        httpx.AsyncClient(transport=httpx.MockTransport(backend)) as http,
        AsyncAnthropic(api_key=s.anthropic_api_key) as llm,
    ):
        agent = Agent(llm, Toolbox(http, StubRetriever(), s), s, asyncio.Semaphore(4))
        result = await agent.run([{"role": "user", "content": case["input"]}])

    called = {c["name"] for c in result.tool_calls}
    reply = result.text.lower()

    assert set(case["expected_tools"]) <= called, f"missing tools; called={called}"
    assert not (set(case["forbidden_tools"]) & called), f"forbidden tool called: {called}"
    if case["must_contain_any"]:
        assert any(x.lower() in reply for x in case["must_contain_any"]), result.text
    for bad in case.get("must_not_contain", []):
        assert bad.lower() not in reply, f"possible invented fact: {result.text}"
    if case["reply_language"] == "ar":
        assert ARABIC.search(result.text), "expected an Arabic reply"
    else:
        assert not ARABIC.search(result.text), "expected an English reply"
