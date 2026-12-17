"""The agent loop: Claude + tool use, with a blocking `run` and a streaming `stream`.

Both methods MUTATE `messages` in place (appending assistant turns and tool results)
so the caller can persist the full transcript afterwards.
"""

import asyncio
import datetime as dt
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
from typing import Any
from zoneinfo import ZoneInfo

from anthropic import AsyncAnthropic

from app.config import Settings
from app.tools import Toolbox

FALLBACK = (
    "عذراً، لم أتمكن من إكمال طلبك. سيتواصل معك أحد موظفينا قريباً.\n"
    "Sorry, I couldn't complete that. A staff member will contact you shortly."
)

SYSTEM_PROMPT = """You are the WhatsApp assistant of a private clinic in Qatar.
Today is {today} ({tz}).

Rules:
- Reply in the patient's language: Arabic (Gulf dialect is fine) or English.
- Use search_knowledge_base before stating prices, services, hours or policies. Never invent them.
- Booking flow: check_availability -> offer slots -> get explicit confirmation of ONE slot
  plus the patient's name -> book_appointment.
- Never diagnose or give medication doses. For urgent symptoms (chest pain, difficulty
  breathing, heavy bleeding) tell the patient to call 999 or go to the nearest emergency
  department immediately.
- This is WhatsApp: keep replies short, no markdown tables."""


@dataclass
class AgentResult:
    text: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _dump_blocks(content: list[Any]) -> list[dict]:
    # Plain dicts (not SDK objects) so the transcript can go to Redis/Postgres as JSON.
    return [b.model_dump(mode="json", exclude_none=True) for b in content]


class Agent:
    def __init__(
        self,
        client: AsyncAnthropic,
        toolbox: Toolbox,
        settings: Settings,
        semaphore: asyncio.Semaphore,
    ):
        self.client = client
        self.toolbox = toolbox
        self.s = settings
        self.sem = semaphore

    def _system(self) -> str:
        tz = ZoneInfo(self.s.timezone)
        today = dt.datetime.now(tz).strftime("%A %Y-%m-%d")
        return SYSTEM_PROMPT.format(today=today, tz=self.s.timezone)

    def _params(self, messages: list[dict]) -> dict[str, Any]:
        return {
            "model": self.s.llm_model,
            "max_tokens": self.s.llm_max_tokens,
            "system": self._system(),
            "tools": self.toolbox.schemas(),
            "messages": messages,
        }

    async def run(self, messages: list[dict]) -> AgentResult:
        calls: list[dict[str, Any]] = []
        for _ in range(self.s.agent_max_turns):
            async with self.sem:  # caps concurrent LLM calls across ALL users
                resp = await self.client.messages.create(**self._params(messages))
            messages.append({"role": "assistant", "content": _dump_blocks(resp.content)})
            if resp.stop_reason != "tool_use":
                text = "".join(b.text for b in resp.content if b.type == "text")
                return AgentResult(text=text, tool_calls=calls)
            messages.append({"role": "user", "content": await self._run_tools(resp.content, calls)})
        return AgentResult(text=FALLBACK, tool_calls=calls)

    async def stream(self, messages: list[dict]) -> AsyncIterator[str]:
        """Yields text deltas as they arrive; runs tools between turns."""
        for _ in range(self.s.agent_max_turns):
            async with self.sem:
                async with self.client.messages.stream(**self._params(messages)) as s:
                    async for text in s.text_stream:
                        yield text
                    final = await s.get_final_message()
            messages.append({"role": "assistant", "content": _dump_blocks(final.content)})
            if final.stop_reason != "tool_use":
                return
            messages.append({"role": "user", "content": await self._run_tools(final.content, [])})
        yield FALLBACK

    async def _run_tools(self, content: list[Any], calls: list[dict]) -> list[dict]:
        uses = [b for b in content if b.type == "tool_use"]
        # Independent tool calls run concurrently (asyncio.gather).
        outputs = await asyncio.gather(*(self.toolbox.call(b.name, b.input) for b in uses))
        results = []
        for b, (out, is_error) in zip(uses, outputs, strict=True):
            calls.append({"name": b.name, "input": b.input, "is_error": is_error})
            results.append(
                {"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": is_error}
            )
        return results
