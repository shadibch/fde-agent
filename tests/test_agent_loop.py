"""Agent loop with a scripted fake LLM: tool_use -> tool_result -> final answer."""

import asyncio

import httpx
from anthropic.types import Message

from app.agent import Agent
from app.config import Settings
from app.tools import Toolbox

S = Settings(backend_api_url="http://backend.test", _env_file=None)


def _msg(content: list[dict], stop_reason: str) -> Message:
    return Message.model_validate(
        {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "test",
            "content": content,
            "stop_reason": stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 1, "output_tokens": 1},
        }
    )


class ScriptedMessages:
    def __init__(self, replies: list[Message]):
        self.replies = replies
        self.seen: list[list[dict]] = []

    async def create(self, **params):
        self.seen.append(list(params["messages"]))
        return self.replies.pop(0)


class FakeLLM:
    def __init__(self, replies):
        self.messages = ScriptedMessages(replies)


async def test_tool_loop_runs_tools_and_returns_text():
    llm = FakeLLM(
        [
            _msg(
                [
                    {
                        "type": "tool_use",
                        "id": "tu_1",
                        "name": "check_availability",
                        "input": {"specialty": "dentistry", "date": "2026-12-15"},
                    }
                ],
                "tool_use",
            ),
            _msg([{"type": "text", "text": "We have 10:00 with Dr. Layla."}], "end_turn"),
        ]
    )
    backend = httpx.MockTransport(
        lambda r: httpx.Response(200, json={"slots": [{"slot_id": "s1"}]})
    )
    agent = Agent(
        llm, Toolbox(httpx.AsyncClient(transport=backend), None, S), S, asyncio.Semaphore(1)
    )

    messages = [{"role": "user", "content": "dentist tomorrow?"}]
    result = await agent.run(messages)

    assert result.text == "We have 10:00 with Dr. Layla."
    assert [c["name"] for c in result.tool_calls] == ["check_availability"]
    # transcript: user, assistant(tool_use), user(tool_result), assistant(text)
    assert [m["role"] for m in messages] == ["user", "assistant", "user", "assistant"]
    tool_result = messages[2]["content"][0]
    assert tool_result["tool_use_id"] == "tu_1" and tool_result["is_error"] is False
