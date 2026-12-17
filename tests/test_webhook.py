"""Webhook tests - no LLM, no network. The agent and WhatsApp client are faked."""

import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from app.agent import AgentResult
from app.config import get_settings
from app.main import app

SECRET = "test-secret"


class FakeAgent:
    def __init__(self) -> None:
        self.calls = 0

    async def run(self, messages: list[dict]) -> AgentResult:
        self.calls += 1
        text = f"echo: {messages[-1]['content']}"
        messages.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
        return AgentResult(text=text)


class FakeWhatsApp:
    def __init__(self) -> None:
        self.sent: list[tuple[str, str]] = []

    async def send_text(self, to: str, body: str) -> None:
        self.sent.append((to, body))


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("WHATSAPP_APP_SECRET", SECRET)
    monkeypatch.setenv("WHATSAPP_VERIFY_TOKEN", "verify-me")
    monkeypatch.setenv("DATABASE_URL", "")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "test")
    get_settings.cache_clear()
    with TestClient(app) as c:
        c.app.state.agent = FakeAgent()
        c.app.state.whatsapp = FakeWhatsApp()
        yield c
    get_settings.cache_clear()


def _payload(msg_id: str = "wamid.1", text: str = "مرحبا") -> bytes:
    return json.dumps(
        {
            "object": "whatsapp_business_account",
            "entry": [
                {
                    "changes": [
                        {
                            "value": {
                                "messages": [
                                    {
                                        "id": msg_id,
                                        "from": "97455550000",
                                        "type": "text",
                                        "text": {"body": text},
                                    }
                                ]
                            }
                        }
                    ]
                }
            ],
        },
        ensure_ascii=False,
    ).encode()


def _sign(body: bytes) -> str:
    return "sha256=" + hmac.new(SECRET.encode(), body, hashlib.sha256).hexdigest()


def test_verification_handshake(client):
    r = client.get(
        "/webhook/whatsapp",
        params={"hub.mode": "subscribe", "hub.verify_token": "verify-me", "hub.challenge": "42"},
    )
    assert r.status_code == 200 and r.text == "42"


def test_verification_wrong_token(client):
    r = client.get(
        "/webhook/whatsapp",
        params={"hub.mode": "subscribe", "hub.verify_token": "nope", "hub.challenge": "42"},
    )
    assert r.status_code == 403


def test_rejects_bad_signature(client):
    body = _payload()
    r = client.post(
        "/webhook/whatsapp", content=body, headers={"X-Hub-Signature-256": "sha256=bad"}
    )
    assert r.status_code == 401
    assert client.app.state.whatsapp.sent == []


def test_valid_message_gets_reply(client):
    body = _payload(text="مرحبا")
    r = client.post("/webhook/whatsapp", content=body, headers={"X-Hub-Signature-256": _sign(body)})
    assert r.status_code == 200
    assert client.app.state.whatsapp.sent == [("97455550000", "echo: مرحبا")]


def test_duplicate_delivery_processed_once(client):
    body = _payload(msg_id="wamid.dup")
    headers = {"X-Hub-Signature-256": _sign(body)}
    client.post("/webhook/whatsapp", content=body, headers=headers)
    client.post("/webhook/whatsapp", content=body, headers=headers)
    assert client.app.state.agent.calls == 1


def test_status_update_is_acknowledged(client):
    body = json.dumps(
        {
            "object": "whatsapp_business_account",
            "entry": [{"changes": [{"value": {"statuses": [{}]}}]}],
        }
    ).encode()
    r = client.post("/webhook/whatsapp", content=body, headers={"X-Hub-Signature-256": _sign(body)})
    assert r.status_code == 200
    assert client.app.state.agent.calls == 0
