"""WhatsApp Cloud API: webhook signature check + sending replies."""

import hashlib
import hmac

import httpx

from app.config import Settings
from app.http import with_retries

MAX_BODY = 4096  # WhatsApp text message limit


def verify_signature(body: bytes, header: str | None, app_secret: str) -> bool:
    """Validate X-Hub-Signature-256 against the RAW request body."""
    if not header or not header.startswith("sha256="):
        return False
    expected = hmac.new(app_secret.encode(), body, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, header.removeprefix("sha256="))


class WhatsAppClient:
    def __init__(self, http: httpx.AsyncClient, settings: Settings):
        self.http = http
        self.s = settings

    @with_retries
    async def send_text(self, to: str, body: str) -> None:
        url = (
            f"https://graph.facebook.com/{self.s.whatsapp_api_version}/"
            f"{self.s.whatsapp_phone_number_id}/messages"
        )
        r = await self.http.post(
            url,
            headers={"Authorization": f"Bearer {self.s.whatsapp_access_token}"},
            json={
                "messaging_product": "whatsapp",
                "to": to,
                "type": "text",
                "text": {"body": body[:MAX_BODY]},
            },
        )
        r.raise_for_status()
