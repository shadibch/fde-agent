"""FastAPI entrypoint.

Endpoints
- GET  /health
- GET  /webhook/whatsapp   Meta verification handshake
- POST /webhook/whatsapp   incoming messages -> ack fast -> process in background
- POST /chat/stream        web chat, Server-Sent Events token streaming
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from anthropic import AsyncAnthropic
from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.responses import PlainTextResponse, StreamingResponse
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool
from pydantic import ValidationError

from app.agent import FALLBACK, Agent
from app.config import get_settings
from app.memory import ConversationStore, SeenIds
from app.models import ChatRequest, WAMessage, WAWebhook
from app.rag import Retriever
from app.tools import Toolbox
from app.whatsapp import WhatsAppClient, verify_signature

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")
ERROR_EVENT = f"event: error\ndata: {json.dumps({'message': FALLBACK}, ensure_ascii=False)}\n\n"


async def _configure_conn(conn) -> None:  # type: ignore[no-untyped-def]
    await register_vector_async(conn)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    s = get_settings()
    # ONE shared client = connection pooling. Never create a client per request.
    http = httpx.AsyncClient(
        timeout=httpx.Timeout(20.0, connect=5.0),
        limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
    )
    pool: AsyncConnectionPool | None = None
    retriever: Retriever | None = None
    if s.database_url:
        pool = AsyncConnectionPool(
            s.database_url, open=False, min_size=1, max_size=10, configure=_configure_conn
        )
        await pool.open()
        retriever = Retriever(pool, http, s)
    else:
        log.warning("DATABASE_URL not set: RAG disabled")

    llm = AsyncAnthropic(api_key=s.anthropic_api_key, max_retries=3)
    app.state.agent = Agent(
        llm, Toolbox(http, retriever, s), s, asyncio.Semaphore(s.llm_max_concurrency)
    )
    app.state.whatsapp = WhatsAppClient(http, s)
    app.state.store = ConversationStore()
    app.state.seen = SeenIds()
    try:
        yield
    finally:
        await llm.close()
        await http.aclose()
        if pool is not None:
            await pool.close()


app = FastAPI(title="FDE Agent Starter", lifespan=lifespan)


@app.get("/health")
async def health() -> dict:
    return {"status": "ok"}


# ---------- WhatsApp ----------


@app.get("/webhook/whatsapp", response_class=PlainTextResponse)
async def verify_webhook(
    mode: str = Query(alias="hub.mode"),
    token: str = Query(alias="hub.verify_token"),
    challenge: str = Query(alias="hub.challenge"),
) -> str:
    s = get_settings()
    if mode == "subscribe" and s.whatsapp_verify_token and token == s.whatsapp_verify_token:
        return challenge
    raise HTTPException(status_code=403, detail="Verification failed")


@app.post("/webhook/whatsapp")
async def receive_webhook(request: Request, background: BackgroundTasks) -> dict:
    s = get_settings()
    raw = await request.body()  # raw bytes: the signature is computed over these
    if not s.whatsapp_app_secret:
        log.warning("WHATSAPP_APP_SECRET not set: signature check skipped (dev only!)")
    elif not verify_signature(
        raw, request.headers.get("X-Hub-Signature-256"), s.whatsapp_app_secret
    ):
        raise HTTPException(status_code=401, detail="Bad signature")

    try:
        payload = WAWebhook.model_validate_json(raw)
    except ValidationError:
        return {"status": "ignored"}  # status updates etc. - always 200 so Meta stops retrying

    for msg in payload.text_messages():
        if request.app.state.seen.check_and_add(msg.id):
            # Ack within Meta's timeout; the LLM work happens after the response.
            # Production: push to a queue (ARQ / Celery / Redis Streams) instead.
            background.add_task(handle_whatsapp_message, request.app, msg)
    return {"status": "ok"}


async def handle_whatsapp_message(app: FastAPI, msg: WAMessage) -> None:
    store: ConversationStore = app.state.store
    agent: Agent = app.state.agent
    assert msg.text is not None
    user = msg.from_
    async with store.lock(user):
        messages = store.get(user)
        messages.append({"role": "user", "content": msg.text.body})
        try:
            result = await agent.run(messages)
            reply = result.text or FALLBACK
            store.save(user, messages)  # only persist complete, valid transcripts
            log.info("user=%s tools=%s", user[-4:], [c["name"] for c in result.tool_calls])
        except Exception:
            log.exception("agent failed for user=%s", user[-4:])
            reply = FALLBACK
        try:
            await app.state.whatsapp.send_text(user, reply)
        except Exception:
            log.exception("failed to send WhatsApp reply to user=%s", user[-4:])


# ---------- Web chat (SSE streaming) ----------


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest, request: Request) -> StreamingResponse:
    store: ConversationStore = request.app.state.store
    agent: Agent = request.app.state.agent
    user = f"web:{req.user_id}"

    async def events() -> AsyncIterator[str]:
        async with store.lock(user):
            messages = store.get(user)
            messages.append({"role": "user", "content": req.message})
            try:
                async for delta in agent.stream(messages):
                    yield f"data: {json.dumps({'delta': delta}, ensure_ascii=False)}\n\n"
                store.save(user, messages)
                yield "event: done\ndata: {}\n\n"
            except Exception:
                log.exception("stream failed")
                yield ERROR_EVENT

    return StreamingResponse(events(), media_type="text/event-stream")
