# FDE Agent Starter

An async WhatsApp AI agent for a Gulf clinic: **FastAPI + Claude tool use + pgvector RAG + evals**.
It is built like a real forward-deployed job: it plugs into the customer's channel (WhatsApp),
their system (a booking API) and their knowledge (docs in Postgres).

```
WhatsApp ──webhook──► FastAPI ──ack 200──► (background) Agent loop ──► Claude
                         │                         │
                    verify HMAC              tools (asyncio.gather)
                    de-dup msg id            ├─ search_knowledge_base → Voyage embed → pgvector
                    per-user lock            ├─ check_availability   → customer API (retries)
                                             └─ book_appointment     → customer API (idempotency key)
Web client ──► POST /chat/stream ──► same agent, Server-Sent Events token streaming
```

## Run it

```bash
uv sync                      # installs deps + dev tools
cp .env.example .env         # fill in keys
docker compose up -d db      # Postgres + pgvector
psql "$DATABASE_URL" -f sql/schema.sql
uv run python -m scripts.ingest ./kb      # load your .md/.txt docs
uv run uvicorn app.main:app --reload
```

Try the streaming endpoint:

```bash
curl -N -X POST localhost:8000/chat/stream -H 'content-type: application/json' \
  -d '{"user_id":"shadi","message":"كم سعر تنظيف الأسنان؟"}'
```

For WhatsApp, expose port 8000 (e.g. `ngrok http 8000`) and set the Meta webhook URL to
`https://<your-host>/webhook/whatsapp` with your `WHATSAPP_VERIFY_TOKEN`.

## Tests and evals

```bash
uv run pytest            # 14 fast unit tests, no network
uv run pytest -m eval -v # behavioural evals against the real model (needs ANTHROPIC_API_KEY)
uv run ruff check . && uv run ruff format .
```

## Where each Python skill lives

| Skill | File | What to study |
|---|---|---|
| asyncio, `gather`, `Semaphore`, `Lock`, `timeout` | `agent.py`, `tools.py`, `memory.py` | Parallel tool calls, a global LLM concurrency cap, per-user ordering |
| FastAPI lifespan, BackgroundTasks, SSE | `main.py` | One shared `httpx.AsyncClient` and DB pool, fast webhook ack, streaming |
| Pydantic v2 | `models.py`, `config.py` | Tool schemas generated from models, validation errors fed back to the LLM |
| Resilience | `http.py`, `tools.py` | Retry only 429/5xx with jittered backoff, idempotency keys for POSTs |
| Security | `whatsapp.py` | HMAC signature over the raw body, `compare_digest` |
| RAG | `rag.py`, `sql/schema.sql` | Chunking, batch embedding, HNSW cosine index |
| Testing | `tests/` | `httpx.MockTransport`, fake LLM, FastAPI `TestClient`, eval cases in JSON |

## Exercises (each is a realistic FDE ask)

1. **Redis**: replace `ConversationStore` and `SeenIds` with Redis (lists + `SET NX EX`) so you can run 4 workers.
2. **Queue**: move WhatsApp processing from `BackgroundTasks` to ARQ so nothing is lost on restart.
3. **Observability**: add OpenTelemetry or Langfuse traces per conversation: tokens, latency, tool errors.
4. **Human handoff**: a `handoff_to_staff` tool that posts to the clinic's Slack/WhatsApp group.
5. **Evals**: grow `cases.json` to 30 cases from real (anonymised) chats; track the pass rate per prompt change.
6. **Java bridge**: point `BACKEND_API_URL` at a Spring Boot service secured with Keycloak (client-credentials token).
7. **Threads vs processes**: write a CPU-heavy PDF-to-text ingest step and compare `ThreadPoolExecutor`
   vs `ProcessPoolExecutor` timings. You'll see the GIL directly.

## Production notes

- The in-memory store only works with one process. Use Redis before scaling.
- Patient data: keep logs free of message content (only the last 4 phone digits are logged here) and
  check the client's data-residency requirements before choosing hosting.
- Model name is configurable via `LLM_MODEL`.
