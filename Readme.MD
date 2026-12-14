# Multi-Source RAG Router

A FastAPI chatbot that decides **where** to look before it answers. An LLM intent classifier routes each question to a **RAG knowledge base** (Qatar facts in Qdrant), a **live external API** (Superhero API), **both at once**, or neither, and every answer cites the source it actually used.

**Stack:** FastAPI · Groq (Llama 3.1) · Qdrant (in-memory) · sentence-transformers · httpx · pytest

> Originally built as a take-home AI engineering task (single `POST /ask` endpoint, real hosted LLM, source citations, tests).

```mermaid
flowchart LR
    Q[Question + history] --> I[LLM intent classifier<br/>intent · reformed query · hero name]
    I -->|DATASET| R[(Qdrant RAG<br/>MiniLM embeddings)]
    I -->|SUPERHERO| H[Superhero API]
    I -->|BOTH| P[Run both concurrently]
    P --> R
    P --> H
    I -->|UNKNOWN| X[Polite refusal]
    R --> G[Answer LLM<br/>per-intent prompt]
    H --> G
    G --> A[Answer + source + intent]
```

---

## Setup
**1. Clone the repo**
```bash
git clone https://github.com/Muhammad-Hussain-ML/multi-source-rag-router.git
cd multi-source-rag-router
```
**2. Install dependencies**
```bash
pip install -r requirements.txt
```
**3. Set up environment variables**
```bash
cp .env.example .env
```
Then fill in your keys in `.env`:
- `GROQ_API_KEY` — from [console.groq.com](https://console.groq.com)
- `SUPERHERO_API_TOKEN` — from [superheroapi.com](https://superheroapi.com) (sign in with GitHub)

---

## Run
```bash
uvicorn main:app --reload
```
Server starts at `http://localhost:8000`. The Qatar knowledge base loads into memory on startup — this takes a few seconds on first boot.

---

## Usage
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "What is the capital of Qatar?", "session_id": "user-1"}'
```
Response:
```json
{
  "answer": "The capital of Qatar is Doha...",
  "source": "Qatar Knowledge Base",
  "intent": "DATASET"
}
```
`session_id` is optional but recommended — if omitted, the request falls back to a shared `"default"` session, meaning all anonymous callers share the same conversation history. Pass a unique value (e.g. a UUID) per user to keep histories isolated.

`intent` is included alongside `source` as a diagnostic field — it shows which classification path (`DATASET` / `SUPERHERO` / `BOTH` / `UNKNOWN`) produced this answer, useful for debugging misclassifications on top of the required source citation.

Example `BOTH`-intent request and response via Swagger UI:

![Example BOTH query](./screenshots/both_query_example.png)

Or open `http://localhost:8000/docs` in your browser for the interactive Swagger UI.

Health check:
```bash
curl http://localhost:8000/health
```

---

## How It Works
1. An LLM intent-classification step reads the question (+ last 5 turns of history) and returns an intent (`DATASET` / `SUPERHERO` / `BOTH` / `UNKNOWN`), a reformed query, and an extracted hero name if relevant.
2. Based on intent, the router calls Qdrant retrieval, the Superhero API, both concurrently, or neither.
3. A response-generation step (a separate prompt per intent, to avoid irrelevant instructions and save tokens) produces the answer and declares which source(s) it actually used — this drives the `source` field, so a response never falsely cites a source it didn't use.

**LLM:** Groq (`llama-3.1-8b-instant`) — chosen for fast inference and a generous free tier requiring no credit card. For production use, `llama-3.3-70b-versatile` would be the better choice for stronger reasoning and higher token limits, but the 8B model handles this assessment's scope reliably. Note: the free tier has a daily token cap (500K TPD as tested) which was hit once during development testing — worth knowing if evaluating this repo with heavy or repeated live testing.

---

## Testing
Run the automated test suite:
```bash
pytest tests/test_chatbot.py -v
```
Note: Tests 1–5 and 7 make live calls to Groq and the Superhero API to verify real integration — they may occasionally fail due to free-tier rate limits or LLM non-determinism, not code defects. Tests 8–9 are fully mocked and deterministic.

## Manual Verification
`manual_test_suite.py` runs 30 live end-to-end scenarios against a running server (straightforward queries, tricky retrieval, edge cases, misspellings, Arabic input, multi-turn history) and prints pass/fail per case. Run with the server already up:
```bash
python manual_test_suite.py
```
This is separate from the pytest suite — it's a broader live smoke test, not unit tests.

---

## Known Behaviors and Limitations
- **Chat history** is in-memory per session and resets on server restart. Redis would be the production swap for persistence and true thread safety.
- **Superhero API first-match behavior** — searching "Batman" may return Batman Beyond (Terry McGinnis) instead of Bruce Wayne, as the API returns the first result for a name. Use more specific names (e.g. "Bruce Wayne") if the wrong variant is returned. The intent-classification step also corrects minor misspellings before querying the API (e.g. "Spidermaan" → "Spider-Man"), but if a name is too garbled to resolve, the API returns no match and the bot responds with a "couldn't find that hero" message rather than guessing.
- **Language** — the bot does not enforce a fixed response language. In testing, Arabic questions were sometimes answered in Arabic and sometimes in English, since no explicit language instruction is set in the prompts. This is inconsistent behavior, not a designed feature — enforcing a consistent response language (e.g. detecting input language and matching it deliberately, or forcing English) would be a next step.
- **Prompt injection** — out of scope for this assessment. In production, inserted content (chunks, hero bios) would be delimited and structured tool-calling used instead of raw string interpolation.
- **Qdrant runs in-memory** — no separate vector database server needed.
- **Logging** — currently limited to a few targeted `print()` statements added during debugging (e.g. Groq API failures in `intent.py`). No structured logging framework is in place. For production, this would be replaced with proper logging (e.g. Python's `logging` module or structured JSON logs) with log levels, request IDs, and centralized aggregation.
