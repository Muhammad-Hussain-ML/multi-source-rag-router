import os

from fastapi import FastAPI
from pydantic import BaseModel, field_validator
from contextlib import asynccontextmanager
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer

from prepare_data import initialize_knowledge_base
from src.router import route_query

# ── Load environment variables ────────────────────────────────────────────────
load_dotenv()

# ── Constants ─────────────────────────────────────────────────────────────────
COLLECTION_NAME = "qatar_knowledge"
MAX_HISTORY     = 5       # last N message pairs kept per session


# ── Shared state (loaded once at startup, reused on every request) ────────────
class AppState:
    model: SentenceTransformer = None
    qdrant_client: QdrantClient = None
    # Keyed by session_id — prevents concurrent users bleeding into each other's history.
    # Not thread-safe under high concurrency; Redis would be the production swap.
    chat_histories: dict[str, list[dict]] = {}

state = AppState()


# ── Lifespan: runs once on startup ────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    print("Starting up...")

    print("Loading embedding model...")
    state.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    print("Initializing Qdrant knowledge base...")
    state.qdrant_client = QdrantClient(":memory:")

    qatar_txt_path = os.path.join(os.path.dirname(__file__), "data", "qatar_data.txt")
    with open(qatar_txt_path, "r", encoding="utf-8") as f:
        qatar_text = f.read()

    initialize_knowledge_base(
        text=qatar_text,
        collection_name=COLLECTION_NAME,
        model=state.model,
        client=state.qdrant_client,
    )

    print("Startup complete. Ready to accept requests.")
    yield

    print("Shutting down.")


# ── FastAPI app ───────────────────────────────────────────────────────────────
app = FastAPI(
    title="Qatar & Superhero Chatbot",
    description="Answers questions about Qatar and superheroes using RAG + LLM.",
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request / Response schemas ────────────────────────────────────────────────
class AskRequest(BaseModel):
    question: str
    session_id: str = "default"   # client-provided session id; falls back to "default"

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, v):
        if not v or not v.strip():
            raise ValueError("Question must not be empty.")
        return v.strip()


class AskResponse(BaseModel):
    answer: str
    source: str
    intent: str


# ── History helpers ───────────────────────────────────────────────────────────
def get_history(session_id: str) -> list[dict]:
    """Return the last MAX_HISTORY message pairs for this session."""
    history = state.chat_histories.get(session_id, [])
    return history[-(MAX_HISTORY * 2):]


def save_to_history(session_id: str, question: str, answer: str):
    """Append the latest question + answer to this session's history."""
    history = state.chat_histories.get(session_id, [])
    history.append({"role": "user",      "content": question})
    history.append({"role": "assistant", "content": answer})
    # Trim to avoid unbounded growth
    state.chat_histories[session_id] = history[-(MAX_HISTORY * 2):]


# ── Endpoint ──────────────────────────────────────────────────────────────────
@app.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest):
    """
    Accept a natural language question and return an answer with source citation.

    The bot automatically detects whether the question is about:
    - Qatar (answered from the Qatar knowledge base)
    - A superhero (answered from the Superhero API)
    - Both (answered from both sources)
    - Neither (politely declined)
    """
    history = get_history(request.session_id)

    result = await route_query(
        question=request.question,
        history=history,
        model=state.model,
        qdrant_client=state.qdrant_client,
        collection_name=COLLECTION_NAME,
    )

    save_to_history(request.session_id, request.question, result["answer"])

    return AskResponse(
        answer=result["answer"],
        source=result["source"],
        intent=result["intent"],
    )


# ── Health check ──────────────────────────────────────────────────────────────
@app.get("/health")
def health():
    """Quick liveness check."""
    return {
        "status": "ok",
        "qdrant": "in-memory",
        "collection": COLLECTION_NAME,
        "active_sessions": len(state.chat_histories),
    }