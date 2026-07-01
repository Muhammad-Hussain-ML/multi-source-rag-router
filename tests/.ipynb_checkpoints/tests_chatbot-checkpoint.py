"""
tests/test_chatbot.py
---------------------
Test cases covering the core logic of the Qatar & Superhero chatbot.

What is tested and why:
    1. Intent → DATASET               : wrong routing breaks all Qatar answers
    2. Intent → SUPERHERO             : wrong routing breaks all hero answers
    3. Intent → UNKNOWN (off-topic)   : fallback path must work
    4. Intent → UNKNOWN (non-Qatar)   : non-Qatar location must not route to DATASET
    5. Intent → BOTH                  : most complex path — requires both sources
    6. Qdrant retrieval               : if retrieval breaks, dataset answers break silently
    7. Superhero API (async)          : verifies real async API integration
    8. Intent out-of-enum (mocked)    : invalid LLM value must be forced to UNKNOWN
    9. Misclassified → no false source (mocked): source must be N/A when LLM has no context

NOTE ON TEST TYPES:
    Tests 1-5 and 7 make live API calls (Groq + Superhero API) to verify real
    integration. They may occasionally fail due to rate limits (Groq free tier:
    30 req/min) or LLM non-determinism — not because the code is broken.
    Tests 8-9 are fully mocked and deterministic — safe to run in CI repeatedly.

What is deliberately not tested:

    - generator.py with live LLM calls (non-deterministic output)
    - /ask endpoint end-to-end (requires all services running simultaneously)

Run with:
    pytest tests/test_chatbot.py -v
"""

import os
import sys
import json
import pytest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from dotenv import load_dotenv
load_dotenv()

from src.intent import call_intent_llm
from src.superhero import search_superhero
from src.retriever import retrieve
from src.generator import call_answer_llm
from prepare_data import initialize_knowledge_base
from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


# ── Shared fixtures ───────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def embedding_model():
    """Load the embedding model once for the whole test session."""
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@pytest.fixture(scope="session")
def qdrant_client(embedding_model):
    """Initialize an in-memory Qdrant collection loaded with Qatar data."""
    qatar_txt_path = os.path.join(os.path.dirname(__file__), "..", "data", "qatar_data.txt")
    with open(qatar_txt_path, "r", encoding="utf-8") as f:
        text = f.read()

    client = QdrantClient(":memory:")
    initialize_knowledge_base(
        text=text,
        collection_name="qatar_knowledge",
        model=embedding_model,
        client=client,
    )
    return client


# ── Test 1: Intent → DATASET ──────────────────────────────────────────────────

def test_intent_dataset():
    """A clear Qatar question must be classified as DATASET."""
    result = call_intent_llm("What is the climate like in Qatar?")

    assert result["intent"] == "DATASET", f"Expected DATASET, got {result['intent']}"
    assert result["reformed_query"] is not None
    assert result["hero_name"] is None


# ── Test 2: Intent → SUPERHERO ────────────────────────────────────────────────

def test_intent_superhero():
    """A clear superhero question must be classified as SUPERHERO with a hero name."""
    result = call_intent_llm("Tell me about Spider-Man's powers")

    assert result["intent"] == "SUPERHERO", f"Expected SUPERHERO, got {result['intent']}"
    assert result["hero_name"] is not None
    assert result["hero_name"].lower() in ["spider-man", "spiderman"]


# ── Test 3: Intent → UNKNOWN (off-topic) ─────────────────────────────────────

def test_intent_unknown_offtopic():
    """An off-topic question must be classified as UNKNOWN."""
    result = call_intent_llm("What is the best pizza recipe?")

    assert result["intent"] == "UNKNOWN", f"Expected UNKNOWN, got {result['intent']}"
    assert result["reformed_query"] is None
    assert result["hero_name"] is None


# ── Test 4: Intent → UNKNOWN (non-Qatar location) ────────────────────────────

def test_intent_unknown_non_qatar_location():
    """
    A weather/location question about a non-Qatar place must be UNKNOWN not DATASET.
    This was a real failure case found during testing.
    """
    result = call_intent_llm("What is the weather in London?")

    assert result["intent"] == "UNKNOWN", (
        f"Expected UNKNOWN for non-Qatar location, got {result['intent']} — "
        "non-Qatar location questions must not route to DATASET"
    )


# ── Test 5: Intent → BOTH ─────────────────────────────────────────────────────

def test_intent_both():
    """A question referencing both Qatar and a superhero must be classified as BOTH."""
    result = call_intent_llm("Tell me about Qatar's economy and also about Batman")

    assert result["intent"] == "BOTH", f"Expected BOTH, got {result['intent']}"
    assert result["reformed_query"] is not None
    assert result["hero_name"] is not None
    assert "batman" in result["hero_name"].lower()


# ── Test 6: Qdrant retrieval returns relevant chunks ─────────────────────────

def test_retrieval_returns_relevant_chunks(embedding_model, qdrant_client):
    """Retriever must return non-empty results with expected fields for a Qatar query."""
    results = retrieve(
        model=embedding_model,
        k=3,
        collection_name="qatar_knowledge",
        query="What is the economy of Qatar?",
        client=qdrant_client,
    )

    assert len(results) > 0, "Retriever returned no results"
    assert results[0]["score"] > 0

    for r in results:
        assert "text" in r
        assert "topic" in r
        assert "source" in r
        assert "chunk_id" in r


# ── Test 7: Superhero API (async) ─────────────────────────────────────────────

@pytest.mark.asyncio
async def test_superhero_api_returns_valid_structure():
    """Superhero API must return a successful response with results for a known hero."""
    result = await search_superhero("Batman")

    assert result.get("response") == "success", (
        f"Expected success, got {result.get('response')} — {result.get('error', '')}"
    )
    assert len(result.get("results", [])) > 0

    hero = result["results"][0]
    assert "name" in hero
    assert "powerstats" in hero
    assert "biography" in hero


# ── Test 8: Out-of-enum intent forced to UNKNOWN (mocked) ────────────────────

def test_intent_invalid_value_forced_to_unknown(monkeypatch):
    """
    If the LLM returns an intent value outside the 4 valid options,
    intent.py must force it to UNKNOWN. Does NOT make a real API call.
    """
    from unittest.mock import MagicMock, patch

    fake_content = json.dumps({
        "intent": "MAYBE",           # invalid — not one of the 4 valid intents
        "reformed_query": "something",
        "hero_name": None,
    })

    mock_response = MagicMock()
    mock_response.choices[0].message.content = fake_content

    with patch("src.intent.client.chat.completions.create", return_value=mock_response):
        result = call_intent_llm("What is the weather in Paris?")

    assert result["intent"] == "UNKNOWN", (
        f"Invalid intent 'MAYBE' should be forced to UNKNOWN, got {result['intent']}"
    )
    assert result["reformed_query"] is None
    assert result["hero_name"] is None


# ── Test 9: Misclassified query → source must not be false (mocked) ───────────

def test_misclassified_query_source_is_na_when_no_context_used(monkeypatch):
    """
    When the LLM effectively has no relevant context and declares used_sources=[],
    the response source must be 'N/A' — not 'Qatar Knowledge Base'.

    This tests the used_sources-driven source field (Instruction 2 fix).
    Mocked — does NOT make a real Groq API call.

    Known limitation being documented: before this fix, misclassified queries
    (e.g. 'weather in London' routed as DATASET) would return source: 'Qatar
    Knowledge Base' even when the LLM answered 'I don't have that information'.
    """
    from unittest.mock import MagicMock, patch

    # Simulate LLM finding no usable context — returns empty used_sources
    fake_content = json.dumps({
        "answer": "I don't have enough information about that in my Qatar knowledge base.",
        "used_sources": [],
    })

    mock_response = MagicMock()
    mock_response.choices[0].message.content = fake_content

    with patch("src.generator.client.chat.completions.create", return_value=mock_response):
        answer, source = call_answer_llm(
            question="What is the weather in London?",
            intent="DATASET",                   # simulates the misclassification
            context={"dataset": []},            # empty chunks — nothing retrieved
            history=[],
        )

    assert source == "N/A", (
        f"When LLM uses no context, source must be 'N/A', got '{source}'"
    )
    assert "don't have enough information" in answer.lower() or answer != ""