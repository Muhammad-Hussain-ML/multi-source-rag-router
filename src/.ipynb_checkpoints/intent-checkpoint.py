import os
import json
from groq import Groq
from prompts import INTENT_PROMPT


from dotenv import load_dotenv

load_dotenv()
client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.1-8b-instant"

VALID_INTENTS = {"DATASET", "SUPERHERO", "BOTH", "UNKNOWN"}


def call_intent_llm(question: str, history: list[dict] | None = None) -> dict:
    """
    Classify the user's question and reformulate it for downstream retrieval.

    Args:
        question: the raw user question for this turn.
        history: last N messages, e.g. [{"role": "user", "content": "..."},
                 {"role": "assistant", "content": "..."}].
                 Optional — pass None or [] for the first message.

    Returns a fixed schema, always all three keys present (None where not applicable):
        {
            "intent": "DATASET" | "SUPERHERO" | "BOTH" | "UNKNOWN",
            "reformed_query": str | None,
            "hero_name": str | None
        }
    """
    history = history or []
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history) or "None"

    prompt = INTENT_PROMPT.format(question=question, history=history_text)

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        raw = response.choices[0].message.content
    except Exception as e:
        # Groq API failure — fail safe
        print(f"[call_intent_llm] Groq API call failed: {type(e).__name__}: {e}")
        return {"intent": "UNKNOWN", "reformed_query": None, "hero_name": None}

    try:
        result = json.loads(raw)
    except json.JSONDecodeError as e:
        # LLM returned invalid JSON — fail safe
        print(f"[call_intent_llm] Invalid JSON from LLM: {e} — raw content: {raw!r}")
        return {"intent": "UNKNOWN", "reformed_query": None, "hero_name": None}

    # Validate intent is one of the 4 allowed values — force UNKNOWN if not
    intent = result.get("intent", "UNKNOWN")
    if intent not in VALID_INTENTS:
        return {"intent": "UNKNOWN", "reformed_query": None, "hero_name": None}

    return {
        "intent": intent,
        "reformed_query": result.get("reformed_query"),
        "hero_name": result.get("hero_name"),
    }