import os
import json
from groq import Groq
from prompts import DATASET_PROMPT, SUPERHERO_PROMPT, BOTH_PROMPT

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
MODEL_NAME = "llama-3.1-8b-instant"


def _format_chunks(chunks: list[dict]) -> str:
    """Turn retrieved Qdrant chunks into clean readable text for the prompt."""
    if not chunks:
        return "No relevant information found in the knowledge base."
    return "\n\n".join(c["text"] for c in chunks)


def _format_hero(hero_data: dict) -> tuple[str, str | None]:
    """
    Turn raw Superhero API response into readable text + the matched hero's name.
    Returns (formatted_text, hero_name_or_None).
    """
    if hero_data.get("response") != "success" or not hero_data.get("results"):
        return "No matching superhero was found.", None

    hero = hero_data["results"][0]
    bio = hero.get("biography", {})
    stats = hero.get("powerstats", {})
    work = hero.get("work", {})

    text = (
        f"Name: {hero.get('name', 'Unknown')}\n"
        f"Full name: {bio.get('full-name', 'Unknown')}\n"
        f"Publisher: {bio.get('publisher', 'Unknown')}\n"
        f"Alignment: {bio.get('alignment', 'Unknown')}\n"
        f"Occupation: {work.get('occupation', 'Unknown')}\n"
        f"Power stats: intelligence {stats.get('intelligence', '?')}, "
        f"strength {stats.get('strength', '?')}, speed {stats.get('speed', '?')}, "
        f"durability {stats.get('durability', '?')}, power {stats.get('power', '?')}, "
        f"combat {stats.get('combat', '?')}\n"
        f"First appearance: {bio.get('first-appearance', 'Unknown')}"
    )
    return text, hero.get("name")


def _build_source_from_used(used_sources: list[str], hero_name: str | None) -> str:
    """
    Build the source citation string from what the LLM declared it actually used.
    Returns "N/A" if the LLM used nothing (e.g. context didn't contain the answer).
    """
    parts = []
    if "dataset" in used_sources:
        parts.append("Qatar Knowledge Base")
    if "superhero" in used_sources:
        parts.append(f"Superhero API ({hero_name})" if hero_name else "Superhero API")
    return ", ".join(parts) if parts else "N/A"


def call_answer_llm(question: str, intent: str, context: dict, history: list[dict]) -> tuple[str, str]:
    """
    Generate the final answer using the intent-specific prompt template.

    The LLM returns structured JSON:
        { "answer": "...", "used_sources": ["dataset"] | ["superhero"] | [...] | [] }

    used_sources is declared by the LLM based on what it actually used — this
    prevents a misclassified query from carrying a false source citation.

    Args:
        question: ORIGINAL user question (not reformed_query).
        intent: "DATASET" | "SUPERHERO" | "BOTH"  (UNKNOWN never reaches here).
        context: {"dataset": [...chunks]} and/or {"superhero": {...raw api response}}.
        history: last N {"role", "content"} messages.

    Returns:
        (answer: str, source: str)
    """
    history_text = "\n".join(f"{m['role']}: {m['content']}" for m in history) or "None"
    hero_name = None  # populated below if hero data is present

    if intent == "DATASET":
        chunks_text = _format_chunks(context.get("dataset", []))
        prompt = DATASET_PROMPT.format(question=question, context=chunks_text, history=history_text)
        fallback_source = "Qatar Knowledge Base"  # degraded fallback if JSON parse fails

    elif intent == "SUPERHERO":
        hero_text, hero_name = _format_hero(context.get("superhero", {}))
        prompt = SUPERHERO_PROMPT.format(question=question, context=hero_text, history=history_text)
        fallback_source = f"Superhero API ({hero_name})" if hero_name else "Superhero API"

    elif intent == "BOTH":
        chunks_text = _format_chunks(context.get("dataset", []))
        hero_text, hero_name = _format_hero(context.get("superhero", {}))
        combined_context = f"Qatar information:\n{chunks_text}\n\nSuperhero information:\n{hero_text}"
        prompt = BOTH_PROMPT.format(question=question, context=combined_context, history=history_text)
        hero_part = f"Superhero API ({hero_name})" if hero_name else "Superhero API"
        fallback_source = f"Qatar Knowledge Base, {hero_part}"

    else:
        return "I can only answer questions about Qatar or superheroes.", "N/A"

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
        )
        raw = response.choices[0].message.content.strip()
    except Exception:
        return "I'm having trouble reaching the AI service. Please try again.", fallback_source

    try:
        parsed = json.loads(raw)
        answer = parsed.get("answer", "").strip()
        used_sources = parsed.get("used_sources", [])
        # Build source from what the LLM declared it actually used
        source = _build_source_from_used(used_sources, hero_name)
    except (json.JSONDecodeError, AttributeError):
        # Degraded fallback — JSON parse failed; use branch-based source.
        # This means source may not perfectly reflect actual LLM usage for this turn.
        answer = raw
        source = fallback_source

    return answer, source