import asyncio
from src.intent import call_intent_llm
from src.retriever import retrieve
from src.superhero import search_superhero
from src.generator import call_answer_llm


async def route_query(
    question: str,
    history: list[dict],
    model,
    qdrant_client,
    collection_name: str,
    top_k: int = 3,
) -> dict:
    """
    Orchestrates the full pipeline for one user question:
      1. Classify intent + reformulate query (intent.py)
      2. Fetch relevant context (retriever.py and/or superhero.py)
      3. Generate final answer with citation (generator.py)

    Returns:
        {
            "answer": str,
            "source": str,
            "intent": str
        }
    """
    intent_result = call_intent_llm(question, history)
    intent = intent_result["intent"]
    reformed_query = intent_result["reformed_query"]
    hero_name = intent_result["hero_name"]

    context = {}

    if intent == "DATASET":
        if not reformed_query:
            return {
                "answer": "I couldn't understand your question clearly. Could you rephrase it?",
                "source": "N/A",
                "intent": "DATASET",
            }
        # Qdrant client is synchronous — run in thread pool to avoid blocking the event loop
        chunks = await asyncio.to_thread(
            retrieve,
            model=model, k=top_k, collection_name=collection_name,
            query=reformed_query, client=qdrant_client,
        )
        context["dataset"] = chunks

    elif intent == "SUPERHERO":
        if not hero_name:
            return {
                "answer": "I couldn't identify the superhero name. Could you rephrase?",
                "source": "N/A",
                "intent": "SUPERHERO",
            }
        hero_data = await search_superhero(hero_name)
        context["superhero"] = hero_data

    elif intent == "BOTH":
        
        if not reformed_query or not hero_name:
            return {
                "answer": "I couldn't understand your question clearly. Could you rephrase it?",
                "source": "N/A",
                "intent": "BOTH",
            }
        # Hero lookup and dataset retrieval run concurrently since they're
        # independent I/O calls with no shared dependency.
        chunks, hero_data = await asyncio.gather(
            asyncio.to_thread(
                retrieve,
                model=model, k=top_k, collection_name=collection_name,
                query=reformed_query, client=qdrant_client,
            ),
            search_superhero(hero_name),
        )
        context["dataset"] = chunks
        context["superhero"] = hero_data

    else:  # UNKNOWN
        return {
            "answer": "I can only answer questions about Qatar or superheroes.",
            "source": "N/A",
            "intent": "UNKNOWN",
        }

    answer, source = call_answer_llm(
        question=question,
        intent=intent,
        context=context,
        history=history,
    )

    return {
        "answer": answer,
        "source": source,
        "intent": intent,
    }