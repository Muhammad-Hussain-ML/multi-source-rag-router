from qdrant_client import QdrantClient
from sentence_transformers import SentenceTransformer


def retrieve(model: SentenceTransformer, k: int, collection_name: str, query: str, client: QdrantClient):
    """
    Embed the user's query and return the top_k most relevant chunks
    from the given Qdrant collection.

    Checks that the collection exists before querying.
    Returns a list of dicts: [{text, source, topic, chunk_id, score}, ...]
    """
    existing = [c.name for c in client.get_collections().collections]
    if collection_name not in existing:
        print(f"❌ Collection '{collection_name}' does not exist. Returning empty results.")
        return []

    query_vector = model.encode(query).tolist()

    hits = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        limit=k,
        with_payload=True,
    )

    results = [
        {
            "text": hit.payload["text"],
            "source": hit.payload["source"],
            "topic": hit.payload["topic"],
            "chunk_id": hit.payload["chunk_id"],
            "score": hit.score,
        }
        for hit in hits.points
    ]

    return results