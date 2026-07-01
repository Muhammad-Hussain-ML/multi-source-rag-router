from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance, PointStruct
from sentence_transformers import SentenceTransformer


def paragraph_splitter(text):
    raw_chunks = [para.strip() for para in text.split("\n\n\n") if para.strip()]

    documents = []
    for i, chunk in enumerate(raw_chunks):
        first_line = chunk.split("\n")[0]
        topic = first_line.split(":")[0].strip()

        documents.append({
            "chunk_id": i + 1,
            "text": chunk,
            "source": "Qatar Knowledge Base",
            "topic": topic,
        })

    return documents


def create_collection(client: QdrantClient, collection_name: str, vector_size: int):
    existing = [c.name for c in client.get_collections().collections]
    if collection_name in existing:
        print(f"Collection '{collection_name}' already exists. Skipping creation.")
        return

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
    )
    print(f"✅ Collection '{collection_name}' created (dense, {vector_size}-dim, cosine).")


def store_embeddings(client: QdrantClient, collection_name: str, chunks: list[dict], model: SentenceTransformer):
    texts = [c["text"] for c in chunks]
    vectors = model.encode(texts, show_progress_bar=True)

    vector_size = len(vectors[0])
    create_collection(client, collection_name, vector_size)

    points = [
        PointStruct(
            id=chunk["chunk_id"],
            vector=vector.tolist(),
            payload={
                "text": chunk["text"],
                "source": chunk["source"],
                "topic": chunk["topic"],
                "chunk_id": chunk["chunk_id"],
            },
        )
        for chunk, vector in zip(chunks, vectors)
    ]

    client.upsert(collection_name=collection_name, points=points)
    print(f"✅ {len(points)} chunks embedded and stored in '{collection_name}'.")


def initialize_knowledge_base(text: str, collection_name: str, model: SentenceTransformer, client: QdrantClient):
    chunks = paragraph_splitter(text)
    print(f"Chunked into {len(chunks)} pieces.")
    store_embeddings(client, collection_name, chunks, model)
    return client