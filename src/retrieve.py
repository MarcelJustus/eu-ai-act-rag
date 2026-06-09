import os

import chromadb
from mistralai import Mistral
from dotenv import load_dotenv

from src.config import (
    CHROMA_DIR,
    CHROMA_COLLECTION,
    EMBEDDING_MODEL,
    RETRIEVAL_TOP_K,
)

load_dotenv()


def retrieve(question: str, top_k: int = RETRIEVAL_TOP_K) -> list[dict]:
    client = Mistral(api_key=os.getenv("MISTRAL_API_KEY"))

    response = client.embeddings.create(model=EMBEDDING_MODEL, inputs=[question])
    question_embedding = response.data[0].embedding

    chroma_client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    collection = chroma_client.get_collection(CHROMA_COLLECTION)

    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        chunks.append({
            "text": text,
            "source": metadata["source"],
            "article_number": metadata["article_number"],
            "paragraph_number": metadata["paragraph_number"],
            "distance": round(distance, 4),
        })

    return chunks
