"""
ingest_catalog.py
Loads the sample HVAC supplier catalog into Qdrant (local or cloud).
Run once to seed the vector store before the n8n workflow can query it.

Requirements:
    pip install qdrant-client openai python-dotenv

Environment variables (.env):
    QDRANT_URL=http://localhost:6333        # or your Qdrant cloud URL
    QDRANT_API_KEY=                         # leave blank for local
    OPENAI_API_KEY=sk-...                   # used for text-embedding-3-small
"""

import json
import os
import uuid
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PointStruct,
    SparseIndexParams,
    SparseVectorParams,
    VectorParams,
    models,
)

load_dotenv()

CATALOG_PATH = Path(__file__).parent.parent / "catalog" / "getaz_sample.json"
COLLECTION = "hvac_catalog"
DENSE_DIM = 1536  # text-embedding-3-small

openai_client = OpenAI(api_key=os.environ["OPENAI_API_KEY"])
qdrant = QdrantClient(
    url=os.environ.get("QDRANT_URL", "http://localhost:6333"),
    api_key=os.environ.get("QDRANT_API_KEY") or None,
)


def embed(text: str) -> list[float]:
    resp = openai_client.embeddings.create(
        model="text-embedding-3-small", input=text
    )
    return resp.data[0].embedding


def build_text(item: dict) -> str:
    """Concatenate fields for embedding — what a technician would say."""
    return (
        f"{item['description']} "
        f"ref {item['ref']} "
        f"fournisseur {item['supplier']} "
        f"catégorie {item['category']}"
    )


def main():
    catalog = json.loads(CATALOG_PATH.read_text())

    # Create or recreate collection with dense + sparse vectors
    existing = [c.name for c in qdrant.get_collections().collections]
    if COLLECTION in existing:
        print(f"Collection '{COLLECTION}' exists — recreating.")
        qdrant.delete_collection(COLLECTION)

    qdrant.create_collection(
        collection_name=COLLECTION,
        vectors_config={"dense": VectorParams(size=DENSE_DIM, distance=Distance.COSINE)},
        sparse_vectors_config={
            "sparse": SparseVectorParams(index=SparseIndexParams(on_disk=False))
        },
    )
    print(f"Collection '{COLLECTION}' created.")

    points = []
    for item in catalog:
        text = build_text(item)
        dense_vec = embed(text)

        # Simple BM25-style sparse vector via term frequency
        tokens = text.lower().split()
        from collections import Counter
        tf = Counter(tokens)
        sparse_indices = [hash(t) % 65536 for t in tf]
        sparse_values = [float(v) for v in tf.values()]

        points.append(
            PointStruct(
                id=str(uuid.uuid4()),
                vector={
                    "dense": dense_vec,
                    "sparse": models.SparseVector(
                        indices=sparse_indices, values=sparse_values
                    ),
                },
                payload=item,
            )
        )

    qdrant.upsert(collection_name=COLLECTION, points=points)
    print(f"Ingested {len(points)} catalog items.")


if __name__ == "__main__":
    main()
