import os
from fastapi import FastAPI, Query
from pydantic import BaseModel
from typing import List, Any
import chromadb
from sentence_transformers import SentenceTransformer

DATA_DIR = "Data"
CHROMA_DIR = os.path.join(DATA_DIR, "chroma_store")
COLLECTION_NAME = "bray_pdfs"
MODEL_NAME = "all-MiniLM-L6-v2"

app = FastAPI()

class SearchHit(BaseModel):
    id: str
    text: str
    metadata: dict
    score: float

class Citation(BaseModel):
    doc_id: str
    title: str
    page_number: int
    page_deeplink: str
    score: float

class SearchResponse(BaseModel):
    hits: List[SearchHit]
    citations: List[Citation]

@app.on_event("startup")
def load_models():
    global client, collection, model
    client = chromadb.PersistentClient(path=CHROMA_DIR)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)
    model = SentenceTransformer(MODEL_NAME)

@app.get("/search", response_model=SearchResponse)
def search(
    q: str = Query(..., description="Search query"),
    k: int = Query(10, description="Number of hits to return")
):
    # Embed the query
    embedding = model.encode([q], normalize_embeddings=True)[0]
    # Query ChromaDB
    results = collection.query(
        query_embeddings=[embedding.tolist()],
        n_results=k,
        include=["metadatas", "documents", "distances", "ids"]
    )
    hits = []
    for idx, doc_id in enumerate(results["ids"][0]):
        hits.append(SearchHit(
            id=doc_id,
            text=results["documents"][0][idx],
            metadata=results["metadatas"][0][idx],
            score=float(results["distances"][0][idx])
        ))
    # Top-5 citations by score (lowest distance)
    citations = []
    seen = set()
    for idx in sorted(range(len(hits)), key=lambda i: hits[i].score)[:5]:
        meta = hits[idx].metadata
        doc_id = meta.get("doc_id", "")
        page_number = meta.get("page_number", 0)
        page_deeplink = meta.get("source_url", "") + f"#page={page_number}"
        title = doc_id.replace("_", " ").title()
        key = (doc_id, page_number)
        if key in seen:
            continue
        seen.add(key)
        citations.append(Citation(
            doc_id=doc_id,
            title=title,
            page_number=page_number,
            page_deeplink=page_deeplink,
            score=hits[idx].score
        ))
    return SearchResponse(hits=hits, citations=citations)
