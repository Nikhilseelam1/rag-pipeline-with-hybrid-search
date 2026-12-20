import pickle

import chromadb
from sentence_transformers import SentenceTransformer

from src.config import BM25_PATH, CHROMA_DIR, DEDUP_THRESHOLD, EMBEDDING_MODEL

_model = SentenceTransformer(EMBEDDING_MODEL)
_chroma = chromadb.PersistentClient(path=str(CHROMA_DIR))

# cosine space so distances line up with the similarity math everywhere else
collection = _chroma.get_or_create_collection(
    name="docs",
    metadata={"hnsw:space": "cosine"},
)


def embed_texts(texts: list[str]) -> list[list[float]]:
    # runs locally on CPU, no API key needed
    return _model.encode(texts, convert_to_numpy=True, show_progress_bar=False).tolist()


def _tokenize(text: str) -> list[str]:
    return text.lower().split()


def _load_bm25_corpus() -> dict:
    if BM25_PATH.exists():
        with open(BM25_PATH, "rb") as f:
            return pickle.load(f)
    return {"ids": [], "texts": [], "tokens": []}


def _save_bm25_corpus(corpus: dict) -> None:
    with open(BM25_PATH, "wb") as f:
        pickle.dump(corpus, f)


def is_duplicate(embedding: list[float], threshold: float = DEDUP_THRESHOLD) -> bool:
    if collection.count() == 0:
        return False
    result = collection.query(query_embeddings=[embedding], n_results=1)
    if not result["distances"][0]:
        return False
    # chroma's cosine space returns distance = 1 - cosine similarity
    similarity = 1 - result["distances"][0][0]
    return similarity > threshold


def add_chunks(chunks: list[dict], strategy_name: str) -> tuple[int, int]:
    bm25_corpus = _load_bm25_corpus()
    texts = [c["text"] for c in chunks]
    embeddings = embed_texts(texts)

    added, skipped = 0, 0
    for chunk, embedding in zip(chunks, embeddings):
        if is_duplicate(embedding):
            skipped += 1
            continue

        chunk_id = f"{strategy_name}::{chunk['metadata']['source']}::{chunk['metadata']['chunk_index']}"
        metadata = {
            **chunk["metadata"],
            "chunking_strategy": strategy_name,
            "char_count": len(chunk["text"]),
        }

        collection.add(
            ids=[chunk_id],
            embeddings=[embedding],
            documents=[chunk["text"]],
            metadatas=[metadata],
        )

        bm25_corpus["ids"].append(chunk_id)
        bm25_corpus["texts"].append(chunk["text"])
        bm25_corpus["tokens"].append(_tokenize(chunk["text"]))
        added += 1

    _save_bm25_corpus(bm25_corpus)
    return added, skipped
