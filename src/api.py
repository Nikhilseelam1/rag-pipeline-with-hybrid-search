from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from src.generate import answer_question
from src.ingest import build_chunks
from src.loaders import load_folder
from src.retrieve import dense_search, hybrid_search
from src.store import add_chunks, collection

app = FastAPI(
    title="RAG Pipeline API",
    description="Hybrid search RAG over internal docs - dense + BM25 + RRF fusion + reranking + grounded generation",
    version="1.0.0",
)

# local dev only - dashboard runs on a different port and needs to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def seed_if_empty():
    if collection.count() > 0:
        return
    docs = load_folder("data/raw")
    if not docs:
        return
    print(f"index is empty - auto-seeding with {len(docs)} sample documents...")
    for strategy in ["fixed", "structure", "semantic"]:
        chunks = build_chunks(docs, strategy, chunk_size=800, overlap=100)
        added, skipped = add_chunks(chunks, strategy_name=strategy)
        print(f"  [{strategy}] indexed {added}, skipped {skipped}")
    print("auto-seed complete")


class AskRequest(BaseModel):
    question: str
    k: int = 10
    top_n: int = 5
    strategy: str | None = None


class AskResponse(BaseModel):
    answer: str | None
    retrieval_confidence: float
    citation_coverage: float | None = None
    completeness: str | None = None
    composite_confidence: float | None = None
    unsupported_citations: list[int] = []
    sources: list[str] = []
    reason: str | None = None
    suggestion: str | None = None


class RetrieveRequest(BaseModel):
    question: str
    k: int = 10
    top_n: int = 5
    mode: str = "hybrid"  # "hybrid" or "dense"
    strategy: str | None = None


class RetrievedChunk(BaseModel):
    text: str
    source: str
    chunking_strategy: str
    score: float


class IngestRequest(BaseModel):
    folder: str = "data/raw"
    strategy: str = "all"


@app.get("/")
def root():
    return {
        "service": "RAG Pipeline API",
        "docs": "/docs",
        "endpoints": ["/v1/ask", "/v1/retrieve", "/v1/documents", "/v1/ingest"],
    }


@app.post("/v1/ask", response_model=AskResponse)
def ask(req: AskRequest):
    try:
        result = answer_question(req.question, k=req.k, top_n=req.top_n, strategy=req.strategy)
    except RuntimeError as e:
        raise HTTPException(status_code=500, detail=str(e))

    if result["answer"] is None:
        return AskResponse(
            answer=None,
            retrieval_confidence=result["retrieval_confidence"],
            reason=result["reason"],
            suggestion=result["suggestion"],
            sources=result["sources_checked"],
        )

    return AskResponse(
        answer=result["answer"],
        retrieval_confidence=result["retrieval_confidence"],
        citation_coverage=result["citation_coverage"],
        completeness=result["completeness"],
        composite_confidence=result["composite_confidence"],
        unsupported_citations=result["unsupported_citations"],
        sources=result["sources"],
    )


@app.post("/v1/retrieve", response_model=list[RetrievedChunk])
def retrieve(req: RetrieveRequest):
    if req.mode == "dense":
        chunks = dense_search(req.question, k=req.top_n, strategy=req.strategy)
        chunks = [{**c, "rerank_score": c["score"]} for c in chunks]  # dense has no rerank score
    elif req.mode == "hybrid":
        chunks = hybrid_search(req.question, k=req.k, top_n=req.top_n, strategy=req.strategy)
    else:
        raise HTTPException(status_code=400, detail="mode must be 'hybrid' or 'dense'")

    return [
        RetrievedChunk(
            text=c["text"],
            source=c["metadata"]["source"],
            chunking_strategy=c["metadata"]["chunking_strategy"],
            score=c.get("rerank_score", c.get("score", 0.0)),
        )
        for c in chunks
    ]


@app.get("/v1/documents")
def list_documents():
    everything = collection.get(include=["metadatas"])
    by_source: dict[str, dict[str, int]] = {}
    for meta in everything["metadatas"]:
        source = meta["source"]
        strategy = meta["chunking_strategy"]
        by_source.setdefault(source, {})
        by_source[source][strategy] = by_source[source].get(strategy, 0) + 1

    return {
        "total_chunks": collection.count(),
        "documents": [
            {"source": source, "chunk_counts": counts, "total": sum(counts.values())}
            for source, counts in sorted(by_source.items())
        ],
    }


@app.post("/v1/ingest")
def ingest(req: IngestRequest):
    docs = load_folder(req.folder)
    if not docs:
        raise HTTPException(status_code=400, detail=f"no supported documents found in {req.folder}")

    strategies = ["fixed", "structure", "semantic"] if req.strategy == "all" else [req.strategy]
    results = {}
    for strategy in strategies:
        chunks = build_chunks(docs, strategy, chunk_size=800, overlap=100)
        added, skipped = add_chunks(chunks, strategy_name=strategy)
        results[strategy] = {"chunks_generated": len(chunks), "added": added, "skipped_duplicates": skipped}

    return {"documents_loaded": len(docs), "results": results}
