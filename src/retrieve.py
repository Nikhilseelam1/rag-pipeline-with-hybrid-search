import argparse

from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder

from src.store import _load_bm25_corpus, _tokenize, collection, embed_texts

RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
_reranker = None


def _get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def dense_search(query: str, k: int = 10, strategy: str | None = None) -> list[dict]:
    embedding = embed_texts([query])[0]
    where = {"chunking_strategy": strategy} if strategy else None
    result = collection.query(query_embeddings=[embedding], n_results=k, where=where)

    if not result["ids"][0]:
        return []

    return [
        {"id": id_, "text": doc, "metadata": meta, "score": 1 - dist}
        for id_, doc, meta, dist in zip(
            result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
        )
    ]


def sparse_search(query: str, k: int = 10, strategy: str | None = None) -> list[dict]:
    corpus = _load_bm25_corpus()
    if not corpus["ids"]:
        return []

    if strategy:
        keep = [i for i, id_ in enumerate(corpus["ids"]) if id_.startswith(f"{strategy}::")]
        if not keep:
            return []
        ids = [corpus["ids"][i] for i in keep]
        tokens = [corpus["tokens"][i] for i in keep]
    else:
        ids, tokens = corpus["ids"], corpus["tokens"]

    bm25 = BM25Okapi(tokens)
    scores = bm25.get_scores(_tokenize(query))

    ranked_idx = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
    ranked_idx = [i for i in ranked_idx if scores[i] > 0]
    if not ranked_idx:
        return []

    top_ids = [ids[i] for i in ranked_idx]
    fetched = collection.get(ids=top_ids, include=["documents", "metadatas"])
    lookup = {id_: (doc, meta) for id_, doc, meta in
              zip(fetched["ids"], fetched["documents"], fetched["metadatas"])}

    return [
        {"id": id_, "text": lookup[id_][0], "metadata": lookup[id_][1], "score": scores[i]}
        for id_, i in zip(top_ids, ranked_idx)
    ]


def reciprocal_rank_fusion(dense_results: list[dict], sparse_results: list[dict],
                            dense_weight: float = 0.7, sparse_weight: float = 0.3,
                            rrf_k: int = 60) -> list[dict]:
    scores: dict[str, float] = {}
    lookup: dict[str, dict] = {}

    for rank, item in enumerate(dense_results):
        scores[item["id"]] = scores.get(item["id"], 0) + dense_weight / (rrf_k + rank + 1)
        lookup[item["id"]] = item

    for rank, item in enumerate(sparse_results):
        scores[item["id"]] = scores.get(item["id"], 0) + sparse_weight / (rrf_k + rank + 1)
        lookup.setdefault(item["id"], item)

    fused = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
    return [{**lookup[id_], "fused_score": score} for id_, score in fused]


def rerank(query: str, candidates: list[dict], top_n: int = 5) -> list[dict]:
    if not candidates:
        return []

    reranker = _get_reranker()
    pairs = [[query, c["text"]] for c in candidates]
    rerank_scores = reranker.predict(pairs)

    for c, score in zip(candidates, rerank_scores):
        c["rerank_score"] = float(score)

    return sorted(candidates, key=lambda c: c["rerank_score"], reverse=True)[:top_n]


def hybrid_search(query: str, k: int = 10, top_n: int = 5,
                   dense_weight: float = 0.7, sparse_weight: float = 0.3,
                   strategy: str | None = None) -> list[dict]:
    dense_results = dense_search(query, k=k, strategy=strategy)
    sparse_results = sparse_search(query, k=k, strategy=strategy)
    fused = reciprocal_rank_fusion(dense_results, sparse_results, dense_weight, sparse_weight)
    return rerank(query, fused[:20], top_n=top_n)


def main():
    parser = argparse.ArgumentParser(description="Query the hybrid retrieval pipeline")
    parser.add_argument("query", help="the question to search for")
    parser.add_argument("--k", type=int, default=10, help="candidates to pull from each retriever")
    parser.add_argument("--top", type=int, default=5, help="results to show after reranking")
    parser.add_argument("--dense-weight", type=float, default=0.7)
    parser.add_argument("--sparse-weight", type=float, default=0.3)
    args = parser.parse_args()

    results = hybrid_search(args.query, k=args.k, top_n=args.top,
                             dense_weight=args.dense_weight, sparse_weight=args.sparse_weight)

    print(f"\ntop {len(results)} results for: {args.query!r}\n")
    for i, r in enumerate(results, 1):
        print(f"{i}. [{r['metadata']['chunking_strategy']}] {r['metadata']['source']} "
              f"(rerank score: {r['rerank_score']:.3f})")
        print(f"   {r['text'][:150].strip()}...")
        print()


if __name__ == "__main__":
    main()
