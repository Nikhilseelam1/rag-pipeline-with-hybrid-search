import argparse

from src.config import MIN_CONFIDENCE_TO_ANSWER
from src.generate import retrieval_confidence
from src.retrieve import hybrid_search


def main():
    parser = argparse.ArgumentParser(description="Inspect why a query does/doesn't clear the confidence threshold")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    chunks = hybrid_search(args.query, k=args.k, top_n=args.top)
    confidence = retrieval_confidence(chunks)

    print(f"\nquery: {args.query!r}")
    print(f"threshold to answer: {MIN_CONFIDENCE_TO_ANSWER}")
    print(f"computed confidence: {round(confidence, 3)} "
          f"({'PASSES' if confidence >= MIN_CONFIDENCE_TO_ANSWER else 'BLOCKED'})\n")

    print("top chunks and their raw rerank scores (confidence is sigmoid of the avg of the top 3):")
    for i, c in enumerate(chunks, 1):
        print(f"  {i}. rerank_score={c['rerank_score']:.3f}  "
              f"[{c['metadata']['chunking_strategy']}] {c['metadata']['source']}")
        print(f"     {c['text'][:100].strip()}...")

    if not chunks:
        print("  (no chunks retrieved at all - this is a retrieval problem, not a threshold problem)")


if __name__ == "__main__":
    main()
