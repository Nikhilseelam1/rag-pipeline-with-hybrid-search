# debugging tool, not part of the pipeline

from collections import Counter

from src.store import collection


def main():
    total = collection.count()
    print(f"total chunks indexed: {total}\n")

    everything = collection.get(include=["metadatas", "documents"])
    ids = everything["ids"]
    print(f"raw id count: {len(ids)}, unique ids: {len(set(ids))}")
    if len(ids) != len(set(ids)):
        print("WARNING: duplicate ids found in the collection - something is colliding")

    strategies = Counter(m["chunking_strategy"] for m in everything["metadatas"])

    print("chunks per strategy:")
    for strategy, count in strategies.items():
        print(f"  {strategy}: {count}")

    print("\nsample chunk from each strategy:")
    seen = set()
    for doc, meta in zip(everything["documents"], everything["metadatas"]):
        strategy = meta["chunking_strategy"]
        if strategy in seen:
            continue
        seen.add(strategy)
        print(f"\n--- {strategy} ({meta['source']}, {meta['char_count']} chars) ---")
        print(doc[:200] + ("..." if len(doc) > 200 else ""))


if __name__ == "__main__":
    main()
