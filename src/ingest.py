import argparse

from src.chunking import chunk_fixed, chunk_semantic, chunk_structure_aware
from src.config import CHUNK_OVERLAP, CHUNK_SIZE
from src.loaders import load_folder
from src.store import add_chunks, embed_texts

ALL_STRATEGIES = ["fixed", "structure", "semantic"]


def build_chunks(docs, strategy: str, chunk_size: int, overlap: int) -> list[dict]:
    all_chunks = []
    for doc in docs:
        if strategy == "fixed":
            texts = chunk_fixed(doc.text, chunk_size, overlap)
        elif strategy == "structure":
            texts = chunk_structure_aware(doc.text, chunk_size, overlap)
        elif strategy == "semantic":
            texts = chunk_semantic(doc.text, embed_fn=embed_texts)
        else:
            raise ValueError(f"unknown strategy: {strategy}")

        for i, text in enumerate(texts):
            all_chunks.append({
                "text": text,
                "metadata": {
                    "source": doc.source,
                    "chunk_index": i,
                    "page": doc.page or 0,
                },
            })
    return all_chunks


def main():
    parser = argparse.ArgumentParser(description="Ingest documents into the RAG index")
    parser.add_argument("folder", help="folder of docs to ingest (md, txt, html, pdf)")
    parser.add_argument("--strategy", choices=["fixed", "structure", "semantic", "all"], default="fixed",
                         help="'all' runs every strategy in one process, avoiding repeated db open/close")
    parser.add_argument("--chunk-size", type=int, default=CHUNK_SIZE)
    parser.add_argument("--overlap", type=int, default=CHUNK_OVERLAP)
    args = parser.parse_args()

    docs = load_folder(args.folder)
    print(f"loaded {len(docs)} source documents from {args.folder}")

    strategies = ALL_STRATEGIES if args.strategy == "all" else [args.strategy]
    for strategy in strategies:
        chunks = build_chunks(docs, strategy, args.chunk_size, args.overlap)
        print(f"\n[{strategy}] split into {len(chunks)} chunks")
        added, skipped = add_chunks(chunks, strategy_name=strategy)
        print(f"[{strategy}] indexed {added} chunks, skipped {skipped} duplicates")


if __name__ == "__main__":
    main()
