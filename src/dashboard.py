import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))
import os
import streamlit as st

# Read Streamlit Cloud secret before importing RAG modules
if "GROQ_API_KEY" in st.secrets:
    os.environ["GROQ_API_KEY"] = st.secrets["GROQ_API_KEY"]

from src.generate import answer_question
from src.retrieve import hybrid_search, dense_search
from src.store import collection, add_chunks
from src.ingest import build_chunks
from src.loaders import load_folder

st.set_page_config(page_title="RAG Pipeline", layout="wide")
st.title("RAG Pipeline over Internal Docs")


@st.cache_resource
def initialize_index():
    if collection.count() == 0:
        docs = load_folder("data/raw")

        if not docs:
            raise RuntimeError("No sample documents found in data/raw")

        for strategy in ["fixed", "structure", "semantic"]:
            chunks = build_chunks(
                docs, strategy,
                chunk_size=800,
                overlap=100
            )
            added, skipped = add_chunks(
                chunks, strategy_name=strategy
            )
            print(f"{strategy}: added {added}, skipped {skipped}")

    return collection.count()


try:
    total_chunks = initialize_index()
    st.sidebar.success(f"Indexed chunks: {total_chunks}")
except Exception as e:
    st.error(f"Index initialization failed: {e}")
    st.stop()


with st.sidebar:
    st.header("Settings")

    k = st.slider("Candidates per retriever (k)", 5, 20, 10)
    top_n = st.slider("Results after reranking", 3, 10, 5)

    strategy = st.selectbox(
        "Chunking strategy filter",
        ["all", "fixed", "structure", "semantic"]
    )

    strategy_param = None if strategy == "all" else strategy

    compare_mode = st.checkbox(
        "Compare hybrid vs dense-only retrieval"
    )

    if st.button("Show indexed documents"):
        everything = collection.get(include=["metadatas"])
        documents = {}

        for meta in everything["metadatas"]:
            source = meta["source"]
            documents[source] = documents.get(source, 0) + 1

        st.write(f"Total chunks: {total_chunks}")

        for source, count in documents.items():
            st.write(f"- {source}: {count} chunks")


question = st.text_input(
    "Ask a question about the indexed docs:",
    placeholder="How do I roll back a bad deploy?"
)


def render_chunks(chunks):
    for i, chunk in enumerate(chunks, 1):
        score = chunk.get(
            "rerank_score",
            chunk.get("score", 0.0)
        )

        st.markdown(
            f"**{i}. [{chunk['metadata']['chunking_strategy']}] "
            f"{chunk['metadata']['source']}** "
            f"(score: {score:.3f})"
        )

        text = chunk["text"]
        st.text(text[:300] + ("..." if len(text) > 300 else ""))


if st.button("Ask", type="primary") and question.strip():

    with st.spinner("Running hybrid retrieval and generation..."):

        try:
            result = answer_question(
                question,
                k=k,
                top_n=top_n,
                strategy=strategy_param
            )

            if result["answer"] is None:
                st.warning(
                    f"Couldn't answer confidently. "
                    f"Retrieval confidence: "
                    f"{result['retrieval_confidence']}"
                )
                st.write(result["suggestion"])
                st.write("Sources checked:", result["sources_checked"])

            else:
                st.markdown(result["answer"])

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Retrieval confidence",
                    result["retrieval_confidence"]
                )
                col2.metric(
                    "Citation coverage",
                    result["citation_coverage"]
                )
                col3.metric(
                    "Completeness",
                    result["completeness"]
                )

                if result["unsupported_citations"]:
                    st.warning(
                        f"Unverified citations: "
                        f"{result['unsupported_citations']}"
                    )

                st.caption(
                    f"Composite confidence: "
                    f"{result['composite_confidence']}"
                )

            st.divider()
            st.subheader("Retrieved chunks")

            if compare_mode:
                col_hybrid, col_dense = st.columns(2)

                with col_hybrid:
                    st.markdown("### Hybrid retrieval")
                    render_chunks(
                        hybrid_search(
                            question,
                            k=k,
                            top_n=top_n,
                            strategy=strategy_param
                        )
                    )

                with col_dense:
                    st.markdown("### Dense-only retrieval")
                    render_chunks(
                        dense_search(
                            question,
                            k=top_n,
                            strategy=strategy_param
                        )
                    )

            else:
                render_chunks(
                    hybrid_search(
                        question,
                        k=k,
                        top_n=top_n,
                        strategy=strategy_param
                    )
                )

        except Exception as e:
            st.error(f"RAG pipeline error: {e}")
            st.exception(e)
