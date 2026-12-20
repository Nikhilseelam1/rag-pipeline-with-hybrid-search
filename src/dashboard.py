import os

import requests
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")

st.set_page_config(page_title="RAG Pipeline", layout="wide")
st.title("RAG Pipeline over Internal Docs")

with st.sidebar:
    st.header("Settings")
    k = st.slider("candidates per retriever (k)", 5, 20, 10)
    top_n = st.slider("results after reranking", 3, 10, 5)
    strategy = st.selectbox("chunking strategy filter", ["all", "fixed", "structure", "semantic"])
    strategy_param = None if strategy == "all" else strategy
    compare_mode = st.checkbox("compare hybrid vs dense-only retrieval", value=False)

    st.divider()
    if st.button("show indexed documents"):
        try:
            docs = requests.get(f"{API_URL}/v1/documents", timeout=10).json()
            st.write(f"**{docs['total_chunks']} total chunks**")
            for d in docs["documents"]:
                st.write(f"- `{d['source']}` ({d['total']} chunks: {d['chunk_counts']})")
        except requests.exceptions.ConnectionError:
            st.error("API not reachable - is `uvicorn src.api:app` running?")

question = st.text_input("Ask a question about the indexed docs:", placeholder="How do I roll back a bad deploy?")

if st.button("Ask", type="primary") and question:
    with st.spinner("retrieving and generating..."):
        try:
            resp = requests.post(
                f"{API_URL}/v1/ask",
                json={"question": question, "k": k, "top_n": top_n, "strategy": strategy_param},
                timeout=60,
            )
            resp.raise_for_status()
            result = resp.json()
        except requests.exceptions.ConnectionError:
            st.error("API not reachable - start it with: uvicorn src.api:app --reload")
            st.stop()
        except requests.exceptions.HTTPError as e:
            st.error(f"API error: {e}")
            st.stop()

    if result["answer"] is None:
        st.warning(f"**Couldn't answer confidently** (retrieval confidence: {result['retrieval_confidence']})")
        st.write(result["suggestion"])
        st.write("Sources checked:", ", ".join(result["sources"]))
    else:
        st.markdown(result["answer"])

        col1, col2, col3 = st.columns(3)
        col1.metric("retrieval confidence", result["retrieval_confidence"])
        col2.metric("citation coverage", result["citation_coverage"])
        col3.metric("completeness", result["completeness"])

        if result["unsupported_citations"]:
            st.warning(f"Unverified citations: {result['unsupported_citations']}")

        st.caption(f"composite confidence: {result['composite_confidence']} | sources: {', '.join(set(result['sources']))}")

    st.divider()
    st.subheader("Retrieved chunks")

    def fetch_chunks(mode):
        r = requests.post(
            f"{API_URL}/v1/retrieve",
            json={"question": question, "k": k, "top_n": top_n, "mode": mode, "strategy": strategy_param},
            timeout=30,
        )
        r.raise_for_status()
        return r.json()

    def render_chunks(chunks):
        for i, c in enumerate(chunks, 1):
            st.markdown(f"**{i}. [{c['chunking_strategy']}] {c['source']}** (score: {c['score']:.3f})")
            st.text(c["text"][:300] + ("..." if len(c["text"]) > 300 else ""))

    if compare_mode:
        col_hybrid, col_dense = st.columns(2)
        with col_hybrid:
            st.markdown("### Hybrid (dense + BM25 + rerank)")
            render_chunks(fetch_chunks("hybrid"))
        with col_dense:
            st.markdown("### Dense-only")
            render_chunks(fetch_chunks("dense"))
    else:
        render_chunks(fetch_chunks("hybrid"))
