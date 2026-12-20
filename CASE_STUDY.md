# RAG Pipeline with Hybrid Search Over Internal Docs

**I built a production-style RAG system — hybrid dense + BM25 retrieval, RRF
fusion, cross-encoder reranking, and citation-verified generation — that
scores 87.8% faithfulness and 91.7% retrieval relevance on a hand-written
eval suite, running entirely on free infrastructure.**

![Dashboard showing a grounded answer with confidence breakdown and an unverified-citation warning](docs/screenshots/dashboard-hybrid-answer.png)

*The dashboard catching an unsupported citation ([5]) in real time — the
citation verification layer flagged it rather than letting it through
silently.*

## What it does

Given a folder of internal documentation (Markdown, HTML, plain text, PDF),
the system:

1. Chunks each document three different ways (fixed-size, structure-aware,
   and semantic) and indexes all three in parallel
2. Retrieves relevant context using dense vector search *and* BM25 keyword
   search, fused with Reciprocal Rank Fusion, then reranked by a
   cross-encoder for a final relevance pass
3. Generates a grounded answer with inline `[1]`-style citations
4. Verifies each citation actually supports the claim it's attached to,
   using a second LLM pass as a judge rather than trusting the generator
5. Refuses to answer — explicitly, with a reason — when retrieval
   confidence is too low, instead of hallucinating

It's exposed as a FastAPI service with a Streamlit dashboard that lets you
compare hybrid vs. dense-only retrieval side by side on the same query.

## Why hybrid retrieval, concretely

The easiest way to show hybrid search earning its keep is with two
opposite failure modes for a single retriever:

- **Query: `MAX_DB_CONNECTIONS`** (exact keyword) — BM25 nails this
  immediately (rerank score 8.2), since it's a literal string match dense
  embeddings can under-weight.
- **Query: "what happens when a database is overloaded"** (same underlying
  answer, zero keyword overlap) — dense search finds the same chunk purely
  on semantic similarity; BM25 alone would likely miss it.

Neither retriever alone covers both cases. Fusing them does.

![Side-by-side comparison of hybrid vs dense-only retrieved chunks for the same query](docs/screenshots/dashboard-comparison.png)

*Scroll down on the dashboard after asking a question with "compare hybrid
vs dense-only" checked - this is the two-column view showing what each
retrieval mode actually surfaced for the same query.*

## The eval framework, and a real bug it caught

I built a golden Q&A dataset (16 hand-written questions spanning
straightforward lookups, multi-hop questions requiring two documents,
deliberately unanswerable questions, and ambiguous ones) and an automated
scorer measuring correctness (LLM-as-judge against a reference answer),
retrieval relevance, faithfulness, and citation accuracy.

Running the suite surfaced a real calibration bug: my confidence score
averaged the reranker's top-3 scores, which meant a single very strong
match (rerank score 8.9) could still get blocked if the next two chunks
in top-k were weak filler — which happens often on short documents where
only one chunk is genuinely relevant. Short factual queries like *"what
port does the local dev server run on"* were failing purely because of
this averaging artifact, not because retrieval was actually bad.

I built a small diagnostic tool to inspect the raw scores behind any given
confidence calculation, confirmed the hypothesis against real query data,
and switched to using the **max** of the top-3 scores instead. The eval
suite gives a before/after I can point to rather than just asserting the
fix worked:

| Metric | Before fix | After fix |
|---|---|---|
| Correctness | 62.5% | **75.0%** |
| Retrieval relevance | 83.3% | **91.7%** |
| Faithfulness | 74.4% | **87.8%** |
| Citation accuracy | 74.4% | **87.8%** |

The fix was narrow on purpose — it resolved the false negative without
touching the one question in the suite that's *correctly* low-confidence
(a genuinely ambiguous "what should I do if something breaks" with no
single right answer). Validating that the fix didn't just paper over a
different problem mattered as much as the fix itself.

## Architecture

```
docs (md/txt/html/pdf)
    │
    ▼
loader → normalize to plaintext + metadata
    │
    ▼
chunker (fixed / structure-aware / semantic) ──► 3 parallel chunk sets
    │
    ▼
embed (sentence-transformers, local) + BM25 index, deduped at 0.95 cosine sim
    │
    ▼
ChromaDB (persistent, cosine space)
    │
    ▼
query ──► dense search ──┐
      └──► BM25 search  ──┼──► RRF fusion ──► cross-encoder rerank ──► top-k
                          ┘
    │
    ▼
grounded generation (cited) ──► citation verification (LLM judge) ──► confidence score
    │
    ▼
FastAPI (/v1/ask, /v1/retrieve, /v1/documents, /v1/ingest) ──► Streamlit dashboard
```

## Tech stack — and why it's free

| Component | Choice | Why |
|---|---|---|
| Embeddings | `sentence-transformers` (all-MiniLM-L6-v2) | Runs locally on CPU, no API key or cost |
| Reranker | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Same — local, free |
| Generation + judge | Groq (`openai/gpt-oss-120b`) | Free tier, no card required, fast enough for iterative eval runs |
| Vector store | ChromaDB | File-based, zero infra to stand up |
| Sparse search | BM25 (`rank_bm25`) | Keyword matching for exact terms embeddings miss |
| Fusion | Reciprocal Rank Fusion, configurable weighting | Simple, no training needed, handles incomparable score scales |
| API | FastAPI | Async-native, auto-generates OpenAPI docs |
| Dashboard | Streamlit | Fast to build, no separate frontend toolchain |
| Deployment | Docker + Docker Compose | One-command reproducible setup (`docker compose up --build`) for anyone reviewing the project |

The original design called for OpenAI embeddings and GPT-4-class
generation. Swapping to a fully free stack (local embeddings/reranking +
Groq's free tier) was a deliberate cost trade-off — the interesting
engineering (fusion logic, reranking, citation verification, confidence
calibration) is identical either way, and the architecture doesn't care
which embedding or generation provider sits behind the interface.

## Honest limitations

- **The eval corpus is 5 sample documents, not a production-scale corpus.**
  The chunking, retrieval, and eval methodology would scale to a real
  documentation set; the specific numbers above are demonstrative, not
  a claim about performance on arbitrary real-world docs.
- **Multi-hop questions score lower than single-document lookups.**
  Retrieval that requires combining two separate documents into one
  answer is a harder problem than the current fusion/rerank pipeline
  fully solves — worth a dedicated multi-hop retrieval strategy rather
  than relying on the reranker to surface both relevant chunks together.
- **Ambiguous-question scoring needs a different eval methodology.**
  Comparing an ambiguous question's answer against a single "expected"
  reference answer isn't quite right; a rubric-based judge (does the
  answer acknowledge the ambiguity, does it address at least one valid
  interpretation) would be more accurate than correctness-against-one-answer.

## What's next

- Per-chunking-strategy comparison report (fixed vs. structure-aware vs.
  semantic, isolated) — retrieval already supports filtering by strategy,
  the comparison run itself is pending a Groq free-tier daily quota reset
- A larger, more realistic eval corpus
- A recorded demo walkthrough
