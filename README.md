# RAG Pipeline with Hybrid Search Over Internal Docs

Production-style RAG system: ingests internal docs, indexes them with both
dense (vector) and sparse (BM25) search, retrieves relevant context, and
generates grounded answers with inline citations.

Built in phases - this repo now covers Phases 1 through 5: ingestion,
hybrid retrieval, grounded generation with citation verification, an
evaluation framework, and a FastAPI + Streamlit dashboard. See
`CASE_STUDY.md` for the full write-up and real eval numbers.

**Run it in one command with Docker:** `docker compose up --build`

## Setup

```bash
python3 -m venv venv
source venv/bin/activate       # Windows: venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
```

Embeddings run locally via `sentence-transformers` (`all-MiniLM-L6-v2`) -
no API key needed. The first run downloads the model (~80MB) and caches it,
so it'll be slower once and instant after that.

## Usage

Drop some `.md`, `.txt`, `.html`, or `.pdf` files into `data/raw/`, then:

```bash
python -m src.ingest data/raw --strategy all
```

This will:
1. Load and normalize every supported file in the folder
2. Chunk it using all three strategies (fixed, structure-aware, semantic)
3. Embed each chunk locally with `all-MiniLM-L6-v2`
4. Store it in ChromaDB (`data/chroma/`) and keep a parallel BM25 index
   (`data/bm25_corpus.pkl`) in sync
5. Skip near-duplicate chunks (cosine similarity > 0.95 against what's
   already indexed)

Sanity-check what's in the index:

```bash
python -m src.inspect_index
```

Query it with hybrid retrieval (dense + BM25 + RRF fusion + reranker):

```bash
python -m src.retrieve "how do I roll back a bad production deploy"
```

Ask a grounded, cited question (needs a free Groq API key - see below):

```bash
python -m src.generate "how do I roll back a bad production deploy"
```

This retrieves context, generates an answer with `[1]`-style citations,
verifies each citation actually supports its claim, and prints a composite
confidence score. If retrieval confidence is too low, it won't guess - it
tells you what it checked and suggests looking manually instead.

Run the evaluation suite against the golden Q&A dataset (`data/golden_qa.json`):

```bash
python -m src.evaluate
python -m src.evaluate --strategy semantic
python -m src.evaluate --compare
```

`--compare` runs the full suite once per chunking strategy plus once with
all strategies combined, and prints a comparison table across correctness,
retrieval relevance, faithfulness, and citation accuracy. This is the data
that backs up an "X% faithfulness, hybrid beats dense-only by Y points"
claim in a case study, rather than just asserting it. Groq's free tier has
both a per-minute and a per-day token limit - if you see rate limit waits,
that's expected and it'll recover on its own; if you hit the daily cap,
wait for it to roll over rather than re-running immediately.

Run the API and dashboard (needs two terminals, both with the venv active):

```bash
# terminal 1
uvicorn src.api:app --reload

# terminal 2
streamlit run src/dashboard.py
```

The API serves interactive docs at `http://localhost:8000/docs`. The
dashboard opens automatically in your browser and talks to the API - ask
a question, see the generated answer with its confidence breakdown, and
toggle "compare hybrid vs dense-only retrieval" to see side by side how
much hybrid search actually changes what gets retrieved.

API endpoints:
- `POST /v1/ask` - full pipeline: retrieve, generate, verify, score
- `POST /v1/retrieve` - retrieval only (`mode: "hybrid"` or `"dense"`), no generation
- `GET /v1/documents` - what's currently indexed, chunk counts per strategy
- `POST /v1/ingest` - ingest a folder synchronously

### Running with Docker

```bash
docker compose up --build
```

This builds one image, runs it as two services (`api` on :8000, `dashboard`
on :8501), and shares a `./data` volume between them so the index persists
across restarts. On first run, the API auto-seeds itself with the sample
docs in `data/raw/` if the index is empty - no manual ingest step needed.
Your `.env` file (with `GROQ_API_KEY`) is loaded into both containers via
`env_file`, so make sure it exists before running this.

Once it's up, the dashboard is at `http://localhost:8501` and the API docs
at `http://localhost:8000/docs`, same as running locally - the only
difference is the dashboard talks to the API by its container name
(`http://api:8000`) instead of `localhost`, handled automatically via the
`API_URL` environment variable.

Generation uses Groq's free API tier (no card required) rather than OpenAI,
since embeddings/reranking already run locally and this keeps the whole
project free end to end. Get a key at console.groq.com/keys and add it to
`.env` as `GROQ_API_KEY`.

Useful flags:
- `--k 15` - pull more candidates from each retriever before fusion (default 10)
- `--top 3` - return fewer/more results after reranking (default 5)
- `--dense-weight 0.5 --sparse-weight 0.5` - change how much each retriever
  contributes to the fused ranking (default 0.7 dense / 0.3 sparse)

## Project layout

```
src/
  config.py           paths + settings
  loaders.py          multi-format document loader (md/txt/html/pdf)
  chunking.py         fixed / structure-aware / semantic chunking
  store.py            chroma + bm25 storage, embedding, dedup
  ingest.py           CLI entrypoint for ingestion
  inspect_index.py    debugging tool - see what's currently indexed
  retrieve.py         dense + sparse + RRF fusion + reranker, CLI entrypoint
  generate.py         grounded generation + citation verification + confidence scoring
  evaluate.py         golden Q&A eval suite + per-strategy comparison
  debug_confidence.py diagnostic for why a query does/doesn't clear the confidence threshold
  api.py              FastAPI service (ask / retrieve / documents / ingest)
  dashboard.py         Streamlit dashboard, talks to the API
data/
  raw/            drop source docs here
  golden_qa.json  hand-written eval questions
  chroma/         chroma's persistent index (gitignored)
  bm25_corpus.pkl
```

## Roadmap

- [x] Phase 1 - ingestion & chunking pipeline
- [x] Phase 2 - hybrid retrieval (dense + BM25 + RRF fusion + reranker)
- [x] Phase 3 - grounded generation + citation verification
- [x] Phase 4 - evaluation framework (golden Q&A set, faithfulness, etc.)
- [x] Phase 5 - FastAPI service + Streamlit dashboard
- [~] Phase 6 - demo + case study (case study written: `CASE_STUDY.md`; demo video still pending)

Docker containerization is included (`docker compose up --build`) - see
above. The original guide placed this under Phase 5; it's set up as a
standalone addition here since the local dev workflow was validated first.
