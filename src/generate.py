import argparse
import json
import math
import re
import time

from groq import Groq, RateLimitError

from src.config import GROQ_API_KEY, GROQ_MODEL, MIN_CONFIDENCE_TO_ANSWER
from src.retrieve import hybrid_search

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        if not GROQ_API_KEY:
            raise RuntimeError("GROQ_API_KEY not set - add it to your .env file")
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def chat_completion_with_retry(client: Groq, max_retries: int = 6, **kwargs):
    # groq free tier rate limits hit fairly easily during eval runs
    wait = 3
    for attempt in range(max_retries):
        try:
            return client.chat.completions.create(**kwargs)
        except RateLimitError:
            if attempt == max_retries - 1:
                raise
            print(f"    (rate limited, waiting {wait}s...)")
            time.sleep(wait)
            wait = min(wait * 2, 30)


SYSTEM_PROMPT = """You are a documentation assistant. Answer the question using ONLY the \
numbered context blocks provided below. Rules:

- Cite the context block(s) that support each claim using bracketed numbers, e.g. [1] or [2][3].
- Use plain square brackets only - the characters [ and ] - never any other bracket style.
- Every factual sentence needs at least one citation.
- If the context doesn't contain enough information to answer, say so explicitly \
instead of guessing - do not use outside knowledge.
- Be concise. Don't repeat the question back."""


def build_context(chunks: list[dict]) -> str:
    blocks = []
    for i, chunk in enumerate(chunks, 1):
        source = chunk["metadata"]["source"]
        blocks.append(f"[{i}] (source: {source})\n{chunk['text']}")
    return "\n\n".join(blocks)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def retrieval_confidence(chunks: list[dict]) -> float:
    # max of top 3, not avg - one strong match shouldn't get diluted
    if not chunks:
        return 0.0
    top_scores = [c["rerank_score"] for c in chunks[:3]]
    return _sigmoid(max(top_scores))


def generate_answer(query: str, chunks: list[dict]) -> str:
    context = build_context(chunks)
    client = _get_client()

    response = chat_completion_with_retry(
        client,
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Context:\n\n{context}\n\nQuestion: {query}"},
        ],
        temperature=0.1,
    )
    answer = response.choices[0].message.content
    # some models output fullwidth brackets 【1】 instead of [1]
    return answer.replace("【", "[").replace("】", "]")


def verify_citations(query: str, answer: str, chunks: list[dict]) -> dict:
    citation_numbers = sorted(set(int(n) for n in re.findall(r"\[(\d+)\]", answer)))
    if not citation_numbers:
        return {"citations": [], "completeness": "none", "citation_coverage": 0.0}

    context = build_context(chunks)
    judge_prompt = f"""You are checking an AI-generated answer for accuracy against its sources.

Question: {query}

Answer given:
{answer}

Source context blocks:
{context}

For each citation number used in the answer ({citation_numbers}), check whether that \
source block actually supports the specific claim it's attached to in the answer.

Also judge whether the answer as a whole addresses the full question: "full", "partial", or "none".

Respond with ONLY valid JSON, no other text, in this exact format:
{{"citations": [{{"number": 1, "supported": true}}, {{"number": 2, "supported": false}}], \
"completeness": "full"}}"""

    client = _get_client()
    response = chat_completion_with_retry(
        client,
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": judge_prompt}],
        temperature=0,
    )

    raw = response.choices[0].message.content.strip()
    raw = re.sub(r"^```json\s*|\s*```$", "", raw)  # strip markdown fences if the model adds them

    try:
        result = json.loads(raw)
    except json.JSONDecodeError:
        # judge didn't return clean JSON - treat as unverifiable rather than crashing
        return {"citations": [], "completeness": "unknown", "citation_coverage": 0.0}

    supported = sum(1 for c in result.get("citations", []) if c.get("supported"))
    total = len(result.get("citations", []))
    result["citation_coverage"] = supported / total if total else 0.0
    return result


def answer_question(query: str, k: int = 10, top_n: int = 5, strategy: str | None = None) -> dict:
    chunks = hybrid_search(query, k=k, top_n=top_n, strategy=strategy)
    confidence = retrieval_confidence(chunks)

    if confidence < MIN_CONFIDENCE_TO_ANSWER:
        return {
            "answer": None,
            "reason": "insufficient context",
            "retrieval_confidence": round(confidence, 3),
            "sources_checked": [c["metadata"]["source"] for c in chunks],
            "suggestion": "None of the retrieved chunks looked strongly relevant. "
                          "Try rephrasing, or check these documents manually.",
        }

    answer = generate_answer(query, chunks)
    verification = verify_citations(query, answer, chunks)

    completeness_score = {"full": 1.0, "partial": 0.5, "none": 0.0, "unknown": 0.5}.get(
        verification.get("completeness", "unknown"), 0.5
    )
    composite = round((confidence + verification["citation_coverage"] + completeness_score) / 3, 3)

    return {
        "answer": answer,
        "retrieval_confidence": round(confidence, 3),
        "citation_coverage": round(verification["citation_coverage"], 3),
        "completeness": verification.get("completeness", "unknown"),
        "composite_confidence": composite,
        "unsupported_citations": [c["number"] for c in verification.get("citations", []) if not c.get("supported")],
        "sources": [c["metadata"]["source"] for c in chunks],
    }


def main():
    parser = argparse.ArgumentParser(description="Ask a grounded, cited question against the index")
    parser.add_argument("query")
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--top", type=int, default=5)
    args = parser.parse_args()

    result = answer_question(args.query, k=args.k, top_n=args.top)

    if result["answer"] is None:
        print(f"\nCouldn't answer confidently (retrieval confidence: {result['retrieval_confidence']})")
        print(f"Checked: {', '.join(result['sources_checked'])}")
        print(result["suggestion"])
        return

    print(f"\n{result['answer']}\n")
    print(f"--- confidence: {result['composite_confidence']} "
          f"(retrieval: {result['retrieval_confidence']}, "
          f"citations: {result['citation_coverage']}, "
          f"completeness: {result['completeness']}) ---")
    if result["unsupported_citations"]:
        print(f"WARNING: citations {result['unsupported_citations']} were not verified as supported")
    print(f"sources: {', '.join(set(result['sources']))}")


if __name__ == "__main__":
    main()
