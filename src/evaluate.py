import argparse
import json
import re
import time

from groq import Groq

from src.config import GOLDEN_QA_PATH, GROQ_API_KEY, GROQ_MODEL
from src.generate import answer_question, chat_completion_with_retry

_client = None


def _get_client() -> Groq:
    global _client
    if _client is None:
        _client = Groq(api_key=GROQ_API_KEY)
    return _client


def load_golden_qa() -> list[dict]:
    with open(GOLDEN_QA_PATH) as f:
        return json.load(f)


def judge_correctness(question: str, generated: str, expected: str) -> float:
    prompt = f"""Question: {question}

Expected answer: {expected}

Generated answer: {generated}

Does the generated answer convey the same key information as the expected answer? \
Minor wording differences are fine. Missing or contradicting key facts is not.

Respond with ONLY a number from 0 to 1 (e.g. 0.0, 0.5, 1.0), nothing else."""

    client = _get_client()
    response = chat_completion_with_retry(
        client,
        model=GROQ_MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    raw = response.choices[0].message.content.strip()
    match = re.search(r"[01](\.\d+)?", raw)
    return float(match.group()) if match else 0.0


def eval_one(qa: dict, strategy: str | None = None) -> dict:
    result = answer_question(qa["question"], strategy=strategy)

    if qa["type"] == "unanswerable":
        # correct behavior here is declining to answer, not answering
        correctly_declined = result["answer"] is None
        return {
            "question": qa["question"],
            "type": qa["type"],
            "correctness": 1.0 if correctly_declined else 0.0,
            "retrieval_relevance": None,
            "faithfulness": None,
            "citation_accuracy": None,
            "note": "correctly declined" if correctly_declined else "WRONGLY ANSWERED an unanswerable question",
        }

    if result["answer"] is None:
        # should have answered but didn't - full miss
        return {
            "question": qa["question"],
            "type": qa["type"],
            "correctness": 0.0,
            "retrieval_relevance": 0.0,
            "faithfulness": 0.0,
            "citation_accuracy": 0.0,
            "note": "failed to answer a question that should have been answerable",
        }

    correctness = (
        judge_correctness(qa["question"], result["answer"], qa["expected_answer"])
        if qa["expected_answer"] else None
    )
    retrieval_relevance = (
        1.0 if qa["expected_source"] and qa["expected_source"] in result["sources"] else
        (0.0 if qa["expected_source"] else None)
    )

    return {
        "question": qa["question"],
        "type": qa["type"],
        "correctness": correctness,
        "retrieval_relevance": retrieval_relevance,
        "faithfulness": result["citation_coverage"],  # claims grounded in retrieved context
        "citation_accuracy": result["citation_coverage"],
        "note": "",
    }


def run_eval(strategy: str | None = None, verbose: bool = True) -> dict:
    golden_qa = load_golden_qa()
    results = []
    for qa in golden_qa:
        results.append(eval_one(qa, strategy=strategy))
        time.sleep(1)  # spread requests out - free tier TPM limit is easy to hit otherwise

    if verbose:
        label = strategy or "all strategies combined"
        print(f"\n=== eval run: {label} ===")
        for r in results:
            score_str = f"correctness={r['correctness']}" if r["correctness"] is not None else "(unscored)"
            print(f"  [{r['type']:12}] {score_str:20} {r['question'][:60]}")
            if r["note"]:
                print(f"    -> {r['note']}")

    def avg(key):
        vals = [r[key] for r in results if r[key] is not None]
        return round(sum(vals) / len(vals), 3) if vals else None

    return {
        "strategy": strategy or "combined",
        "n_questions": len(results),
        "avg_correctness": avg("correctness"),
        "avg_retrieval_relevance": avg("retrieval_relevance"),
        "avg_faithfulness": avg("faithfulness"),
        "avg_citation_accuracy": avg("citation_accuracy"),
    }


def compare_strategies():
    summaries = []
    for strategy in [None, "fixed", "structure", "semantic"]:
        summaries.append(run_eval(strategy=strategy, verbose=False))

    print(f"\n{'strategy':<12} {'correctness':<13} {'retrieval':<12} {'faithfulness':<14} {'citations':<10}")
    for s in summaries:
        print(f"{s['strategy']:<12} {s['avg_correctness'] or '-':<13} "
              f"{s['avg_retrieval_relevance'] or '-':<12} {s['avg_faithfulness'] or '-':<14} "
              f"{s['avg_citation_accuracy'] or '-':<10}")

    return summaries


def main():
    parser = argparse.ArgumentParser(description="Run the golden Q&A eval suite")
    parser.add_argument("--strategy", choices=["fixed", "structure", "semantic"],
                         help="restrict retrieval to one chunking strategy")
    parser.add_argument("--compare", action="store_true",
                         help="run all strategies and print a comparison table")
    args = parser.parse_args()

    if args.compare:
        compare_strategies()
    else:
        summary = run_eval(strategy=args.strategy)
        print(f"\n{json.dumps(summary, indent=2)}")


if __name__ == "__main__":
    main()
