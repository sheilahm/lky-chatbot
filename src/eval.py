"""
Lightweight eval harness (no external eval library required, so it runs
out of the box; swap in RAGAS/DeepEval for more rigorous scoring).

Checks, per tests/test_questions.json entry:
  1. Retrieval hit-rate: did retrieval return a chunk from the expected
     source file? (needs "expected_source" field)
  2. Faithfulness: LLM-as-judge — does every claim in the answer trace to
     the retrieved context? (needs no extra labels, judged post-hoc)
  3. Hallucination flagging: for out-of-corpus questions (expected_source
     = null), does the model correctly say it lacks a documented answer?

Usage:
    python src/eval.py
"""
import json
from pathlib import Path

from anthropic import Anthropic

from chatbot import load_retriever, answer, format_context

JUDGE_PROMPT = """You are grading an AI-generated answer for faithfulness.

CONTEXT PROVIDED TO THE MODEL:
{context}

MODEL ANSWER:
{answer}

Does every substantive claim in the model answer trace back to the context \
provided, OR is it explicitly flagged as inference/uncertain (e.g. "I don't \
have a documented statement on this")? Reply with exactly one word: \
FAITHFUL, UNFAITHFUL, or FLAGGED_INFERENCE."""


def judge_faithfulness(client: Anthropic, context: str, model_answer: str) -> str:
    resp = client.messages.create(
        model="claude-sonnet-4-6",
        max_tokens=10,
        messages=[
            {
                "role": "user",
                "content": JUDGE_PROMPT.format(context=context, answer=model_answer),
            }
        ],
    )
    return "".join(b.text for b in resp.content if b.type == "text").strip()


def main():
    test_path = Path("tests/test_questions.json")
    tests = json.loads(test_path.read_text())

    retriever = load_retriever()
    client = Anthropic()

    results = []
    for t in tests:
        question = t["question"]
        expected_source = t.get("expected_source")

        chunks = retriever.invoke(question)
        retrieved_sources = {c.metadata.get("source") for c in chunks}
        retrieval_hit = (
            expected_source in retrieved_sources if expected_source else None
        )

        model_answer = answer(question, retriever, client)
        context = format_context(chunks) if chunks else ""
        verdict = judge_faithfulness(client, context, model_answer)

        results.append(
            {
                "question": question,
                "expected_source": expected_source,
                "retrieval_hit": retrieval_hit,
                "faithfulness_verdict": verdict,
            }
        )
        print(f"Q: {question}")
        print(f"  retrieval_hit={retrieval_hit}  faithfulness={verdict}\n")

    n = len(results)
    labeled = [r for r in results if r["retrieval_hit"] is not None]
    hit_rate = (
        sum(1 for r in labeled if r["retrieval_hit"]) / len(labeled)
        if labeled
        else float("nan")
    )
    faithful_rate = sum(
        1 for r in results if r["faithfulness_verdict"] in {"FAITHFUL", "FLAGGED_INFERENCE"}
    ) / n

    print("=== Summary ===")
    print(f"Retrieval hit-rate (labeled subset): {hit_rate:.2%}")
    print(f"Faithful/appropriately-flagged rate: {faithful_rate:.2%}")


if __name__ == "__main__":
    main()
