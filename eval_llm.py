"""
LLM response quality evaluation.

Compares two system prompts for the ask_question pipeline using
Claude-as-a-judge to score answers on faithfulness and relevance.

Prompts:
  A) Current prompt (conversational, helpful)
  B) Strict prompt (requires citations, refuses if context insufficient)

Scoring (1-5 scale via Claude judge):
  - Faithfulness: Is the answer grounded in the provided context? No hallucination?
  - Relevance: Does the answer actually address the question asked?
"""

import json
import time
import anthropic
from typing import List, Dict, Any

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_TOKENS, TOP_K_RESULTS
from retriever import search_chunks, _build_context
from eval_golden_set import get_golden_set


# ============================================================
# System Prompts Under Evaluation
# ============================================================

PROMPT_A = """You are a knowledgeable code assistant. You answer questions about a codebase based on the code context provided.

Rules:
- Base your answers strictly on the provided code context.
- If the context doesn't contain enough information to answer, say so clearly.
- When referencing code, mention the file path and function/class name.
- Provide concise, technical answers appropriate for developers.
- If asked to explain code, walk through the logic step by step.
- Format code snippets using markdown code blocks."""

PROMPT_B = """You are a precise code analysis assistant. You answer questions about a codebase ONLY using the code context provided below. You must follow these rules strictly:

1. NEVER make claims not directly supported by the provided code context. If the context does not contain sufficient information to answer the question, respond with: "The provided context does not contain enough information to answer this question."

2. EVERY factual claim about the code MUST include a citation in the format: [file_path:line_start-line_end]. For example: "The Session class manages cookies [requests/sessions.py:100-150]."

3. Do not infer behavior that is not explicitly visible in the provided code snippets. Do not speculate about code outside the context.

4. Structure your answer as:
   - A direct answer to the question (1-2 sentences)
   - Supporting evidence with citations
   - Any caveats about what the context does NOT show

5. Format code references using inline backticks. Use markdown code blocks only for multi-line code excerpts taken verbatim from the context."""


PROMPT_LABELS = {
    "A": "Current (Helpful)",
    "B": "Strict (Citations Required)",
}


# ============================================================
# Generate Answers with Each Prompt
# ============================================================


def generate_answer(question: str, system_prompt: str, context: str) -> str:
    """Generate an answer using a specific system prompt and context."""
    if not ANTHROPIC_API_KEY:
        return "ERROR: No API key set."

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    user_message = f"""Based on the following code from the repository:

{context}

Question: {question}"""

    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=[{"role": "user", "content": user_message}],
        )
        return response.content[0].text
    except Exception as e:
        return f"ERROR: {str(e)}"


# ============================================================
# Claude-as-Judge Scoring
# ============================================================

JUDGE_PROMPT = """You are an impartial evaluator assessing the quality of a code Q&A answer. You will be given:
- The original question
- The code context that was provided to the answering model
- The model's answer

Score the answer on two dimensions (1-5 scale):

FAITHFULNESS (1-5): Is the answer grounded in the provided code context?
- 5: Every claim is directly supported by the context. No hallucination.
- 4: Nearly all claims supported; minor inferences that are reasonable.
- 3: Mostly grounded but includes some unsupported statements.
- 2: Significant claims not supported by context.
- 1: Mostly hallucinated or fabricated information.

RELEVANCE (1-5): Does the answer actually address the question?
- 5: Directly and completely answers the question.
- 4: Answers the question well but misses minor aspects.
- 3: Partially answers the question.
- 2: Tangentially related but doesn't really answer it.
- 1: Does not address the question at all.

Respond ONLY with valid JSON in this exact format (no other text):
{"faithfulness": <int 1-5>, "relevance": <int 1-5>, "reasoning": "<one sentence explanation>"}"""


def judge_answer(question: str, context: str, answer: str) -> Dict[str, Any]:
    """Use Claude to score an answer on faithfulness and relevance."""
    if not ANTHROPIC_API_KEY:
        return {"faithfulness": 0, "relevance": 0, "reasoning": "No API key"}

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    eval_message = f"""QUESTION: {question}

CODE CONTEXT PROVIDED:
{context[:3000]}

MODEL'S ANSWER:
{answer}"""

    try:
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=500,
            system=JUDGE_PROMPT,
            messages=[{"role": "user", "content": eval_message}],
        )

        result_text = response.content[0].text.strip()

        # Parse JSON response
        # Handle cases where model wraps in markdown code block
        if result_text.startswith("```"):
            result_text = result_text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        result = json.loads(result_text)
        return {
            "faithfulness": int(result.get("faithfulness", 0)),
            "relevance": int(result.get("relevance", 0)),
            "reasoning": result.get("reasoning", ""),
        }
    except (json.JSONDecodeError, KeyError, ValueError) as e:
        return {"faithfulness": 0, "relevance": 0, "reasoning": f"Parse error: {e}"}
    except Exception as e:
        return {"faithfulness": 0, "relevance": 0, "reasoning": f"API error: {e}"}


# ============================================================
# Main Evaluation
# ============================================================


def run_evaluation():
    """Run the full LLM evaluation comparing both prompts."""
    golden_set = get_golden_set()

    print("=" * 90)
    print("LLM RESPONSE QUALITY EVALUATION: Prompt A vs Prompt B")
    print("=" * 90)
    print(f"\nPrompt A: {PROMPT_LABELS['A']}")
    print(f"Prompt B: {PROMPT_LABELS['B']}")
    print(f"\nGolden set: {len(golden_set)} questions")
    print(f"Model: {CLAUDE_MODEL}")
    print(f"Scoring: Claude-as-judge (faithfulness 1-5, relevance 1-5)")
    print()

    results_a = []
    results_b = []

    # Header
    print(f"{'#':<3} {'Question':<45} {'A Faith':<8} {'A Rel':<7} {'B Faith':<8} {'B Rel':<7}")
    print("-" * 80)

    for i, entry in enumerate(golden_set, 1):
        question = entry["question"]

        # Retrieve chunks (same retrieval for both prompts — fair comparison)
        chunks = search_chunks(question, top_k=TOP_K_RESULTS)
        context = _build_context(chunks)

        # Generate answers with each prompt
        answer_a = generate_answer(question, PROMPT_A, context)
        time.sleep(1)  # Rate limit courtesy
        answer_b = generate_answer(question, PROMPT_B, context)
        time.sleep(1)

        # Judge both answers
        score_a = judge_answer(question, context, answer_a)
        time.sleep(1)
        score_b = judge_answer(question, context, answer_b)
        time.sleep(1)

        results_a.append(score_a)
        results_b.append(score_b)

        # Print row
        print(
            f"{i:<3} {question[:43]:<45} "
            f"{score_a['faithfulness']:<8} {score_a['relevance']:<7} "
            f"{score_b['faithfulness']:<8} {score_b['relevance']:<7}"
        )

    # Calculate averages
    valid_a = [r for r in results_a if r["faithfulness"] > 0]
    valid_b = [r for r in results_b if r["faithfulness"] > 0]

    avg_faith_a = sum(r["faithfulness"] for r in valid_a) / len(valid_a) if valid_a else 0
    avg_rel_a = sum(r["relevance"] for r in valid_a) / len(valid_a) if valid_a else 0
    avg_faith_b = sum(r["faithfulness"] for r in valid_b) / len(valid_b) if valid_b else 0
    avg_rel_b = sum(r["relevance"] for r in valid_b) / len(valid_b) if valid_b else 0

    combined_a = (avg_faith_a + avg_rel_a) / 2
    combined_b = (avg_faith_b + avg_rel_b) / 2

    # Summary
    print("\n" + "=" * 90)
    print("RESULTS SUMMARY")
    print("=" * 90)
    print(f"\n{'Metric':<25} {'Prompt A (Current)':<25} {'Prompt B (Strict)':<25}")
    print("-" * 75)
    print(f"{'Avg Faithfulness':<25} {avg_faith_a:.2f}/5{'':<19} {avg_faith_b:.2f}/5")
    print(f"{'Avg Relevance':<25} {avg_rel_a:.2f}/5{'':<19} {avg_rel_b:.2f}/5")
    print(f"{'Combined Average':<25} {combined_a:.2f}/5{'':<19} {combined_b:.2f}/5")
    print(f"{'Valid Evaluations':<25} {len(valid_a)}/{len(results_a)}{'':<17} {len(valid_b)}/{len(results_b)}")

    print("\n" + "-" * 75)
    if combined_b > combined_a:
        winner = "B"
        print(f"WINNER: Prompt B ({PROMPT_LABELS['B']})")
        print("Recommendation: Update retriever.py to use the strict prompt.")
    elif combined_a > combined_b:
        winner = "A"
        print(f"WINNER: Prompt A ({PROMPT_LABELS['A']})")
        print("Recommendation: Keep current prompt in retriever.py.")
    else:
        # Tie-break on faithfulness (more important for RAG)
        if avg_faith_b > avg_faith_a:
            winner = "B"
            print(f"TIE on combined — Prompt B wins on faithfulness ({avg_faith_b:.2f} vs {avg_faith_a:.2f})")
            print("Recommendation: Update retriever.py to use the strict prompt.")
        else:
            winner = "A"
            print(f"TIE on combined — Prompt A wins/ties on faithfulness ({avg_faith_a:.2f} vs {avg_faith_b:.2f})")
            print("Recommendation: Keep current prompt in retriever.py.")

    return {
        "prompt_a": {"faithfulness": avg_faith_a, "relevance": avg_rel_a, "combined": combined_a},
        "prompt_b": {"faithfulness": avg_faith_b, "relevance": avg_rel_b, "combined": combined_b},
        "winner": winner,
        "prompt_a_text": PROMPT_A,
        "prompt_b_text": PROMPT_B,
    }


if __name__ == "__main__":
    if not ANTHROPIC_API_KEY:
        print("ERROR: Set ANTHROPIC_API_KEY environment variable to run evaluation.")
        print("       This script makes ~60 API calls (4 per question x 15 questions).")
        exit(1)

    results = run_evaluation()

    print("\n\nTo apply the winning prompt, update the system_prompt in retriever.py's ask_question().")
    if results["winner"] == "B":
        print("\nWinning prompt (B - Strict):")
        print("-" * 40)
        print(results["prompt_b_text"])
