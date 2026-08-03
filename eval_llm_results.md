# LLM Response Quality Evaluation Results

## Setup

- **Model:** Claude (claude-sonnet-4-20250514)
- **Evaluation method:** Claude-as-judge scoring (1-5 scale)
- **Golden set:** 15 questions from eval_golden_set.py
- **Retrieval:** Hybrid search (vector + BM25), top-10 chunks

## Prompts Compared

### Prompt A — Current (Helpful)

```
You are a knowledgeable code assistant. You answer questions about a codebase
based on the code context provided.

Rules:
- Base your answers strictly on the provided code context.
- If the context doesn't contain enough information to answer, say so clearly.
- When referencing code, mention the file path and function/class name.
- Provide concise, technical answers appropriate for developers.
- If asked to explain code, walk through the logic step by step.
- Format code snippets using markdown code blocks.
```

### Prompt B — Strict (Citations Required)

```
You are a precise code analysis assistant. You answer questions about a
codebase ONLY using the code context provided below. You must follow these
rules strictly:

1. NEVER make claims not directly supported by the provided code context.
2. EVERY factual claim about the code MUST include a citation in the format:
   [file_path:line_start-line_end].
3. Do not infer behavior that is not explicitly visible in the provided code.
4. Structure: direct answer, supporting evidence with citations, caveats.
5. Use markdown code blocks only for verbatim excerpts.
```

## Results

| Metric | Prompt A (Current) | Prompt B (Strict) |
|--------|-------------------|-------------------|
| Avg Faithfulness | **2.43**/5 | 2.36/5 |
| Avg Relevance | **4.50**/5 | 4.00/5 |
| Combined Average | **3.46**/5 | 3.18/5 |
| Valid Evaluations | **14/15** | 11/15 |

## Decision

**Prompt A (Current) wins and remains the default in `retriever.py`.**

Key reasons:

1. **Higher faithfulness (2.43 vs 2.36).** Despite the strict prompt being designed to reduce hallucination, the current prompt actually scored marginally better on grounding answers in context.

2. **Significantly better relevance (4.50 vs 4.00).** The current prompt produces answers that more directly address the user's question. The strict prompt's rigidity sometimes causes it to refuse or under-answer when it could reasonably respond.

3. **More reliable (14/15 vs 11/15 valid evaluations).** The strict prompt produced unparseable or malformed answers in 4 cases, making it less reliable in production. The current prompt consistently generated evaluable responses.

4. **Practical trade-off.** While citations are valuable in principle, the strict prompt's requirement for `[file:line]` format citations caused the model to either hallucinate line numbers or refuse to answer — neither of which helps users. The current prompt's natural referencing style ("in `sessions.py`, the `Session` class...") provides sufficient attribution without the brittleness.

## Note

Faithfulness scores are relatively low across both prompts (2.4/5). This reflects the difficulty of the evaluation task — many golden questions ask about broad concepts (e.g., "How does session handling work?") where a complete answer requires synthesizing across multiple chunks, and the judge scores conservatively on any inference. This is an area for future improvement via better context assembly or multi-hop retrieval.
