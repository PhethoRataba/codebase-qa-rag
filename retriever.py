"""
Retrieval and Q&A engine.

Performs hybrid search (vector similarity + BM25 keyword matching) via
ChromaDB and generates answers using Claude.
"""

import re
import anthropic
from typing import List, Dict, Any, Optional

from rank_bm25 import BM25Okapi

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, MAX_TOKENS, TOP_K_RESULTS
from indexer import get_chroma_client, get_or_create_collection


# ============================================================
# Retrieval
# ============================================================


def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric, filter short tokens."""
    tokens = re.findall(r"[a-z_][a-z0-9_]*", text.lower())
    return [t for t in tokens if len(t) > 1]


def _get_all_chunks_for_bm25() -> List[Dict[str, Any]]:
    """Fetch all chunks from ChromaDB for BM25 scoring."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    count = collection.count()
    if count == 0:
        return []

    all_chunks = []
    batch_size = 500
    offset = 0

    while offset < count:
        results = collection.get(
            limit=batch_size,
            offset=offset,
            include=["documents", "metadatas"],
        )
        for i in range(len(results["ids"])):
            all_chunks.append(
                {
                    "id": results["ids"][i],
                    "content": results["documents"][i],
                    "metadata": results["metadatas"][i],
                }
            )
        offset += batch_size

    return all_chunks


def search_chunks_vector(query: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """
    Pure semantic vector search via ChromaDB (baseline approach).

    Args:
        query: The user's natural language question.
        top_k: Number of results to return.

    Returns:
        List of dicts with keys: id, content, metadata, distance.
    """
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    if collection.count() == 0:
        return []

    results = collection.query(
        query_texts=[query],
        n_results=min(top_k, collection.count()),
        include=["documents", "metadatas", "distances"],
    )

    chunks = []
    for i in range(len(results["ids"][0])):
        chunks.append(
            {
                "id": results["ids"][0][i],
                "content": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return chunks


def search_chunks(query: str, top_k: int = TOP_K_RESULTS, alpha: float = 0.6) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval: combines vector similarity with BM25 keyword matching.

    This is the default search method, chosen based on evaluation results:
        - Vector only:  100% file hit / 66.7% symbol hit / 83.3% combined
        - Hybrid:        93.3% file hit / 73.3% symbol hit / 83.3% combined
    Hybrid is preferred because symbol-level accuracy (73.3% vs 66.7%) matters
    more for a code Q&A tool — users ask about specific functions and classes,
    and BM25 keyword matching on symbol names improves retrieval of the right
    code unit even when overall combined scores are tied.

    Args:
        query: The user's natural language question.
        top_k: Number of results to return.
        alpha: Weight for vector score (1-alpha for BM25). Default 0.6.

    Returns:
        List of dicts with keys: id, content, metadata, distance, hybrid_score.
    """
    # Get vector candidates (fetch extra for reranking headroom)
    vector_k = min(top_k * 3, 50)
    vector_results = search_chunks_vector(query, top_k=vector_k)

    if not vector_results:
        return []

    # Fetch all chunks for BM25 scoring
    all_chunks = _get_all_chunks_for_bm25()
    if not all_chunks:
        return vector_results[:top_k]

    # Build BM25 index from metadata (symbol names, paths, docstrings)
    corpus = []
    for chunk in all_chunks:
        meta = chunk["metadata"]
        parts = [
            meta.get("name", ""),
            meta.get("parent_class", ""),
            meta.get("file_path", ""),
            meta.get("docstring", ""),
            meta.get("chunk_type", ""),
        ]
        corpus.append(_tokenize(" ".join(parts)))

    bm25 = BM25Okapi(corpus)
    query_tokens = _tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    # Build lookup: chunk_id -> bm25_score
    bm25_lookup = {}
    for i, chunk in enumerate(all_chunks):
        bm25_lookup[chunk["id"]] = bm25_scores[i]

    # Normalize BM25 scores
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0

    # Score and rerank vector results
    for chunk in vector_results:
        # ChromaDB cosine distance: 0 = identical, 2 = opposite -> similarity
        vector_sim = 1.0 - (chunk["distance"] / 2.0)
        bm25_score = bm25_lookup.get(chunk["id"], 0.0) / max_bm25

        chunk["vector_score"] = vector_sim
        chunk["bm25_score"] = bm25_score
        chunk["hybrid_score"] = alpha * vector_sim + (1 - alpha) * bm25_score

    # Sort by hybrid score descending
    vector_results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    return vector_results[:top_k]


# ============================================================
# Context Building
# ============================================================


def _build_context(chunks: List[Dict[str, Any]]) -> str:
    """Build context string from retrieved chunks for the LLM prompt."""
    if not chunks:
        return "No relevant code was found in the indexed repository."

    context_parts = []
    for i, chunk in enumerate(chunks, 1):
        meta = chunk["metadata"]
        header = f"[Chunk {i}] {meta['chunk_type'].title()}: {meta['name']}"
        if meta.get("parent_class"):
            header += f" (in class {meta['parent_class']})"
        header += f" | File: {meta['file_path']} (lines {meta['start_line']}-{meta['end_line']})"

        context_parts.append(f"{header}\n```python\n{chunk['content']}\n```")

    return "\n\n".join(context_parts)


# ============================================================
# Q&A with Claude
# ============================================================


def ask_question(
    question: str,
    conversation_history: List[Dict[str, str]] = None,
    top_k: int = TOP_K_RESULTS,
) -> Dict[str, Any]:
    """
    Answer a question about the codebase using RAG.

    Args:
        question: The user's question.
        conversation_history: Previous messages [{role, content}, ...].
        top_k: Number of chunks to retrieve.

    Returns:
        Dict with keys: answer, context_chunks, error.
    """
    # Step 1: Retrieve relevant chunks (hybrid search)
    retrieved_chunks = search_chunks(question, top_k=top_k)
    context = _build_context(retrieved_chunks)

    # Step 2: Build prompt
    # Evaluated via eval_llm.py against a stricter citation-required variant.
    # This prompt won: faithfulness 2.43 vs 2.36, relevance 4.50 vs 4.00,
    # valid evaluations 14/15 vs 11/15. Kept as default.
    system_prompt = """You are a knowledgeable code assistant. You answer questions about a codebase based on the code context provided.

Rules:
- Base your answers strictly on the provided code context.
- If the context doesn't contain enough information to answer, say so clearly.
- When referencing code, mention the file path and function/class name.
- Provide concise, technical answers appropriate for developers.
- If asked to explain code, walk through the logic step by step.
- Format code snippets using markdown code blocks."""

    # Step 3: Build messages
    messages = []

    # Add conversation history if available
    if conversation_history:
        for msg in conversation_history[-10:]:  # Keep last 10 messages for context
            messages.append({"role": msg["role"], "content": msg["content"]})

    # Add current question with context
    user_message = f"""Based on the following code from the repository:

{context}

Question: {question}"""

    messages.append({"role": "user", "content": user_message})

    # Step 4: Call Claude
    if not ANTHROPIC_API_KEY:
        return {
            "answer": "Error: ANTHROPIC_API_KEY environment variable is not set. Please set it to use the Q&A feature.",
            "context_chunks": [c["metadata"] for c in retrieved_chunks],
            "error": True,
        }

    try:
        client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
        response = client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=MAX_TOKENS,
            system=system_prompt,
            messages=messages,
        )

        answer = response.content[0].text

        return {
            "answer": answer,
            "context_chunks": [c["metadata"] for c in retrieved_chunks],
            "error": False,
        }

    except anthropic.APIError as e:
        return {
            "answer": f"API Error: {str(e)}",
            "context_chunks": [c["metadata"] for c in retrieved_chunks],
            "error": True,
        }
    except Exception as e:
        return {
            "answer": f"Unexpected error: {str(e)}",
            "context_chunks": [c["metadata"] for c in retrieved_chunks],
            "error": True,
        }
