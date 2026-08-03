"""
Retrieval evaluation script.

Compares two retrieval approaches against a golden Q&A set:
1. Pure vector search (ChromaDB semantic similarity)
2. Hybrid search (vector + BM25 keyword matching on code symbols)

Prints a comparison table and recommends the better approach.
"""

import re
import math
from typing import List, Dict, Any
from pathlib import Path

from rank_bm25 import BM25Okapi

from config import TOP_K_RESULTS
from indexer import get_chroma_client, get_or_create_collection
from eval_golden_set import get_golden_set


# ============================================================
# Retrieval Method 1: Pure Vector Search (existing approach)
# ============================================================


def vector_search(query: str, top_k: int = TOP_K_RESULTS) -> List[Dict[str, Any]]:
    """Pure semantic vector search via ChromaDB."""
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


# ============================================================
# Retrieval Method 2: Hybrid (Vector + BM25 keyword reranking)
# ============================================================


def _get_all_chunks() -> List[Dict[str, Any]]:
    """Fetch all chunks from ChromaDB for BM25 indexing."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)

    count = collection.count()
    if count == 0:
        return []

    # Fetch all documents in batches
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


def _tokenize(text: str) -> List[str]:
    """Simple tokenizer: lowercase, split on non-alphanumeric, filter short tokens."""
    tokens = re.findall(r"[a-z_][a-z0-9_]*", text.lower())
    return [t for t in tokens if len(t) > 1]


def _build_bm25_corpus(chunks: List[Dict[str, Any]]) -> tuple:
    """Build BM25 corpus from chunk metadata (names, file paths, docstrings)."""
    corpus = []
    for chunk in chunks:
        meta = chunk["metadata"]
        # Build a searchable text from metadata fields (symbol-focused)
        parts = [
            meta.get("name", ""),
            meta.get("parent_class", ""),
            meta.get("file_path", ""),
            meta.get("docstring", ""),
            meta.get("chunk_type", ""),
        ]
        text = " ".join(parts)
        corpus.append(_tokenize(text))
    return corpus


def hybrid_search(query: str, top_k: int = TOP_K_RESULTS, alpha: float = 0.6) -> List[Dict[str, Any]]:
    """
    Hybrid retrieval: combines vector similarity scores with BM25 keyword scores.

    Args:
        query: Natural language question.
        top_k: Number of results to return.
        alpha: Weight for vector score (1-alpha for BM25). Default 0.6 favors vector.

    Returns:
        List of chunk dicts sorted by combined score.
    """
    # Get vector results (fetch more than top_k to allow reranking)
    vector_k = min(top_k * 3, 50)
    vector_results = vector_search(query, top_k=vector_k)

    if not vector_results:
        return []

    # Get all chunks for BM25
    all_chunks = _get_all_chunks()
    if not all_chunks:
        return vector_results[:top_k]

    # Build BM25 index
    corpus = _build_bm25_corpus(all_chunks)
    bm25 = BM25Okapi(corpus)

    # Score query with BM25
    query_tokens = _tokenize(query)
    bm25_scores = bm25.get_scores(query_tokens)

    # Create a lookup: chunk_id -> bm25_score
    bm25_lookup = {}
    for i, chunk in enumerate(all_chunks):
        bm25_lookup[chunk["id"]] = bm25_scores[i]

    # Normalize BM25 scores to [0, 1]
    max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0

    # Normalize vector distances to similarity scores [0, 1]
    # ChromaDB cosine distance: 0 = identical, 2 = opposite
    # Convert to similarity: 1 - (distance / 2)
    for chunk in vector_results:
        vector_sim = 1.0 - (chunk["distance"] / 2.0)
        bm25_score = bm25_lookup.get(chunk["id"], 0.0) / max_bm25

        # Combined score
        chunk["vector_score"] = vector_sim
        chunk["bm25_score"] = bm25_score
        chunk["hybrid_score"] = alpha * vector_sim + (1 - alpha) * bm25_score

    # Sort by hybrid score (descending)
    vector_results.sort(key=lambda x: x["hybrid_score"], reverse=True)

    return vector_results[:top_k]


# ============================================================
# Evaluation Logic
# ============================================================


def check_hit(results: List[Dict[str, Any]], expected_file: str, expected_symbol: str) -> Dict[str, bool]:
    """
    Check if expected file and symbol appear in retrieval results.

    Returns dict with file_hit and symbol_hit booleans.
    """
    file_hit = False
    symbol_hit = False

    # Normalize expected values for matching
    expected_file_normalized = expected_file.replace("\\", "/").lower()
    expected_symbol_parts = expected_symbol.lower().split(".")

    for chunk in results:
        meta = chunk["metadata"]
        chunk_file = meta.get("file_path", "").replace("\\", "/").lower()
        chunk_name = meta.get("name", "").lower()
        chunk_parent = meta.get("parent_class", "").lower()

        # File hit: check if expected file path is a suffix of the chunk's file path
        if expected_file_normalized in chunk_file or chunk_file.endswith(expected_file_normalized):
            file_hit = True

        # Symbol hit: check function/class name match
        for part in expected_symbol_parts:
            if part == chunk_name or part == chunk_parent:
                symbol_hit = True
                break

        # Also check combined "Class.method" patterns
        if len(expected_symbol_parts) == 2:
            if expected_symbol_parts[0] == chunk_parent and expected_symbol_parts[1] == chunk_name:
                symbol_hit = True

    return {"file_hit": file_hit, "symbol_hit": symbol_hit}


def run_evaluation(top_k: int = TOP_K_RESULTS):
    """
    Run the full evaluation comparing vector vs hybrid retrieval.
    """
    golden_set = get_golden_set()

    print("=" * 80)
    print("RETRIEVAL EVALUATION: Vector Search vs. Hybrid (Vector + BM25)")
    print("=" * 80)
    print(f"\nGolden set size: {len(golden_set)} questions")
    print(f"Top-K retrieval: {top_k}")
    print()

    vector_file_hits = 0
    vector_symbol_hits = 0
    hybrid_file_hits = 0
    hybrid_symbol_hits = 0

    # Header
    print(f"{'#':<3} {'Question':<50} {'Vec File':<10} {'Vec Sym':<10} {'Hyb File':<10} {'Hyb Sym':<10}")
    print("-" * 103)

    for i, entry in enumerate(golden_set, 1):
        question = entry["question"]
        expected_file = entry["expected_file"]
        expected_symbol = entry["expected_symbol"]

        # Vector search
        vec_results = vector_search(question, top_k=top_k)
        vec_hits = check_hit(vec_results, expected_file, expected_symbol)

        # Hybrid search
        hyb_results = hybrid_search(question, top_k=top_k)
        hyb_hits = check_hit(hyb_results, expected_file, expected_symbol)

        # Accumulate
        if vec_hits["file_hit"]:
            vector_file_hits += 1
        if vec_hits["symbol_hit"]:
            vector_symbol_hits += 1
        if hyb_hits["file_hit"]:
            hybrid_file_hits += 1
        if hyb_hits["symbol_hit"]:
            hybrid_symbol_hits += 1

        # Row
        vf = "✓" if vec_hits["file_hit"] else "✗"
        vs = "✓" if vec_hits["symbol_hit"] else "✗"
        hf = "✓" if hyb_hits["file_hit"] else "✗"
        hs = "✓" if hyb_hits["symbol_hit"] else "✗"
        print(f"{i:<3} {question[:48]:<50} {vf:<10} {vs:<10} {hf:<10} {hs:<10}")

    # Summary
    total = len(golden_set)
    print("\n" + "=" * 80)
    print("RESULTS SUMMARY")
    print("=" * 80)
    print(f"\n{'Metric':<30} {'Vector Search':<20} {'Hybrid Search':<20}")
    print("-" * 70)
    print(f"{'File Hit Rate':<30} {vector_file_hits}/{total} ({100*vector_file_hits/total:.1f}%){'':<5} {hybrid_file_hits}/{total} ({100*hybrid_file_hits/total:.1f}%)")
    print(f"{'Symbol Hit Rate':<30} {vector_symbol_hits}/{total} ({100*vector_symbol_hits/total:.1f}%){'':<5} {hybrid_symbol_hits}/{total} ({100*hybrid_symbol_hits/total:.1f}%)")

    # Combined score (average of file + symbol hit rates)
    vector_combined = (vector_file_hits + vector_symbol_hits) / (2 * total) * 100
    hybrid_combined = (hybrid_file_hits + hybrid_symbol_hits) / (2 * total) * 100
    print(f"{'Combined Hit Rate':<30} {vector_combined:.1f}%{'':<14} {hybrid_combined:.1f}%")

    print("\n" + "-" * 70)
    if hybrid_combined > vector_combined:
        print("WINNER: Hybrid Search (Vector + BM25)")
        print("Recommendation: Use hybrid_search as the default retrieval method.")
    elif vector_combined > hybrid_combined:
        print("WINNER: Pure Vector Search")
        print("Recommendation: Keep current vector-only search as default.")
    else:
        print("TIE: Both approaches perform equally.")
        print("Recommendation: Use hybrid search for better keyword coverage on ties.")

    return {
        "vector_file_hit_rate": vector_file_hits / total,
        "vector_symbol_hit_rate": vector_symbol_hits / total,
        "hybrid_file_hit_rate": hybrid_file_hits / total,
        "hybrid_symbol_hit_rate": hybrid_symbol_hits / total,
        "vector_combined": vector_combined,
        "hybrid_combined": hybrid_combined,
        "winner": "hybrid" if hybrid_combined >= vector_combined else "vector",
    }


if __name__ == "__main__":
    results = run_evaluation()
