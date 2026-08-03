"""
Embedding and ChromaDB indexing module.

Takes code chunks from the AST chunker, generates embeddings,
and stores them in a ChromaDB collection for semantic retrieval.
"""

import chromadb
from chromadb.config import Settings
from pathlib import Path
from typing import List, Optional

from config import CHROMA_DIR, CHROMA_COLLECTION_NAME
from chunker import CodeChunk


def get_chroma_client() -> chromadb.PersistentClient:
    """Create or connect to a persistent ChromaDB client."""
    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(CHROMA_DIR),
        settings=Settings(anonymized_telemetry=False),
    )
    return client


def get_or_create_collection(client: chromadb.PersistentClient) -> chromadb.Collection:
    """Get or create the codebase chunks collection."""
    collection = client.get_or_create_collection(
        name=CHROMA_COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )
    return collection


def _build_document(chunk: CodeChunk) -> str:
    """
    Build a searchable document string from a chunk.
    Includes metadata context to improve embedding quality.
    """
    parts = []

    # Add context header
    if chunk.chunk_type == "method":
        parts.append(f"# Method: {chunk.parent_class}.{chunk.name}")
    elif chunk.chunk_type == "class":
        parts.append(f"# Class: {chunk.name}")
    elif chunk.chunk_type == "function":
        parts.append(f"# Function: {chunk.name}")
    else:
        parts.append(f"# Module-level code from {Path(chunk.file_path).name}")

    # Add docstring if available
    if chunk.docstring:
        parts.append(f"# Docstring: {chunk.docstring[:200]}")

    # Add the actual code
    parts.append(chunk.content)

    return "\n".join(parts)


def _build_metadata(chunk: CodeChunk) -> dict:
    """Build metadata dict for a chunk to store in ChromaDB."""
    return {
        "file_path": chunk.file_path,
        "chunk_type": chunk.chunk_type,
        "name": chunk.name,
        "start_line": chunk.start_line,
        "end_line": chunk.end_line,
        "parent_class": chunk.parent_class,
        "docstring": chunk.docstring[:500] if chunk.docstring else "",
    }


def index_chunks(chunks: List[CodeChunk], collection: Optional[chromadb.Collection] = None) -> int:
    """
    Index a list of code chunks into ChromaDB.

    Args:
        chunks: List of CodeChunk objects to index.
        collection: Optional existing collection. If None, creates one.

    Returns:
        Number of chunks successfully indexed.
    """
    if not chunks:
        return 0

    if collection is None:
        client = get_chroma_client()
        collection = get_or_create_collection(client)

    # Prepare batch data
    ids = []
    documents = []
    metadatas = []

    for chunk in chunks:
        ids.append(chunk.chunk_id)
        documents.append(_build_document(chunk))
        metadatas.append(_build_metadata(chunk))

    # Upsert in batches (ChromaDB handles embedding generation internally)
    batch_size = 100
    indexed_count = 0

    for i in range(0, len(ids), batch_size):
        batch_ids = ids[i : i + batch_size]
        batch_docs = documents[i : i + batch_size]
        batch_metas = metadatas[i : i + batch_size]

        collection.upsert(
            ids=batch_ids,
            documents=batch_docs,
            metadatas=batch_metas,
        )
        indexed_count += len(batch_ids)

    return indexed_count


def delete_file_chunks(file_path: str, collection: Optional[chromadb.Collection] = None) -> int:
    """
    Remove all chunks for a specific file from the collection.

    Returns:
        Number of chunks removed.
    """
    if collection is None:
        client = get_chroma_client()
        collection = get_or_create_collection(client)

    # Find chunks belonging to this file
    results = collection.get(
        where={"file_path": file_path},
    )

    if results["ids"]:
        collection.delete(ids=results["ids"])
        return len(results["ids"])

    return 0


def clear_collection() -> None:
    """Delete and recreate the entire collection."""
    client = get_chroma_client()
    try:
        client.delete_collection(CHROMA_COLLECTION_NAME)
    except ValueError:
        pass  # Collection doesn't exist
    get_or_create_collection(client)


def get_collection_stats() -> dict:
    """Get stats about the current ChromaDB collection."""
    client = get_chroma_client()
    collection = get_or_create_collection(client)
    return {
        "total_chunks": collection.count(),
        "collection_name": CHROMA_COLLECTION_NAME,
    }
