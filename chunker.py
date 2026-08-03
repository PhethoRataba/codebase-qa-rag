"""
AST-based code chunker for Python source files.

Parses Python files into semantic chunks: module-level code, functions,
classes, and methods. Each chunk retains metadata about its origin.
"""

import ast
import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import List

from config import MIN_CHUNK_LINES, MAX_CHUNK_LINES, SUPPORTED_EXTENSIONS


@dataclass
class CodeChunk:
    """Represents a semantically meaningful piece of code."""

    content: str
    file_path: str
    chunk_type: str  # "function", "class", "method", "module"
    name: str
    start_line: int
    end_line: int
    parent_class: str = ""
    docstring: str = ""
    chunk_id: str = field(default="", init=False)

    def __post_init__(self):
        # Deterministic ID based on file path + content hash
        raw = f"{self.file_path}::{self.chunk_type}::{self.name}::{self.start_line}"
        self.chunk_id = hashlib.sha256(raw.encode()).hexdigest()[:16]


def _get_source_segment(source_lines: List[str], node: ast.AST) -> str:
    """Extract the source code for a given AST node."""
    start = node.lineno - 1
    end = node.end_lineno
    return "\n".join(source_lines[start:end])


def _get_docstring(node: ast.AST) -> str:
    """Extract docstring from a function or class node."""
    try:
        return ast.get_docstring(node) or ""
    except TypeError:
        return ""


def chunk_file(file_path: Path) -> List[CodeChunk]:
    """
    Parse a Python file into semantic code chunks using AST.

    Returns a list of CodeChunk objects, one per top-level function,
    class, or method. Module-level code (imports, constants, assignments)
    is grouped into a single "module" chunk.
    """
    if file_path.suffix not in SUPPORTED_EXTENSIONS:
        return []

    try:
        source = file_path.read_text(encoding="utf-8", errors="replace")
    except (OSError, IOError):
        return []

    try:
        tree = ast.parse(source)
    except SyntaxError:
        # If the file can't be parsed, treat entire file as one chunk
        lines = source.splitlines()
        if len(lines) < MIN_CHUNK_LINES:
            return []
        return [
            CodeChunk(
                content=source,
                file_path=str(file_path),
                chunk_type="module",
                name=file_path.stem,
                start_line=1,
                end_line=len(lines),
            )
        ]

    source_lines = source.splitlines()
    chunks: List[CodeChunk] = []
    module_lines_used: set = set()

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            content = _get_source_segment(source_lines, node)
            if len(content.splitlines()) >= MIN_CHUNK_LINES:
                chunks.append(
                    CodeChunk(
                        content=content,
                        file_path=str(file_path),
                        chunk_type="function",
                        name=node.name,
                        start_line=node.lineno,
                        end_line=node.end_lineno,
                        docstring=_get_docstring(node),
                    )
                )
                for i in range(node.lineno - 1, node.end_lineno):
                    module_lines_used.add(i)

        elif isinstance(node, ast.ClassDef):
            # Add the whole class as one chunk
            class_content = _get_source_segment(source_lines, node)
            if len(class_content.splitlines()) >= MIN_CHUNK_LINES:
                chunks.append(
                    CodeChunk(
                        content=class_content,
                        file_path=str(file_path),
                        chunk_type="class",
                        name=node.name,
                        start_line=node.lineno,
                        end_line=node.end_lineno,
                        docstring=_get_docstring(node),
                    )
                )

            # Also add individual methods as separate chunks
            for item in ast.iter_child_nodes(node):
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    method_content = _get_source_segment(source_lines, item)
                    if len(method_content.splitlines()) >= MIN_CHUNK_LINES:
                        chunks.append(
                            CodeChunk(
                                content=method_content,
                                file_path=str(file_path),
                                chunk_type="method",
                                name=item.name,
                                start_line=item.lineno,
                                end_line=item.end_lineno,
                                parent_class=node.name,
                                docstring=_get_docstring(item),
                            )
                        )

            for i in range(node.lineno - 1, node.end_lineno):
                module_lines_used.add(i)

    # Collect remaining module-level code (imports, constants, etc.)
    module_lines = []
    for i, line in enumerate(source_lines):
        if i not in module_lines_used:
            module_lines.append(line)

    module_content = "\n".join(module_lines).strip()
    if module_content and len(module_content.splitlines()) >= MIN_CHUNK_LINES:
        chunks.append(
            CodeChunk(
                content=module_content,
                file_path=str(file_path),
                chunk_type="module",
                name=f"{file_path.stem}_module",
                start_line=1,
                end_line=len(source_lines),
            )
        )

    return chunks


def chunk_directory(directory: Path) -> List[CodeChunk]:
    """
    Recursively parse all Python files in a directory into code chunks.
    """
    all_chunks: List[CodeChunk] = []
    for file_path in directory.rglob("*"):
        if file_path.suffix in SUPPORTED_EXTENSIONS and file_path.is_file():
            all_chunks.extend(chunk_file(file_path))
    return all_chunks
