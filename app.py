"""
Streamlit UI for the Codebase Q&A application.

Provides:
- Repository indexing controls
- Chat interface for asking questions
- Conversation history management
- Monitoring dashboard with analytics
"""

import streamlit as st
import hashlib
import pandas as pd
from pathlib import Path
from typing import List

from config import ANTHROPIC_API_KEY, SUPPORTED_EXTENSIONS
from chunker import chunk_file, chunk_directory
from indexer import (
    index_chunks,
    clear_collection,
    get_collection_stats,
    get_chroma_client,
    get_or_create_collection,
)
from db import (
    init_db,
    add_repo,
    get_all_repos,
    get_repo,
    remove_repo,
    add_indexed_file,
    get_file_hash,
    create_conversation,
    get_conversations,
    add_message,
    get_messages,
    update_conversation_title,
    delete_conversation,
    add_feedback,
    get_feedback_for_message,
    get_queries_over_time,
    get_feedback_breakdown,
    get_queries_per_repo,
    get_chunks_per_repo,
    get_conversation_lengths,
)
from retriever import ask_question


# --- Page Configuration ---
st.set_page_config(
    page_title="Codebase Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)


# --- Session State Initialization ---
if "current_repo" not in st.session_state:
    st.session_state.current_repo = None
if "current_conversation_id" not in st.session_state:
    st.session_state.current_conversation_id = None
if "messages" not in st.session_state:
    st.session_state.messages = []
if "indexing_in_progress" not in st.session_state:
    st.session_state.indexing_in_progress = False


# --- Helper Functions ---


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA256 hash of a file's contents."""
    content = file_path.read_bytes()
    return hashlib.sha256(content).hexdigest()[:16]


def index_repository(repo_path: str) -> dict:
    """
    Index a repository: chunk files, store embeddings, update metadata.
    Returns stats about the indexing operation.
    """
    path = Path(repo_path)
    if not path.exists() or not path.is_dir():
        return {"error": f"Path does not exist or is not a directory: {repo_path}"}

    # Get existing repo info to detect changes
    existing_repo = get_repo(repo_path)
    repo_id = existing_repo["id"] if existing_repo else None

    # Find all supported files
    files = [f for f in path.rglob("*") if f.suffix in SUPPORTED_EXTENSIONS and f.is_file()]

    total_chunks = 0
    files_indexed = 0
    files_skipped = 0

    client = get_chroma_client()
    collection = get_or_create_collection(client)

    for file_path in files:
        file_hash = compute_file_hash(file_path)

        # Skip files that haven't changed (if repo was previously indexed)
        if repo_id:
            stored_hash = get_file_hash(repo_id, str(file_path))
            if stored_hash == file_hash:
                files_skipped += 1
                continue

        # Chunk and index the file
        chunks = chunk_file(file_path)
        if chunks:
            indexed = index_chunks(chunks, collection)
            total_chunks += indexed
            files_indexed += 1

    # Update metadata DB
    repo_id = add_repo(repo_path, len(files), total_chunks)

    # Track individual files
    for file_path in files:
        file_hash = compute_file_hash(file_path)
        chunks = chunk_file(file_path)
        add_indexed_file(repo_id, str(file_path), file_hash, len(chunks))

    return {
        "repo_id": repo_id,
        "total_files": len(files),
        "files_indexed": files_indexed,
        "files_skipped": files_skipped,
        "total_chunks": total_chunks,
    }


# --- Sidebar ---

with st.sidebar:
    st.title("Codebase Q&A")
    st.caption("Ask questions about your Python codebase")

    st.divider()

    # --- API Key Status ---
    if ANTHROPIC_API_KEY:
        st.success("Claude API key configured", icon="✅")
    else:
        st.warning("Set ANTHROPIC_API_KEY env variable", icon="⚠️")
        api_key_input = st.text_input("Or enter API key:", type="password")
        if api_key_input:
            import os
            os.environ["ANTHROPIC_API_KEY"] = api_key_input
            st.rerun()

    st.divider()

    # --- Repository Indexing ---
    st.subheader("Index a Repository")
    repo_path_input = st.text_input(
        "Repository path:",
        placeholder="/path/to/your/project",
    )

    if st.button("Index Repository", type="primary", disabled=st.session_state.indexing_in_progress):
        if repo_path_input:
            st.session_state.indexing_in_progress = True
            with st.spinner("Indexing repository..."):
                result = index_repository(repo_path_input)
                if "error" in result:
                    st.error(result["error"])
                else:
                    st.success(
                        f"Indexed {result['files_indexed']} files "
                        f"({result['total_chunks']} chunks). "
                        f"Skipped {result['files_skipped']} unchanged files."
                    )
                    st.session_state.current_repo = repo_path_input
            st.session_state.indexing_in_progress = False
        else:
            st.warning("Please enter a repository path.")

    st.divider()

    # --- Indexed Repos ---
    st.subheader("Indexed Repositories")
    repos = get_all_repos()

    if repos:
        for repo in repos:
            col1, col2 = st.columns([3, 1])
            with col1:
                repo_name = Path(repo["repo_path"]).name
                if st.button(
                    f"📁 {repo_name}",
                    key=f"repo_{repo['id']}",
                    use_container_width=True,
                ):
                    st.session_state.current_repo = repo["repo_path"]
                    st.session_state.current_conversation_id = None
                    st.session_state.messages = []
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_repo_{repo['id']}"):
                    remove_repo(repo["repo_path"])
                    clear_collection()
                    if st.session_state.current_repo == repo["repo_path"]:
                        st.session_state.current_repo = None
                    st.rerun()
    else:
        st.info("No repositories indexed yet.")

    st.divider()

    # --- Collection Stats ---
    stats = get_collection_stats()
    st.caption(f"Total indexed chunks: {stats['total_chunks']}")

    # --- Conversations ---
    if st.session_state.current_repo:
        st.divider()
        st.subheader("Conversations")

        repo_info = get_repo(st.session_state.current_repo)
        if repo_info:
            if st.button("+ New Conversation", use_container_width=True):
                conv_id = create_conversation(repo_info["id"])
                st.session_state.current_conversation_id = conv_id
                st.session_state.messages = []
                st.rerun()

            conversations = get_conversations(repo_info["id"])
            for conv in conversations:
                col1, col2 = st.columns([3, 1])
                with col1:
                    if st.button(
                        f"💬 {conv['title'][:30]}",
                        key=f"conv_{conv['id']}",
                        use_container_width=True,
                    ):
                        st.session_state.current_conversation_id = conv["id"]
                        st.session_state.messages = get_messages(conv["id"])
                        st.rerun()
                with col2:
                    if st.button("🗑️", key=f"del_conv_{conv['id']}"):
                        delete_conversation(conv["id"])
                        if st.session_state.current_conversation_id == conv["id"]:
                            st.session_state.current_conversation_id = None
                            st.session_state.messages = []
                        st.rerun()


# --- Main Content with Tabs ---

tab_chat, tab_dashboard = st.tabs(["💬 Chat", "📊 Dashboard"])


# === CHAT TAB ===
with tab_chat:
    if not st.session_state.current_repo:
        st.markdown(
            """
        ## Welcome to Codebase Q&A

        This tool lets you ask natural language questions about Python codebases.

        **How it works:**
        1. **Index** a repository using the sidebar (enter the path to a Python project)
        2. **Ask questions** about the code in the chat interface
        3. The system uses AST-based chunking to understand your code structure,
           then retrieves relevant snippets to answer your questions via Claude.

        **Get started:** Enter a repository path in the sidebar and click "Index Repository".
        """
        )

    else:
        repo_name = Path(st.session_state.current_repo).name
        st.header(f"Q&A: {repo_name}")

        # Ensure conversation exists
        if st.session_state.current_conversation_id is None:
            repo_info = get_repo(st.session_state.current_repo)
            if repo_info:
                conv_id = create_conversation(repo_info["id"])
                st.session_state.current_conversation_id = conv_id
                st.session_state.messages = []

        # Display chat messages
        for idx, msg in enumerate(st.session_state.messages):
            role = msg["role"] if isinstance(msg, dict) else msg.role
            content = msg["content"] if isinstance(msg, dict) else msg.content
            with st.chat_message(role):
                st.markdown(content)

                # Show context chunks and feedback buttons for assistant messages
                if role == "assistant" and isinstance(msg, dict):
                    if msg.get("context_chunks"):
                        with st.expander("📚 Retrieved code context"):
                            for chunk_meta in msg["context_chunks"]:
                                if isinstance(chunk_meta, dict):
                                    st.caption(
                                        f"`{chunk_meta.get('chunk_type', '')}` "
                                        f"**{chunk_meta.get('name', '')}** "
                                        f"in `{chunk_meta.get('file_path', '')}`"
                                    )

                    # Feedback buttons
                    msg_id = msg.get("id")
                    if msg_id:
                        existing_feedback = get_feedback_for_message(msg_id)
                        if existing_feedback:
                            if existing_feedback["rating"] == 1:
                                st.caption("✅ You rated this helpful")
                            else:
                                st.caption("❌ You rated this unhelpful")
                        else:
                            col_up, col_down, col_spacer = st.columns([1, 1, 8])
                            with col_up:
                                if st.button("👍", key=f"up_{msg_id}_{idx}"):
                                    add_feedback(
                                        msg_id,
                                        st.session_state.current_conversation_id,
                                        1,
                                    )
                                    st.rerun()
                            with col_down:
                                if st.button("👎", key=f"down_{msg_id}_{idx}"):
                                    add_feedback(
                                        msg_id,
                                        st.session_state.current_conversation_id,
                                        -1,
                                    )
                                    st.rerun()

        # Chat input
        if prompt := st.chat_input("Ask a question about the codebase..."):
            # Add user message to display
            st.session_state.messages.append({"role": "user", "content": prompt})
            with st.chat_message("user"):
                st.markdown(prompt)

            # Save user message to DB
            if st.session_state.current_conversation_id:
                add_message(st.session_state.current_conversation_id, "user", prompt)

            # Build conversation history for context
            history = [
                {"role": m["role"], "content": m["content"]}
                for m in st.session_state.messages[:-1]
                if isinstance(m, dict)
            ]

            # Get answer
            with st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    result = ask_question(prompt, conversation_history=history)

                st.markdown(result["answer"])

                if result["context_chunks"]:
                    with st.expander("📚 Retrieved code context"):
                        for chunk_meta in result["context_chunks"]:
                            st.caption(
                                f"`{chunk_meta.get('chunk_type', '')}` "
                                f"**{chunk_meta.get('name', '')}** "
                                f"in `{chunk_meta.get('file_path', '')}`"
                            )

            # Save assistant message to DB and get its ID
            assistant_msg_id = None
            if st.session_state.current_conversation_id:
                assistant_msg_id = add_message(
                    st.session_state.current_conversation_id,
                    "assistant",
                    result["answer"],
                    result["context_chunks"],
                )

            # Add to session state with the DB id for feedback tracking
            assistant_msg = {
                "role": "assistant",
                "content": result["answer"],
                "context_chunks": result["context_chunks"],
                "id": assistant_msg_id,
            }
            st.session_state.messages.append(assistant_msg)

            # Auto-title the conversation based on first question
            if st.session_state.current_conversation_id and len(st.session_state.messages) == 2:
                title = prompt[:50] + ("..." if len(prompt) > 50 else "")
                update_conversation_title(
                    st.session_state.current_conversation_id, title
                )

            st.rerun()


# === DASHBOARD TAB ===
with tab_dashboard:
    st.header("📊 Monitoring Dashboard")
    st.caption("Analytics and usage metrics for the Codebase Q&A system")

    st.divider()

    # --- Row 1: Queries over time + Feedback breakdown ---
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Queries Over Time")
        queries_data = get_queries_over_time()
        if queries_data:
            df_queries = pd.DataFrame(queries_data)
            df_queries["date"] = pd.to_datetime(df_queries["date"])
            df_queries = df_queries.set_index("date")
            st.line_chart(df_queries["count"])
        else:
            st.info("No queries recorded yet. Start asking questions to see data here.")

    with col2:
        st.subheader("Feedback Breakdown")
        feedback_data = get_feedback_breakdown()
        total_feedback = feedback_data["thumbs_up"] + feedback_data["thumbs_down"]
        if total_feedback > 0:
            df_feedback = pd.DataFrame({
                "Rating": ["👍 Helpful", "👎 Unhelpful"],
                "Count": [feedback_data["thumbs_up"], feedback_data["thumbs_down"]],
            })
            st.bar_chart(df_feedback.set_index("Rating"))

            # Show percentage
            pct_positive = (feedback_data["thumbs_up"] / total_feedback) * 100
            st.metric("Positive Feedback Rate", f"{pct_positive:.0f}%")
        else:
            st.info("No feedback submitted yet. Use 👍/👎 buttons in chat to rate answers.")

    st.divider()

    # --- Row 2: Most active repos + Chunks per repo ---
    col3, col4 = st.columns(2)

    with col3:
        st.subheader("Most Active Repositories")
        repo_queries = get_queries_per_repo()
        if repo_queries:
            df_repos = pd.DataFrame(repo_queries)
            # Shorten repo paths to just folder names for display
            df_repos["repo_name"] = df_repos["repo_path"].apply(lambda p: Path(p).name)
            chart_data = df_repos.set_index("repo_name")["query_count"]
            st.bar_chart(chart_data)
        else:
            st.info("No query data per repository yet.")

    with col4:
        st.subheader("Indexed Chunks per Repository")
        chunks_data = get_chunks_per_repo()
        if chunks_data:
            df_chunks = pd.DataFrame(chunks_data)
            df_chunks["repo_name"] = df_chunks["repo_path"].apply(lambda p: Path(p).name)
            chart_data = df_chunks.set_index("repo_name")["total_chunks"]
            st.bar_chart(chart_data)
        else:
            st.info("No repositories indexed yet.")

    st.divider()

    # --- Row 3: Conversation length distribution ---
    st.subheader("Conversation Length Distribution")
    conv_lengths = get_conversation_lengths()
    if conv_lengths:
        df_conv = pd.DataFrame({"messages_per_conversation": conv_lengths})
        st.bar_chart(df_conv["messages_per_conversation"].value_counts().sort_index())
        st.caption("X-axis: number of messages in a conversation. Y-axis: how many conversations have that length.")

        # Summary stats
        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.metric("Total Conversations", len(conv_lengths))
        with col_b:
            st.metric("Avg Messages/Conversation", f"{sum(conv_lengths)/len(conv_lengths):.1f}")
        with col_c:
            st.metric("Longest Conversation", f"{max(conv_lengths)} messages")
    else:
        st.info("No conversations recorded yet.")
