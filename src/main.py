"""Streamlit UI for the Local RAG Document Q&A Bot."""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from src.config import DATA_DIR, TOP_K
from src.ingest import (
    get_db_chunk_count,
    ingest_directory,
    list_data_documents,
    save_uploaded_files,
)
from src.query import query_documents

# Page Config
st.set_page_config(page_title="Local RAG Bot", layout="wide")

# Sidebar
with st.sidebar:
    st.title("Document Q&A Bot")
    st.divider()

    db_count = get_db_chunk_count()
    st.metric("DB Status", f"{db_count} chunks indexed")

    groq_api_key = os.getenv("GROQ_API_KEY")

    if groq_api_key:
        st.write("API Key Status: ✅ Active (Groq)")
    else:
        st.write("API Key Status: ❌ Missing (Groq)")
        st.caption("Add GROQ_API_KEY to your `.env` for answer generation.")

    st.divider()
    top_k = st.slider("Top-K context results", 1, 10, TOP_K)
    st.caption("How many chunks to retrieve for context.")

# Main UI Tabs
tab_upload, tab_index, tab_ask = st.tabs(["📁 Upload", "⚙️ Index", "💬 Ask"])

with tab_upload:
    st.header("Upload Documents")
    st.caption(f"Documents are saved to `{DATA_DIR}`")

    uploaded_files = st.file_uploader(
        "Upload PDF or DOCX files",
        type=["pdf", "docx"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        try:
            saved = save_uploaded_files(uploaded_files)
            names = ", ".join([p.name for p in saved])
            st.success(f"Saved {len(saved)} file(s): {names}")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    st.subheader("Document Library")
    library = list_data_documents()
    if library:
        for doc in library:
            st.write(f"📄 {doc.name}")
    else:
        st.info("The library is currently empty.")

with tab_index:
    st.header("Build Knowledge Base")
    st.caption("Indexing uses a local embedding model (**all-MiniLM-L6-v2**).")

    ready_files = list_data_documents()
    if not ready_files:
        st.warning("No documents in library to index. Upload files first.")
    else:
        st.write(f"**{len(ready_files)}** files ready for indexing.")
        
        if st.button("Build Knowledge Base"):
            # Check if it's the first time
            if db_count == 0:
                st.info("Downloading local embedding model (~90MB) for the first time... please wait.")
            
            with st.spinner("Indexing documents (Local model)..."):
                try:
                    stats = ingest_directory(DATA_DIR, ready_files)
                    st.success(
                        f"Indexing complete! Added {stats['chunks_added']} new segments from {stats['files_processed']} file(s)."
                    )
                    if stats["duplicates_skipped"] > 0:
                        st.info(f"Skipped {stats['duplicates_skipped']} duplicate/already-indexed file(s).")
                    st.rerun()
                except Exception as exc:
                    st.error(f"Inference/Ingestion error: {exc}")

with tab_ask:
    st.header("Ask a Question")

    if db_count == 0:
        st.warning("The knowledge base is empty. Please index your documents first.")
    else:
        question = st.text_input("Search your documents", placeholder="e.g., What are the key points in the proposal?")

        if st.button("Get Answer"):
            if not question.strip():
                st.warning("Please enter a question.")
            elif not os.getenv("GROQ_API_KEY"):
                st.error("GROQ_API_KEY missing in .env file.")
            else:
                with st.spinner("Searching and generating answer..."):
                    try:
                        result = query_documents(question.strip(), top_k)
                        
                        # Answer
                        st.subheader("Synthesized Answer")
                        st.info(result["answer"])

                        # Citations
                        if result["citations"]:
                            st.write("**Citations:**")
                            for cit in result["citations"]:
                                st.caption(f"📄 {cit}")

                        # Chunks
                        with st.expander("Retrieved Context Chunks"):
                            for chunk in result["retrieved_context"]:
                                st.markdown(f"**Chunk #{chunk['rank']}** (Similarity: {chunk['similarity']})")
                                st.caption(f"Source: {chunk['source']} | Page: {chunk['page']}")
                                st.write(chunk["text"])
                                st.divider()
                                
                        st.caption(f"Average Similarity Confidence: {result['confidence']:.4f}")

                    except Exception as exc:
                        st.error(f"Query processing failed: {exc}")
