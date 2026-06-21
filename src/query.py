"""Document retrieval and grounded answer generation using FAISS and Groq."""

import os
import json
import faiss
import numpy as np
from groq import Groq
from src.config import (
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_MODEL,
    GENERATION_MODEL,
)
from src.ingest import LocalEmbeddingFunction, get_db_chunk_count


def embed_query(query: str) -> np.ndarray:
    """Generate search query embedding using local model."""
    embedder = LocalEmbeddingFunction()
    return embedder.encode([query])


def generate_answer(question: str, context: str) -> str:
    """Generate answer using Groq (Llama 3.1) grounded in context."""
    from groq import Groq
    import os
    from dotenv import load_dotenv
    load_dotenv()
    
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return "I cannot answer as the GROQ_API_KEY is missing from .env."

    client = Groq(api_key=api_key)
    
    prompt = f"""You are a document Q&A assistant.
Answer using ONLY the context below.
If answer not found say: I cannot find the answer in the provided documents.
Always cite source filename and page number.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    try:
        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1024
        )
        return response.choices[0].message.content.strip()
    except Exception as exc:
        return f"Error generating answer with Groq: {exc}"


def query_documents(question: str, top_k: int) -> dict:
    """Execute RAG pipeline: Retrieve using FAISS -> Generate using Groq."""
    try:
        if get_db_chunk_count() == 0:
            return {
                "answer": "Knowledge base is empty. Please index documents first.",
                "citations": [],
                "retrieved_context": [],
                "confidence": 0.0,
            }

        # Load FAISS index and metadata
        if not FAISS_INDEX_PATH.exists() or not METADATA_PATH.exists():
             raise FileNotFoundError("FAISS index or metadata missing.")

        index = faiss.read_index(str(FAISS_INDEX_PATH))
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            all_metadata = json.load(f)

        # Retrieve
        query_vector = embed_query(question)
        distances, indices = index.search(query_vector, min(top_k, len(all_metadata)))

        retrieved_context = []
        context_parts = []
        citations = []

        # Flatten results
        for idx_rank, idx_data in enumerate(indices[0]):
            if idx_data == -1: continue
            
            meta = all_metadata[idx_data]
            dist = distances[0][idx_rank]
            
            # For IndexFlatL2, distance is L2 distance. Lower is better.
            similarity = round(1 / (1 + dist), 4) 
            
            source = meta.get("source", "unknown")
            page = meta.get("page", "?")
            text = meta.get("text", "")

            chunk_info = {
                "rank": idx_rank + 1,
                "text": text,
                "source": source,
                "page": page,
                "similarity": similarity,
            }
            retrieved_context.append(chunk_info)

            # Build context string for LLM
            context_parts.append(f"[Source: {source}, Page: {page}]\n{text}")

            # Collect unique citations
            cit = f"{source} (page {page})"
            if cit not in citations:
                citations.append(cit)

        # Generate answer using Groq
        context_str = "\n\n---\n\n".join(context_parts)
        answer = generate_answer(question, context_str)

        # Confidence (avg similarity)
        confidence = (
            round(sum(c["similarity"] for c in retrieved_context) / len(retrieved_context), 4)
            if retrieved_context
            else 0.0
        )

        return {
            "answer": answer,
            "citations": citations,
            "retrieved_context": retrieved_context,
            "confidence": confidence,
        }

    except Exception as exc:
        raise RuntimeError(f"Query pipeline error: {exc}") from exc
