"""Document ingestion and FAISS-based vector indexing."""

import json
import hashlib
from pathlib import Path

import faiss
import numpy as np
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from tqdm import tqdm

from src.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    DATA_DIR,
    DB_PATH,
    FAISS_INDEX_PATH,
    METADATA_PATH,
    EMBEDDING_MODEL,
    SUPPORTED_EXTENSIONS,
)

class LocalEmbeddingFunction:
    """Local embedding function using sentence-transformers."""

    def __init__(self):
        """Initialize the sentence-transformer model."""
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def encode(self, texts: list[str]) -> np.ndarray:
        """Generate local embeddings for the input text batch."""
        return self.model.encode(texts, show_progress_bar=False).astype("float32")


def extract_pdf(file_path: Path) -> list[dict]:
    """Extract text from a PDF file using pypdf."""
    pages: list[dict] = []
    try:
        reader = PdfReader(str(file_path))
        filename = file_path.name
        for page_num, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            if len(text.strip()) < 20:
                continue
            pages.append(
                {
                    "text": text,
                    "metadata": {
                        "source": filename,
                        "page": page_num,
                        "file_type": "pdf",
                    },
                }
            )
    except Exception as exc:
        raise RuntimeError(f"Failed to extract PDF '{file_path.name}': {exc}") from exc
    return pages


def extract_docx(file_path: Path) -> list[dict]:
    """Extract text from a DOCX file using python-docx."""
    try:
        from docx import Document

        doc = Document(str(file_path))
        parts: list[str] = []

        for paragraph in doc.paragraphs:
            if paragraph.text.strip():
                parts.append(paragraph.text.strip())

        for table in doc.tables:
            for row in table.rows:
                for cell in row.cells:
                    if cell.text.strip():
                        parts.append(cell.text.strip())

        full_text = "\n".join(parts)
        if len(full_text.strip()) < 20:
            return []

        return [
            {
                "text": full_text,
                "metadata": {
                    "source": file_path.name,
                    "page": 1,
                    "file_type": "docx",
                },
            }
        ]
    except Exception as exc:
        raise RuntimeError(f"Failed to extract DOCX '{file_path.name}': {exc}") from exc


def chunk_documents(pages: list[dict]) -> list[dict]:
    """Split extracted pages into smaller chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks: list[dict] = []
    for page in pages:
        text = page.get("text", "")
        metadata = page.get("metadata", {})
        if not text.strip():
            continue
        for chunk_text in splitter.split_text(text):
            if len(chunk_text.strip()) < 20:
                continue
            chunks.append({"text": chunk_text, "metadata": dict(metadata)})
    return chunks


def compute_file_hash(file_path: Path) -> str:
    """Compute SHA-256 hash of file bytes for deduplication."""
    try:
        file_bytes = file_path.read_bytes()
        return hashlib.sha256(file_bytes).hexdigest()
    except Exception as exc:
        raise RuntimeError(f"Failed to hash file '{file_path.name}': {exc}") from exc


def get_db_chunk_count() -> int:
    """Read metadata.json and return the number of chunks."""
    try:
        if not METADATA_PATH.exists():
            return 0
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        return len(metadata)
    except Exception:
        return 0


def ingest_directory(data_dir: Path, files_to_ingest: list[Path]) -> dict:
    """Index selected files into FAISS using local embeddings."""
    files_processed = 0
    chunks_added = 0
    duplicates_skipped = 0

    try:
        # Load existing index and metadata
        if FAISS_INDEX_PATH.exists() and METADATA_PATH.exists():
            index = faiss.read_index(str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                all_metadata = json.load(f)
        else:
            index = None
            all_metadata = []

        # Get existing hashes
        existing_hashes = {m["file_hash"] for m in all_metadata if "file_hash" in m}

        # Initialize embedder
        embedder = LocalEmbeddingFunction()

        for file_path in tqdm(files_to_ingest, desc="Indexing"):
            try:
                suffix = file_path.suffix.lower()
                if suffix not in SUPPORTED_EXTENSIONS:
                    continue

                file_hash = compute_file_hash(file_path)
                if file_hash in existing_hashes:
                    duplicates_skipped += 1
                    continue

                # Extract
                if suffix == ".pdf":
                    pages = extract_pdf(file_path)
                elif suffix == ".docx":
                    pages = extract_docx(file_path)
                else:
                    continue

                if not pages:
                    continue

                # Chunk
                chunks = chunk_documents(pages)
                if not chunks:
                    continue

                # Embed
                texts = [c["text"] for c in chunks]
                embeddings = embedder.encode(texts)

                # Initialize index if first time
                if index is None:
                    dimension = embeddings.shape[1]
                    index = faiss.IndexFlatL2(dimension)

                # Add to index
                index.add(embeddings)

                # Save metadata
                for c in chunks:
                    meta = dict(c["metadata"])
                    meta["text"] = c["text"]
                    meta["file_hash"] = file_hash
                    all_metadata.append(meta)

                existing_hashes.add(file_hash)
                files_processed += 1
                chunks_added += len(chunks)

            except Exception:
                continue

        # Persist index and metadata
        if index is not None:
            faiss.write_index(index, str(FAISS_INDEX_PATH))
            with open(METADATA_PATH, "w", encoding="utf-8") as f:
                json.dump(all_metadata, f, ensure_ascii=False, indent=2)

        return {
            "files_processed": files_processed,
            "chunks_added": chunks_added,
            "duplicates_skipped": duplicates_skipped,
        }
    except Exception as exc:
        raise RuntimeError(f"Ingestion failed: {exc}") from exc


def save_uploaded_files(uploaded_files) -> list[Path]:
    """Save Streamlit files to DATA_DIR."""
    paths = []
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for uploaded_file in uploaded_files:
        try:
            dest = DATA_DIR / uploaded_file.name
            dest.write_bytes(uploaded_file.getbuffer())
            paths.append(dest)
        except Exception as exc:
            raise RuntimeError(f"Error saving {uploaded_file.name}: {exc}") from exc
    return paths


def list_data_documents() -> list[Path]:
    """List supported files in DATA_DIR."""
    if not DATA_DIR.exists():
        return []
    return sorted(
        [
            f
            for f in DATA_DIR.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
        ],
        key=lambda x: x.name.lower(),
    )
