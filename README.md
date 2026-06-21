# 📄 Document Q&A Bot with RAG

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35+-red)
![FAISS](https://img.shields.io/badge/FAISS-Local-green)
![Groq](https://img.shields.io/badge/Groq-LLaMA3-orange)
![License](https://img.shields.io/badge/License-MIT-yellow)

## 🧠 Project Overview

This project demonstrates **Retrieval-Augmented Generation (RAG)** — a powerful technique that enables Large Language Models to answer questions grounded in your private documents.

**The Problem:** Standard LLMs have a knowledge cutoff and cannot access your private documents or real-time data.

**The Solution:** RAG Pipeline combines:
- **Local Embeddings** using Sentence Transformers (all-MiniLM-L6-v2) for fast, private document vectorization
- **FAISS Vector Store** for efficient similarity search (100% local, no cloud dependency)
- **Groq LLaMA 3.1** for ultra-fast answer generation with grounded responses
- **Source Citations** to prevent hallucinations and provide document traceability

**Zero Cloud Indexing:** Your documents are embedded and indexed locally using FAISS—no data leaves your machine during ingestion.

## 🏗️ Architecture

```mermaid
flowchart TD
    A[Upload PDF/DOCX] --> B[Text Extraction]
    B --> C[Text Chunking\n1000 chars, 200 overlap]
    C --> D[Local Embeddings\nall-MiniLM-L6-v2]
    D --> E[(FAISS Index\nLocal Storage)]
    F[User Question] --> G[Query Embedding]
    G --> H[Similarity Search\nFAISS]
    E --> H
    H --> I[Top-K Chunks]
    I --> J[Prompt Assembly]
    F --> J
    J --> K[Groq LLaMA 3\nAnswer Generation]
    K --> L[Grounded Answer + Citations]
```

## ✨ Features

- ✅ **PDF and DOCX Support** – Upload multiple document formats
- ✅ **100% Local Embeddings** – Using sentence-transformers (all-MiniLM-L6-v2)
- ✅ **FAISS Vector Storage** – No cloud needed, fully self-hosted
- ✅ **Groq LLaMA 3.1** – Fast, accurate answer generation
- ✅ **Hallucination Prevention** – Strict grounding prompts ensure answers come from documents
- ✅ **Source Citations** – Answers include filename and page numbers
- ✅ **Duplicate Detection** – Avoids indexing the same document twice
- ✅ **Clean Streamlit UI** – Upload, Manage Index, and Q&A tabs for intuitive interaction

## 🛠️ Tech Stack

| Layer | Technology | Purpose |
|-------|-----------|---------|
| **Embeddings** | Sentence Transformers (all-MiniLM-L6-v2) | Local vector generation without cloud |
| **Vector Store** | FAISS | Fast, efficient similarity search at scale |
| **LLM** | Groq LLaMA 3.1 8B | Ultra-fast answer generation |
| **PDF Parser** | pypdf | Extract text from PDF documents |
| **DOCX Parser** | python-docx | Extract text from Word documents |
| **UI Framework** | Streamlit | Intuitive web interface |
| **Text Splitting** | LangChain Text Splitters | Smart semantic chunking (1000 chars, 200 overlap) |

## 📁 Project Structure

```
document-qa-bot/
├── src/
│   ├── __init__.py           # Package initialization
│   ├── config.py             # Central configuration module
│   ├── main.py               # Streamlit app entry point
│   ├── ingest.py             # Document ingestion pipeline
│   ├── query.py              # RAG query pipeline with Groq
│   └── test_st.py            # Streamlit testing utilities
├── tests/
│   ├── test_ingest.py        # Unit tests for ingestion
│   └── test_query.py         # Unit tests for querying
├── db/
│   ├── chroma.sqlite3        # Vector store metadata
│   ├── faiss.index           # FAISS index (indexed vectors)
│   └── metadata.json         # Document metadata
├── data/                      # Sample documents (git-ignored)
├── logs/                      # Application logs (git-ignored)
├── requirements.txt          # Python dependencies
├── runtime.txt               # Python version specification
├── .gitignore                # Git ignore rules
└── README.md                 # Project documentation
```

## ⚙️ Installation

### Step 1: Clone the Repository
```bash
git clone https://github.com/Kathitavan/Bookxpert-Assignment.git
cd document-qa-bot
```

### Step 2: Create Virtual Environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Step 3: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 4: Set Up Environment Variables
Create a `.env` file in the project root:
```
GROQ_API_KEY=gsk_your_key_here
```

## 🔑 Environment Variables

### Required
- **GROQ_API_KEY**: Your Groq API key for LLaMA 3.1 access
  - Get a **free API key** at https://console.groq.com
  - No credit card required
  - Generous free tier for development

## 🚀 Running the App

```bash
streamlit run src/main.py
```

The app will open at `http://localhost:8501` with three tabs:
1. **Upload & Index** – Add documents to your knowledge base
2. **Manage Index** – View indexed documents and statistics
3. **Q&A Interface** – Ask questions and get grounded answers

## 💬 Example Questions

After indexing your documents, try questions like:

1. **"What is the main topic discussed in the documents?"**
   - Expected: High-level summary with source citations

2. **"What are the key steps in the process?"**
   - Expected: Numbered list with document references

3. **"According to the document, what is the definition of X?"**
   - Expected: Exact definition with source page number

4. **"Summarize the findings and conclusions"**
   - Expected: Concise summary grounded in specific document sections

5. **"What are the recommendations for improvement?"**
   - Expected: List of recommendations with supporting evidence

## 🌐 Deployment

### Deploy to Streamlit Cloud

1. Push your code to GitHub (with `.env` in `.gitignore`):
   ```bash
   git push origin main
   ```

2. Visit https://streamlit.io/cloud

3. Click "New app" and connect your GitHub repository

4. Set environment variable `GROQ_API_KEY` in the Streamlit Cloud dashboard

5. Deploy! Your app will be live at `https://<username>-<app-name>.streamlit.app`

**Note:** Keep your GROQ_API_KEY secure. Never commit it to version control.

## 🔮 Future Enhancements

- 🔐 **Authentication & Multi-user Support** – User accounts with document-level access control
- 📊 **Advanced Analytics** – Track query performance and document usage patterns
- 🗣️ **Multi-language Support** – Translate documents and queries on-the-fly
- 🔄 **Real-time Sync** – Automatically re-index documents when they change
- 🎯 **Fine-tuning** – Custom Groq model fine-tuning with your domain data

## 👨‍💻 Author

**Kathiravan K**

- GitHub: https://github.com/Kathitavan
- Portfolio: https://kathiravan.org
- LinkedIn: https://linkedin.com/in/kathiravan-kumar/

---

**License:** MIT – Feel free to use this project for learning and commercial purposes.
