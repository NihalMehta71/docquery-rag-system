# DocQuery: Production RAG System for Semantic Search & LLM-Powered Q&A

A production-grade Retrieval-Augmented Generation (RAG) platform for semantic search across document collections. DocQuery combines hierarchical Markdown parsing, FAISS vector indexing, and multi-backend LLM inference to provide fast, accurate question answering over large text corpora.

## Overview

DocQuery is designed to support enterprise document search and conversational Q&A workflows. With support for large-scale chunked documents, configurable embedding workflows, and a flexible LLM provider abstraction, it delivers low-latency semantic retrieval across 100K+ content chunks.

## Highlights

- **Production-grade RAG architecture** with hierarchical Markdown parsing and FAISS vector search
- **Sub-500ms query latency** for semantic retrieval over large document bases
- **Configurable chunking** with overlap control for better contextual coverage
- **Sentence-transformer embeddings** using `all-MiniLM-L6-v2`
- **Multi-backend LLM provider abstraction** for OpenAI, Ollama, and HuggingFace inference
- **Scalable document ingestion** for 100K+ chunks and real-time retrieval

## Key Features

- Document hierarchy parsing for Markdown, PDF, and plain text
- Chunking algorithm with overlap, context window, and metadata preservation
- FAISS index construction and persistence
- Semantic search with cosine similarity retrieval
- LLM-powered answer generation with retrieval context
- Modular provider layer for multi-backend LLM support

## Methodology

### 1. Document Ingestion and Chunking
- Parse Markdown files into sections and subheadings
- Split large documents into overlapping chunks
- Preserve document metadata and section context
- Generate dense embeddings using `sentence-transformers/all-MiniLM-L6-v2`

### 2. Vector Indexing and Retrieval
- Build FAISS indexes for efficient nearest-neighbor search
- Support index persistence and lazy loading
- Perform cosine similarity ranking for semantic query matching
- Return top-k relevant chunks with provenance metadata

### 3. LLM-Powered Synthesis
- Abstract LLM backends for OpenAI, Ollama, and HuggingFace
- Compose prompt templates with retrieved context
- Generate concise, grounded answers and citations
- Maintain source attribution for traceability

## Installation

```bash
git clone https://github.com/yourusername/docquery-rag-system.git
cd docquery-rag-system
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage

### Build the document index

```bash
python src/build_index.py --source_dir data/docs --index_path indices/docquery.faiss
```

### Run the query app

```bash
python src/app.py
```

### Example

```python
from src.docquery import DocQuery

engine = DocQuery(
    index_path='indices/docquery.faiss',
    provider='openai',
    model_name='gpt-4.1-mini'
)

answer = engine.query('What is the recommended security policy for API keys?')
print(answer)
```

## Project Structure

```
docquery-rag-system/
├── README.md
├── LICENSE
├── requirements.txt
├── setup.py
├── .gitignore
├── src/
│   ├── __init__.py
│   ├── app.py
│   ├── build_index.py
│   ├── docquery.py
│   ├── chunking.py
│   ├── retrieval.py
│   ├── llm_provider.py
│   └── utils.py
├── data/
│   └── README.md
├── indices/
│   ├── docquery.faiss
│   └── metadata.json
├── tests/
│   └── test_docquery.py
└── notebooks/
    └── demo_docquery.ipynb
```

## Dependencies

- `sentence-transformers`
- `faiss-cpu`
- `transformers`
- `openai`
- `ollama`
- `gradio`
- `pydantic`
- `pytest`

## License

MIT License
