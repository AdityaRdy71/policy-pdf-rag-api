# Policy PDF RAG API

A lightweight Retrieval-Augmented Generation (RAG) REST API built with **FastAPI**, **ChromaDB**, **pypdf**, and **Google Gemini (`gemini-3.5-flash-lite`)**. Upload enterprise, HR, or institutional policy PDFs and query them with grounded answers and exact page-level citations.

## Architecture

1. **Extract:** Parses uploaded PDFs page-by-page using `pypdf`.
2. **Chunk:** Splits text into overlapping 800-character chunks (150-character overlap) to preserve context across sentence boundaries.
3. **Embed & Store:** Indexes chunks with `filename` and `page` metadata in a local persistent **ChromaDB** vector store.
4. **Retrieve & Generate:** Fetches the top-k most relevant chunks and prompts **Gemini** to answer strictly from the retrieved context with page citations.

## API Endpoints

- `GET /health` — Service health check.
- `POST /upload` — Upload a PDF file for chunking and vector indexing.
- `POST /ask` — Ask a natural-language question and receive a grounded answer with source snippets and page numbers.

## Quick Start

```bash
git clone [https://github.com/AdityaRdy71/policy-pdf-rag-api.git](https://github.com/AdityaRdy71/policy-pdf-rag-api.git)
cd policy-pdf-rag-api
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```
