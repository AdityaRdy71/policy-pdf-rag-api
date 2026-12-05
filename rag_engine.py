import os
import io
import uuid
import chromadb
from pypdf import PdfReader
from google import genai
from dotenv import load_dotenv

load_dotenv()

# 1. Initialize Gemini client & local persistent ChromaDB vector store
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
chroma_client = chromadb.PersistentClient(path="./chroma_db")
collection = chroma_client.get_or_create_collection(name="policy_docs")


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    """Splits text into overlapping chunks so sentences aren't cut off mid-thought."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end].strip())
        start += chunk_size - overlap
    return [c for c in chunks if c]


def ingest_pdf(file_bytes: bytes, filename: str) -> dict:
    """Extracts text page-by-page, chunks it, and stores embeddings + page metadata in ChromaDB."""
    reader = PdfReader(io.BytesIO(file_bytes))
    documents, metadatas, ids = [], [], []

    for page_num, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if not text.strip():
            continue

        for chunk in chunk_text(text):
            documents.append(chunk)
            metadatas.append({"filename": filename, "page": page_num})
            ids.append(str(uuid.uuid4()))

    if not documents:
        raise ValueError("No readable text found in PDF (it may be a scanned image).")

    collection.add(documents=documents, metadatas=metadatas, ids=ids)
    return {
        "filename": filename,
        "pages_processed": len(reader.pages),
        "chunks_indexed": len(documents),
    }


def query_policies(question: str, top_k: int = 3) -> dict:
    """Retrieves top-k relevant chunks from ChromaDB and generates a grounded answer with page citations."""
    results = collection.query(query_texts=[question], n_results=top_k)

    if not results["documents"] or not results["documents"][0]:
        return {"answer": "No policy documents uploaded yet.", "sources": []}

    docs = results["documents"][0]
    metas = results["metadatas"][0]

    # Build grounded context block with explicit page tags
    context_blocks = []
    sources = []
    for doc, meta in zip(docs, metas):
        context_blocks.append(f"[{meta['filename']}, Page {meta['page']}]\n{doc}")
        sources.append({
            "filename": meta["filename"],
            "page": meta["page"],
            "snippet": doc[:200] + "..." if len(doc) > 200 else doc,
        })

    context_str = "\n\n---\n\n".join(context_blocks)

    prompt = f"""You are a strict enterprise policy assistant.
Answer the user's question ONLY using the provided policy context below.
If the answer is not in the context, reply: "I cannot find this information in the uploaded policy documents."
Always cite the page number(s) in your answer (e.g., Page 4).

CONTEXT:
{context_str}

QUESTION:
{question}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
    )

    return {"answer": response.text, "sources": sources}