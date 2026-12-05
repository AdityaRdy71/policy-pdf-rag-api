from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel, Field
from rag_engine import ingest_pdf, query_policies

app = FastAPI(
    title="Policy PDF RAG API",
    description="Upload enterprise/HR/hospital policy PDFs and ask questions with page-level citations.",
    version="1.0.0",
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, example="What is the leave carry-forward policy?")
    top_k: int = Field(default=3, ge=1, le=10)


class SourceChunk(BaseModel):
    filename: str
    page: int
    snippet: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceChunk]


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/upload")
async def upload_policy(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")
    try:
        file_bytes = await file.read()
        return ingest_pdf(file_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.post("/ask", response_model=AskResponse)
def ask_question(payload: AskRequest):
    return query_policies(payload.question, top_k=payload.top_k)