"""FastAPI app — API REST para o sistema RAG."""

import logging
from typing import Any

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from config import settings
from knowledge_base import KnowledgeBase

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("rag-system")

app = FastAPI(
    title="RAG System",
    description="Sistema de Retrieval-Augmented Generation para documentos PDF",
    version="1.0.0",
)

kb = KnowledgeBase()


# --- Schemas ---

class QueryRequest(BaseModel):
    question: str
    k: int = Field(default=settings.TOP_K, ge=1, le=20)


class QueryResponse(BaseModel):
    answer: str
    sources: list[dict[str, Any]]
    tokens_input: int
    tokens_output: int
    estimated_savings_pct: str


class DocumentResponse(BaseModel):
    document_id: str
    chunks_created: int
    tokens_used: int


class DocumentListItem(BaseModel):
    document_id: str
    filename: str
    chunks: int


# --- Endpoints ---

@app.post("/documents", response_model=DocumentResponse, status_code=201)
async def upload_document(file: UploadFile = File(...)) -> DocumentResponse:
    """Recebe um PDF, extrai texto, faz chunking e indexa no ChromaDB."""
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Apenas arquivos PDF são aceitos")

    try:
        pdf_bytes = await file.read()
    except Exception:
        raise HTTPException(status_code=400, detail="Erro ao ler o arquivo")

    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Arquivo vazio")

    try:
        result = kb.ingest_pdf(file.filename, pdf_bytes)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.exception("Erro na ingestão do documento")
        raise HTTPException(status_code=500, detail=f"Erro interno: {e}")

    return DocumentResponse(**result)


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest) -> QueryResponse:
    """Busca chunks relevantes e gera resposta com LLM."""
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="A pergunta não pode ser vazia")

    try:
        result = kb.generate_answer(request.question, request.k)
    except Exception as e:
        logger.exception("Erro ao processar query")
        raise HTTPException(status_code=500, detail=f"Erro interno: {e}")

    return QueryResponse(**result)


@app.get("/documents", response_model=list[DocumentListItem])
async def list_documents() -> list[DocumentListItem]:
    """Lista todos os documentos indexados."""
    try:
        docs = kb.list_documents()
    except Exception as e:
        logger.exception("Erro ao listar documentos")
        raise HTTPException(status_code=500, detail=f"Erro interno: {e}")

    return [DocumentListItem(**d) for d in docs]


@app.delete("/documents/{document_id}")
async def delete_document(document_id: str) -> dict[str, str]:
    """Remove um documento e seus chunks do ChromaDB."""
    try:
        count = kb.delete_document(document_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Documento não encontrado")
    except Exception as e:
        logger.exception("Erro ao deletar documento")
        raise HTTPException(status_code=500, detail=f"Erro interno: {e}")

    return {"detail": f"Documento removido com sucesso ({count} chunks deletados)"}
