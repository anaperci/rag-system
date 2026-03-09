"""Knowledge Base: chunking, embeddings e busca semântica com ChromaDB."""

import hashlib
import logging
from typing import Any

import chromadb
import tiktoken
from langchain_text_splitters import RecursiveCharacterTextSplitter
from openai import OpenAI
from pypdf import PdfReader

from config import settings

logger = logging.getLogger("rag-system")


class KnowledgeBase:
    """Gerencia ingestão de documentos, embeddings e busca semântica."""

    def __init__(self) -> None:
        self.openai = OpenAI(api_key=settings.OPENAI_API_KEY)
        self.chroma_client = chromadb.PersistentClient(path=settings.CHROMA_PERSIST_DIR)
        self.collection = self.chroma_client.get_or_create_collection(
            name="documents",
            metadata={"hnsw:space": "cosine"},
        )
        self.encoding = tiktoken.encoding_for_model("gpt-4o-mini")
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            length_function=self._count_tokens,
        )

    def _count_tokens(self, text: str) -> int:
        """Conta tokens usando tiktoken."""
        return len(self.encoding.encode(text))

    def _compute_md5(self, content: bytes) -> str:
        """Calcula MD5 de um conteúdo binário."""
        return hashlib.md5(content).hexdigest()

    def _extract_text_from_pdf(self, pdf_bytes: bytes) -> list[dict[str, Any]]:
        """Extrai texto de cada página do PDF.

        Returns:
            Lista de dicts com 'page' (1-indexed) e 'text'.
        """
        import io

        reader = PdfReader(io.BytesIO(pdf_bytes))
        pages: list[dict[str, Any]] = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text() or ""
            if text.strip():
                pages.append({"page": i + 1, "text": text})
        return pages

    def _get_embeddings(self, texts: list[str]) -> list[list[float]]:
        """Gera embeddings via OpenAI API em batch."""
        response = self.openai.embeddings.create(
            model=settings.EMBEDDING_MODEL,
            input=texts,
        )
        return [item.embedding for item in response.data]

    def document_exists(self, file_hash: str) -> bool:
        """Verifica se um documento já foi indexado pelo hash MD5."""
        results = self.collection.get(where={"file_hash": file_hash}, limit=1)
        return len(results["ids"]) > 0

    def ingest_pdf(self, filename: str, pdf_bytes: bytes) -> dict[str, Any]:
        """Processa e indexa um PDF no ChromaDB.

        Args:
            filename: Nome do arquivo PDF.
            pdf_bytes: Conteúdo binário do PDF.

        Returns:
            Dict com document_id, chunks_created e tokens_used.
        """
        file_hash = self._compute_md5(pdf_bytes)

        if self.document_exists(file_hash):
            raise ValueError(f"Documento '{filename}' já foi indexado (hash: {file_hash})")

        pages = self._extract_text_from_pdf(pdf_bytes)
        if not pages:
            raise ValueError("Nenhum texto extraído do PDF")

        # Chunking por página, preservando metadata de página
        all_chunks: list[str] = []
        all_metadatas: list[dict[str, Any]] = []

        for page_info in pages:
            chunks = self.splitter.split_text(page_info["text"])
            for idx, chunk in enumerate(chunks):
                all_chunks.append(chunk)
                all_metadatas.append({
                    "filename": filename,
                    "page": page_info["page"],
                    "chunk_index": idx,
                    "file_hash": file_hash,
                    "document_id": file_hash,
                })

        if not all_chunks:
            raise ValueError("Chunking não produziu resultados")

        # Conta tokens dos chunks
        total_tokens = sum(self._count_tokens(c) for c in all_chunks)

        # Gera embeddings
        embeddings = self._get_embeddings(all_chunks)

        # Gera IDs únicos
        ids = [f"{file_hash}_{i}" for i in range(len(all_chunks))]

        # Persiste no ChromaDB
        self.collection.add(
            ids=ids,
            documents=all_chunks,
            embeddings=embeddings,
            metadatas=all_metadatas,
        )

        logger.info(
            "Documento '%s' indexado: %d chunks, %d tokens",
            filename, len(all_chunks), total_tokens,
        )

        return {
            "document_id": file_hash,
            "chunks_created": len(all_chunks),
            "tokens_used": total_tokens,
        }

    def search(self, query: str, k: int | None = None) -> list[dict[str, Any]]:
        """Busca os k chunks mais similares à query.

        Args:
            query: Pergunta do usuário.
            k: Número de resultados (default: settings.TOP_K).

        Returns:
            Lista de dicts com 'text', 'filename', 'page', 'distance'.
        """
        k = k or settings.TOP_K

        query_embedding = self._get_embeddings([query])[0]

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            include=["documents", "metadatas", "distances"],
        )

        hits: list[dict[str, Any]] = []
        for i in range(len(results["ids"][0])):
            hits.append({
                "text": results["documents"][0][i],
                "filename": results["metadatas"][0][i]["filename"],
                "page": results["metadatas"][0][i]["page"],
                "distance": results["distances"][0][i],
            })

        return hits

    def generate_answer(self, question: str, k: int | None = None) -> dict[str, Any]:
        """Busca chunks relevantes e gera resposta com gpt-4o-mini.

        Args:
            question: Pergunta do usuário.
            k: Número de chunks a recuperar.

        Returns:
            Dict com answer, sources, tokens_input, tokens_output, estimated_savings_pct.
        """
        hits = self.search(question, k)

        if not hits:
            return {
                "answer": "Nenhum documento encontrado na base de conhecimento.",
                "sources": [],
                "tokens_input": 0,
                "tokens_output": 0,
                "estimated_savings_pct": "0%",
            }

        # Monta contexto com os chunks recuperados
        context_parts: list[str] = []
        for i, hit in enumerate(hits, 1):
            context_parts.append(
                f"[Fonte {i}: {hit['filename']}, p.{hit['page']}]\n{hit['text']}"
            )
        context = "\n\n---\n\n".join(context_parts)

        system_prompt = (
            "Você é um assistente que responde perguntas baseado EXCLUSIVAMENTE "
            "no contexto fornecido. Se a informação não estiver no contexto, "
            "diga que não encontrou a resposta nos documentos disponíveis. "
            "Cite as fontes ao responder."
        )

        user_prompt = f"Contexto:\n{context}\n\nPergunta: {question}"

        # Conta tokens do input
        tokens_context = self._count_tokens(context)
        tokens_system = self._count_tokens(system_prompt)
        tokens_question = self._count_tokens(question)

        response = self.openai.chat.completions.create(
            model=settings.LLM_MODEL,
            temperature=0,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        )

        answer = response.choices[0].message.content or ""
        tokens_input = response.usage.prompt_tokens if response.usage else 0
        tokens_output = response.usage.completion_tokens if response.usage else 0

        # Estima economia: total de tokens de todos os docs vs tokens usados
        total_doc_tokens = self._count_tokens(
            " ".join(doc for doc in (self.collection.get(include=["documents"])["documents"] or []))
        )
        savings = max(0, (1 - tokens_input / max(total_doc_tokens + tokens_system + tokens_question, 1))) * 100

        logger.info(
            "Query respondida: input=%d tokens, output=%d tokens, economia=%.0f%%",
            tokens_input, tokens_output, savings,
        )

        return {
            "answer": answer,
            "sources": [
                {"file": h["filename"], "page": h["page"], "chunk": h["text"][:200] + "..."}
                for h in hits
            ],
            "tokens_input": tokens_input,
            "tokens_output": tokens_output,
            "estimated_savings_pct": f"{savings:.0f}%",
        }

    def list_documents(self) -> list[dict[str, Any]]:
        """Lista todos os documentos indexados com contagem de chunks."""
        all_data = self.collection.get(include=["metadatas"])

        docs: dict[str, dict[str, Any]] = {}
        for meta in all_data["metadatas"] or []:
            doc_id = meta["document_id"]
            if doc_id not in docs:
                docs[doc_id] = {
                    "document_id": doc_id,
                    "filename": meta["filename"],
                    "chunks": 0,
                }
            docs[doc_id]["chunks"] += 1

        return list(docs.values())

    def delete_document(self, document_id: str) -> int:
        """Remove um documento e todos os seus chunks do ChromaDB.

        Args:
            document_id: Hash MD5 do documento.

        Returns:
            Número de chunks removidos.

        Raises:
            ValueError: Se o documento não for encontrado.
        """
        results = self.collection.get(where={"document_id": document_id})
        ids_to_delete = results["ids"]

        if not ids_to_delete:
            raise ValueError(f"Documento '{document_id}' não encontrado")

        self.collection.delete(ids=ids_to_delete)

        logger.info("Documento '%s' removido: %d chunks", document_id, len(ids_to_delete))
        return len(ids_to_delete)
