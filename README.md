# RAG System

Sistema de Retrieval-Augmented Generation para documentos PDF. Substitui o envio de documentos inteiros para a IA por busca semântica, economizando 95%+ nos tokens de input.

## Stack

- **FastAPI** — API REST
- **ChromaDB** — banco vetorial local e persistente
- **OpenAI text-embedding-3-small** — embeddings
- **OpenAI gpt-4o-mini** — geração de respostas
- **pypdf** — extração de texto de PDFs
- **tiktoken** — contagem de tokens

## Instalação

```bash
cd rag-system
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Configuração

Copie o `.env.example` e preencha sua API key:

```bash
cp .env.example .env
# Edite o .env e coloque sua OPENAI_API_KEY
```

### Variáveis de ambiente

| Variável | Default | Descrição |
|---|---|---|
| `OPENAI_API_KEY` | — | Chave da API OpenAI (obrigatória) |
| `CHUNK_SIZE` | 1000 | Tamanho dos chunks em tokens |
| `CHUNK_OVERLAP` | 200 | Overlap entre chunks em tokens |
| `TOP_K` | 3 | Número de chunks retornados na busca |
| `EMBEDDING_MODEL` | text-embedding-3-small | Modelo de embeddings |
| `LLM_MODEL` | gpt-4o-mini | Modelo de geração |
| `CHROMA_PERSIST_DIR` | ./chroma_db | Diretório do banco vetorial |

## Como rodar

```bash
uvicorn main:app --reload
```

A API estará em `http://localhost:8000`. Docs interativa em `http://localhost:8000/docs`.

## Endpoints e exemplos

### 1. Upload de documento (POST /documents)

```bash
curl -X POST http://localhost:8000/documents \
  -F "file=@documento.pdf"
```

Resposta:
```json
{
  "document_id": "a1b2c3d4e5f6...",
  "chunks_created": 42,
  "tokens_used": 15230
}
```

### 2. Fazer uma pergunta (POST /query)

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "Qual o prazo de entrega?", "k": 3}'
```

Resposta:
```json
{
  "answer": "De acordo com o documento...",
  "sources": [
    {"file": "contrato.pdf", "page": 5, "chunk": "O prazo de entrega..."}
  ],
  "tokens_input": 850,
  "tokens_output": 120,
  "estimated_savings_pct": "97%"
}
```

### 3. Listar documentos (GET /documents)

```bash
curl http://localhost:8000/documents
```

Resposta:
```json
[
  {"document_id": "a1b2c3...", "filename": "contrato.pdf", "chunks": 42}
]
```

### 4. Deletar documento (DELETE /documents/{id})

```bash
curl -X DELETE http://localhost:8000/documents/a1b2c3d4e5f6
```

## Comparação de tokens: Tradicional vs RAG

| Método | Tokens de input | Custo estimado (gpt-4o-mini) |
|---|---|---|
| **Tradicional** (doc inteiro) | ~50.000 tokens | $0.0075 por query |
| **RAG** (3 chunks) | ~1.500 tokens | $0.000225 por query |
| **Economia** | **97%** | **97%** |

*Exemplo com documento de ~50 páginas. A economia real varia conforme o tamanho do documento e a pergunta.*

### Por que usar RAG?

- **Documento de 10 páginas**: ~4.000 tokens → RAG usa ~1.500 → economia de 62%
- **Documento de 50 páginas**: ~50.000 tokens → RAG usa ~1.500 → economia de 97%
- **Documento de 200 páginas**: ~200.000 tokens → RAG usa ~1.500 → economia de 99.3%
- **10 documentos de 50 páginas**: ~500.000 tokens → RAG usa ~1.500 → economia de 99.7%

Quanto maior a base de documentos, maior a economia.
