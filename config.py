"""Configurações do sistema RAG, lidas de variáveis de ambiente."""

import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    """Configurações centralizadas do sistema."""

    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", "1000"))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", "200"))
    TOP_K: int = int(os.getenv("TOP_K", "3"))
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    CHROMA_PERSIST_DIR: str = os.getenv("CHROMA_PERSIST_DIR", "./chroma_db")


settings = Settings()
