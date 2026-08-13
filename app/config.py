from pydantic_settings import BaseSettings
from typing import List


class Settings(BaseSettings):
    app_name: str = "RAG Playground"
    app_version: str = "1.0.0"
    debug: bool = False

    # Embedding model defaults
    default_embedding_model: str = "all-MiniLM-L6-v2"
    available_embedding_models: List[str] = [
        "all-MiniLM-L6-v2",
        "all-mpnet-base-v2",
        "all-MiniLM-L12-v2",
        "paraphrase-multilingual-MiniLM-L12-v2",
        "multi-qa-MiniLM-L6-cos-v1",
        "BAAI/bge-small-en-v1.5",
        "BAAI/bge-base-en-v1.5",
    ]

    # ChromaDB
    chroma_persist_directory: str = "./chroma_db"

    # Chunking defaults
    default_chunk_size: int = 512
    default_chunk_overlap: int = 64
    default_top_k: int = 5

    # Upload limits
    max_upload_size_mb: int = 50

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
