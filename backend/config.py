from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    # Nvidia DGX Cloud / NIM (OpenAI-compatible endpoint)
    llm_base_url: str = "https://integrate.api.nvidia.com/v1"
    llm_model_name: str = "google/gemma-4-31b-it"
    llm_api_key: str = ""            # set LLM_API_KEY in .env to your Nvidia bearer token
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_context_window: int = 8192
    llm_timeout: int = 120           # cloud API is much faster than local llama.cpp

    # Neo4j
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = "graphrag_password"
    neo4j_database: str = "neo4j"

    # Embeddings — sentence-transformers on GPU (VRAM free since LLM moved to Nvidia cloud)
    embedding_model: str = "BAAI/bge-m3"
    embedding_device: str = "cuda"
    embedding_dimension: int = 1024
    embedding_batch_size: int = 128

    # Reranker — added in Phase 9
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    reranker_device: str = "cuda"
    reranker_top_n: int = 5

    # Graph RAG retrieval
    retrieval_top_k: int = 20          # candidates before reranking
    graph_hop_depth: int = 2           # graph traversal hops
    vector_similarity_threshold: float = 0.5

    # Langfuse
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_host: str = "http://localhost:3000"

    # Guardrails
    guardrails_enabled: bool = True
    guardrails_block_pci: bool = True
    guardrails_block_profanity: bool = True
    guardrails_block_pii: bool = True
    guardrails_redact_phi: bool = True

    # App
    upload_dir: str = "./uploads"
    fastapi_host: str = "0.0.0.0"
    fastapi_port: int = 8000
    log_level: str = "INFO"

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()
