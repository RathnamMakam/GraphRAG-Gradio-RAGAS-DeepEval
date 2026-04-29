from sentence_transformers import SentenceTransformer
from loguru import logger
from backend.config import settings

_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _model
    if _model is None:
        logger.info(f"Loading embedding model: {settings.embedding_model} on {settings.embedding_device}")
        _model = SentenceTransformer(settings.embedding_model, device=settings.embedding_device)
        logger.info("Embedding model loaded.")
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embed a list of strings. Returns list of float vectors."""
    model = get_embedding_model()
    embeddings = model.encode(
        texts,
        batch_size=settings.embedding_batch_size,
        show_progress_bar=len(texts) > 10,
        normalize_embeddings=True,  # cosine similarity via dot product
        convert_to_numpy=True,
    )
    return embeddings.tolist()


def embed_query(text: str) -> list[float]:
    """Embed a single query string."""
    model = get_embedding_model()
    # BGE-M3 uses a query prefix for asymmetric retrieval
    prefixed = f"Represent this sentence for searching relevant passages: {text}"
    embedding = model.encode(prefixed, normalize_embeddings=True, convert_to_numpy=True)
    return embedding.tolist()
