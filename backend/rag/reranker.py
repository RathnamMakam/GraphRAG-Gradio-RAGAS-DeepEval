from sentence_transformers import CrossEncoder
from loguru import logger
from backend.config import settings

_model: CrossEncoder | None = None


def get_reranker() -> CrossEncoder:
    global _model
    if _model is None:
        logger.info(f"Loading reranker: {settings.reranker_model} on {settings.reranker_device}")
        _model = CrossEncoder(settings.reranker_model, device=settings.reranker_device)
        logger.info("Reranker loaded.")
    return _model


def rerank(query: str, candidates: list[dict], text_key: str = "text") -> list[dict]:
    """Score (query, passage) pairs with the cross-encoder and return top_n by score."""
    if not candidates:
        return candidates

    model = get_reranker()
    pairs = [[query, c[text_key]] for c in candidates]
    scores = model.predict(pairs, show_progress_bar=False)

    ranked = sorted(zip(scores.tolist(), candidates), key=lambda x: x[0], reverse=True)
    top = [c for _, c in ranked[: settings.reranker_top_n]]

    logger.info(f"Reranker: {len(candidates)} candidates → top {len(top)} kept.")
    return top
