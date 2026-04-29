from contextlib import contextmanager
from functools import wraps
from typing import Any

from langfuse import Langfuse
from loguru import logger

from backend.config import settings

_client: Langfuse | None = None


def get_client() -> Langfuse | None:
    global _client
    if _client is None:
        if not settings.langfuse_public_key or not settings.langfuse_secret_key:
            logger.warning("Langfuse keys not set — monitoring disabled.")
            return None
        try:
            _client = Langfuse(
                public_key=settings.langfuse_public_key,
                secret_key=settings.langfuse_secret_key,
                host=settings.langfuse_host,
            )
        except Exception as e:
            logger.error(f"Langfuse init failed: {e}")
            return None
    return _client


class NoOpSpan:
    """Fallback when Langfuse is not configured."""
    def __enter__(self): return self
    def __exit__(self, *_): pass
    def update(self, **_): pass
    def end(self, **_): pass


@contextmanager
def trace_query(session_id: str, query_input: dict):
    """Context manager wrapping a full query trace."""
    client = get_client()
    if client is None:
        yield NoOpSpan()
        return

    trace = client.trace(
        name="graphrag-query",
        session_id=session_id,
        input=query_input,
    )
    try:
        yield trace
    finally:
        trace.update(output={"status": "complete"})
        client.flush()


def span(trace_or_span, name: str, input_data: Any = None):
    """Create a child span on an active trace."""
    client = get_client()
    if client is None or trace_or_span is None or isinstance(trace_or_span, NoOpSpan):
        return NoOpSpan()
    return trace_or_span.span(name=name, input=input_data)


def log_generation(
    trace_or_span,
    name: str,
    model: str,
    prompt: list[dict],
    completion: str,
    usage: dict | None = None,
):
    """Log an LLM generation event."""
    client = get_client()
    if client is None or isinstance(trace_or_span, NoOpSpan):
        return
    try:
        trace_or_span.generation(
            name=name,
            model=model,
            input=prompt,
            output=completion,
            usage=usage,
        )
    except Exception as e:
        logger.debug(f"Langfuse generation log failed: {e}")


def log_feedback(trace_id: str, score: float, comment: str = ""):
    """Log user thumbs up/down feedback."""
    client = get_client()
    if client is None:
        return
    try:
        client.score(
            trace_id=trace_id,
            name="user_feedback",
            value=score,
            comment=comment,
        )
        client.flush()
    except Exception as e:
        logger.debug(f"Langfuse feedback log failed: {e}")
