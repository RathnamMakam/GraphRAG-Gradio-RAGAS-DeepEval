import uuid
from typing import AsyncGenerator

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from loguru import logger

from backend.config import settings
from backend.guardrails.scanner import scan_input, scan_output
from backend.graph.traversal import (
    get_all_product_lines,
    get_models_for_product,
    get_products_for_line,
)
from backend.llm.client import chat_async, chat_stream
from backend.llm.prompts import QUERY_SYSTEM, QUERY_USER
from backend.monitoring import langfuse_client as lf
from backend.rag.retriever import retrieve
from backend.state import get_neo4j_driver

router = APIRouter()

# Reserve tokens for system prompt + query structure (non-context parts)
_PROMPT_OVERHEAD_TOKENS = 400
_CHARS_PER_TOKEN = 3.5


def _truncate_context(context: str) -> str:
    """
    Trim context to fit within the LLM context window.
    Reserves space for system prompt, query structure, and the response.
    """
    available_tokens = (
        settings.llm_context_window
        - settings.llm_max_tokens
        - _PROMPT_OVERHEAD_TOKENS
    )
    max_chars = int(available_tokens * _CHARS_PER_TOKEN)
    if len(context) <= max_chars:
        return context
    logger.warning(
        f"Context truncated from {len(context)} to {max_chars} chars "
        f"to fit {settings.llm_context_window}-token context window."
    )
    return context[:max_chars] + "\n\n[... context truncated to fit context window ...]"


class QueryRequest(BaseModel):
    product_line: str = ""
    product: str = ""
    model_numbers: list[str] = []
    issue_description: str
    error_codes: list[str] = []
    symptoms: str = ""
    session_id: str = ""


class QueryResponse(BaseModel):
    answer: str
    citations: list[dict]
    trace_id: str
    session_id: str


@router.post("/chat", response_model=QueryResponse)
async def chat(req: QueryRequest):
    """Main Graph RAG query endpoint."""
    session_id = req.session_id or str(uuid.uuid4())
    trace_id = str(uuid.uuid4())

    with lf.trace_query(session_id=session_id, query_input=req.model_dump()) as trace:
        driver = get_neo4j_driver()

        # Guardrails — input scan
        guard = scan_input(req.issue_description, req.symptoms)
        if guard.blocked:
            return QueryResponse(
                answer=guard.user_message,
                citations=[],
                trace_id=trace_id,
                session_id=session_id,
            )

        # Retrieval
        citations: list[dict] = []
        retrieval_span = lf.span(trace, "retrieval", input_data=req.model_dump())
        try:
            context, citations = retrieve(
                driver=driver,
                model_numbers=req.model_numbers,
                error_codes=req.error_codes,
                issue_description=guard.sanitized_issue,
                symptoms=guard.sanitized_symptoms,
            )
        except Exception as e:
            logger.error(f"Retrieval error: {e}")
            raise HTTPException(status_code=500, detail=f"Retrieval failed: {e}")
        finally:
            retrieval_span.end(output={"citations": len(citations)})

        # Truncate context to stay within the LLM context window
        context = _truncate_context(context)

        # Generation
        messages = [
            {"role": "system", "content": QUERY_SYSTEM},
            {
                "role": "user",
                "content": QUERY_USER.format(
                    product_line=req.product_line or "Not specified",
                    product=req.product or "Not specified",
                    model=", ".join(req.model_numbers) or "Not specified",
                    issue_description=guard.sanitized_issue,
                    error_codes=", ".join(req.error_codes) or "None provided",
                    symptoms=guard.sanitized_symptoms or "None provided",
                    context=context,
                ),
            },
        ]

        answer = ""
        gen_span = lf.span(trace, "generation", input_data={"messages": messages})
        try:
            answer = await chat_async(messages)
            answer = scan_output(answer)
            lf.log_generation(gen_span, "query-response", settings.llm_model_name, messages, answer)
        except Exception as e:
            logger.error(f"LLM generation error: {e}")
            raise HTTPException(status_code=500, detail=f"LLM generation failed: {e}")
        finally:
            gen_span.end(output={"answer_length": len(answer)})

    return QueryResponse(
        answer=answer,
        citations=citations,
        trace_id=trace_id,
        session_id=session_id,
    )


@router.post("/stream")
async def stream_chat(req: QueryRequest):
    """Streaming version of the query endpoint."""
    driver = get_neo4j_driver()

    context, citations = retrieve(
        driver=driver,
        model_numbers=req.model_numbers,
        error_codes=req.error_codes,
        issue_description=req.issue_description,
        symptoms=req.symptoms,
    )
    context = _truncate_context(context)

    messages = [
        {"role": "system", "content": QUERY_SYSTEM},
        {
            "role": "user",
            "content": QUERY_USER.format(
                product_line=req.product_line or "Not specified",
                product=req.product or "Not specified",
                model=", ".join(req.model_numbers) or "Not specified",
                issue_description=req.issue_description,
                error_codes=", ".join(req.error_codes) or "None provided",
                symptoms=req.symptoms or "None provided",
                context=context,
            ),
        },
    ]

    async def token_stream() -> AsyncGenerator[str, None]:
        async for token in chat_stream(messages):
            yield token

    return StreamingResponse(token_stream(), media_type="text/plain")


@router.post("/feedback")
async def submit_feedback(trace_id: str, score: float, comment: str = ""):
    """Log user feedback (thumbs up=1.0, thumbs down=0.0) to Langfuse."""
    if score not in (0.0, 1.0):
        raise HTTPException(status_code=400, detail="Score must be 0.0 or 1.0")
    lf.log_feedback(trace_id, score, comment)
    return {"status": "feedback recorded"}


# ── Catalog endpoints for Gradio cascading dropdowns ─────────────────────────

@router.get("/product-lines")
async def product_lines():
    return {"items": get_all_product_lines(get_neo4j_driver())}


@router.get("/products/{product_line}")
async def products(product_line: str):
    return {"items": get_products_for_line(get_neo4j_driver(), product_line)}


@router.get("/models/{product_name}")
async def models(product_name: str):
    return {"items": get_models_for_product(get_neo4j_driver(), product_name)}
