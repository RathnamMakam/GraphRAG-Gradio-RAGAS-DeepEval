import re
from neo4j import Driver
from loguru import logger

from backend.config import settings
from backend.graph.traversal import get_entity_context, vector_search
from backend.rag.embeddings import embed_query
from backend.rag.reranker import rerank


def _extract_query_entities(
    model_numbers: list[str],
    error_codes: list[str],
    issue_description: str,
    symptoms: str,
) -> tuple[list[str], list[str], list[str]]:
    """
    Normalize inputs and extract symptom keywords from free text.
    Returns (model_numbers, error_codes, symptom_keywords).
    """
    # Normalize error codes: strip whitespace, uppercase
    codes = [c.strip().upper() for c in error_codes if c.strip()]

    # Extract potential symptom keywords from free text
    stop_words = {"the", "a", "an", "is", "it", "in", "on", "at", "to", "and", "or", "not", "my", "i"}
    combined = f"{issue_description} {symptoms}".lower()
    words = re.findall(r"\b\w{4,}\b", combined)
    keywords = [w for w in words if w not in stop_words][:10]

    return model_numbers, codes, keywords


def _format_context_block(graph_results: list[dict], vector_results: list[dict]) -> tuple[str, list[dict]]:
    """
    Merge graph traversal results and vector search results into a
    single formatted context string for the LLM prompt.
    Returns (context_text, citations).
    """
    sections = []
    citations = []

    # Graph-structured context
    for item in graph_results:
        if item["type"] == "error_code_context":
            steps_text = "\n".join(
                f"  Step {s['step_number']}: {s['action']}" + (f" ({s['notes']})" if s.get("notes") else "")
                for s in sorted(item["resolution_steps"], key=lambda x: x.get("step_number", 0))
            )
            sections.append(
                f"[ERROR CODE: {item['error_code']} | Severity: {item['severity']}]\n"
                f"Description: {item['error_description']}\n"
                f"Resolution Steps:\n{steps_text}"
            )
            for c in item["source_chunks"]:
                if c.get("text"):
                    sections.append(f"[Source: {c['source_file']} p.{c['page']}]\n{c['text']}")
                    citations.append({"source": c["source_file"], "page": c["page"], "chunk_id": c["chunk_id"]})

        elif item["type"] == "model_context":
            sections.append(
                f"[MODEL: {item['model']} — {item['model_name']}]\n"
                f"Known error codes: {', '.join(item['related_error_codes']) or 'None documented'}"
            )

        elif item["type"] == "symptom_context":
            steps_text = "\n".join(
                f"  Step {s['step_number']}: {s['action']}"
                for s in sorted(item["resolution_steps"], key=lambda x: x.get("step_number", 0))
            )
            sections.append(
                f"[SYMPTOM: {item['symptom']}]\n"
                f"Related error codes: {', '.join(item['related_error_codes'])}\n"
                f"Resolution Steps:\n{steps_text}"
            )

    # Vector search context (semantic passages)
    seen_chunks: set[str] = {c["chunk_id"] for c in citations}
    for v in vector_results:
        if v["chunk_id"] not in seen_chunks:
            sections.append(
                f"[Document Passage | Source: {v['source_file']} p.{v['page']} | Score: {v['score']:.3f}]\n{v['text']}"
            )
            citations.append({"source": v["source_file"], "page": v["page"], "chunk_id": v["chunk_id"]})
            seen_chunks.add(v["chunk_id"])

    context = "\n\n---\n\n".join(sections) if sections else "No relevant documentation found."
    return context, citations


def retrieve(
    driver: Driver,
    model_numbers: list[str],
    error_codes: list[str],
    issue_description: str,
    symptoms: str,
    top_k: int | None = None,
) -> tuple[str, list[dict]]:
    """
    Main retrieval function. Combines graph traversal + vector search.
    Returns (context_string, citations_list).
    Phase 9 will insert reranking between this and the caller.
    """
    models, codes, keywords = _extract_query_entities(
        model_numbers, error_codes, issue_description, symptoms
    )

    logger.info(f"Retrieval — models: {models}, codes: {codes}, keywords: {keywords[:5]}")

    # Graph traversal
    graph_results = get_entity_context(
        driver=driver,
        model_numbers=models,
        error_codes=codes,
        symptom_keywords=keywords,
    )
    logger.info(f"Graph traversal returned {len(graph_results)} context blocks.")

    # Vector search — fetch retrieval_top_k candidates for reranking
    query_text = f"{issue_description} {symptoms} {' '.join(codes)}"
    query_embedding = embed_query(query_text)
    vector_results = vector_search(
        driver=driver,
        query_embedding=query_embedding,
        top_k=top_k or settings.retrieval_top_k,
        model_filter=models if models else None,
    )
    logger.info(f"Vector search returned {len(vector_results)} chunks.")

    # Rerank vector candidates, keep top_n
    vector_results = rerank(query_text, vector_results)

    return _format_context_block(graph_results, vector_results)
