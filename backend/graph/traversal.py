from neo4j import Driver
from backend.config import settings


def get_entity_context(
    driver: Driver,
    model_numbers: list[str],
    error_codes: list[str],
    symptom_keywords: list[str],
    hop_depth: int | None = None,
) -> list[dict]:
    """
    Graph traversal: starting from matched Model/ErrorCode/Symptom nodes,
    walk outward to ResolutionSteps and linked DocumentChunks.
    Returns a list of context dicts with text, source, and relationship path.
    """
    depth = hop_depth or settings.graph_hop_depth
    results = []

    with driver.session() as session:
        # Traverse from matched error codes → resolution steps → chunks
        if error_codes:
            r = session.run(
                """
                MATCH (e:ErrorCode)
                WHERE e.code IN $codes
                MATCH path = (e)-[:RESOLVED_BY*1..2]->(r:ResolutionStep)
                OPTIONAL MATCH (e)-[:MENTIONED_IN]->(c:DocumentChunk)
                RETURN
                    e.code AS error_code,
                    e.description AS error_description,
                    e.severity AS severity,
                    collect(DISTINCT {
                        step_number: r.step_number,
                        action: r.action,
                        notes: r.notes,
                        escalation: r.escalation
                    }) AS steps,
                    collect(DISTINCT {
                        chunk_id: c.chunk_id,
                        text: c.text,
                        source_file: c.source_file,
                        page: c.page
                    }) AS chunks
                """,
                codes=error_codes,
            )
            for record in r:
                results.append({
                    "type": "error_code_context",
                    "error_code": record["error_code"],
                    "error_description": record["error_description"],
                    "severity": record["severity"],
                    "resolution_steps": [s for s in record["steps"] if s["action"]],
                    "source_chunks": [c for c in record["chunks"] if c["chunk_id"]],
                })

        # Traverse from matched model → error codes → resolution steps
        if model_numbers:
            r = session.run(
                """
                MATCH (m:Model)
                WHERE m.model_number IN $model_numbers
                MATCH (m)-[:TRIGGERS]->(e:ErrorCode)
                OPTIONAL MATCH (e)-[:RESOLVED_BY]->(rs:ResolutionStep)
                OPTIONAL MATCH (m)-[:DOCUMENTED_IN]->(c:DocumentChunk)
                RETURN
                    m.model_number AS model,
                    m.name AS model_name,
                    collect(DISTINCT e.code) AS related_error_codes,
                    collect(DISTINCT {
                        step_number: rs.step_number,
                        action: rs.action,
                        notes: rs.notes
                    }) AS steps,
                    collect(DISTINCT {
                        chunk_id: c.chunk_id,
                        text: c.text,
                        source_file: c.source_file,
                        page: c.page
                    }) AS chunks
                """,
                model_numbers=model_numbers,
            )
            for record in r:
                results.append({
                    "type": "model_context",
                    "model": record["model"],
                    "model_name": record["model_name"],
                    "related_error_codes": record["related_error_codes"],
                    "resolution_steps": [s for s in record["steps"] if s["action"]],
                    "source_chunks": [c for c in record["chunks"] if c["chunk_id"]],
                })

        # Traverse from symptom keyword match
        if symptom_keywords:
            keyword_pattern = "|".join(symptom_keywords)
            r = session.run(
                """
                MATCH (s:Symptom)
                WHERE any(kw IN $keywords WHERE toLower(s.description) CONTAINS toLower(kw))
                OPTIONAL MATCH (s)-[:RESOLVED_BY]->(rs:ResolutionStep)
                OPTIONAL MATCH (s)-[:CAUSED_BY]->(e:ErrorCode)
                RETURN
                    s.description AS symptom,
                    collect(DISTINCT e.code) AS related_error_codes,
                    collect(DISTINCT {
                        step_number: rs.step_number,
                        action: rs.action,
                        notes: rs.notes
                    }) AS steps
                """,
                keywords=symptom_keywords,
            )
            for record in r:
                results.append({
                    "type": "symptom_context",
                    "symptom": record["symptom"],
                    "related_error_codes": record["related_error_codes"],
                    "resolution_steps": [s for s in record["steps"] if s["action"]],
                    "source_chunks": [],
                })

    return results


def vector_search(
    driver: Driver,
    query_embedding: list[float],
    top_k: int | None = None,
    model_filter: list[str] | None = None,
) -> list[dict]:
    """
    Neo4j vector similarity search over DocumentChunk embeddings.
    Optionally filters to chunks linked to specific model numbers.
    """
    k = top_k or settings.retrieval_top_k

    with driver.session() as session:
        if model_filter:
            result = session.run(
                """
                MATCH (m:Model)-[:DOCUMENTED_IN]->(c:DocumentChunk)
                WHERE m.model_number IN $model_numbers
                WITH collect(DISTINCT c.chunk_id) AS relevant_ids
                CALL db.index.vector.queryNodes('document_chunk_embeddings', $k, $embedding)
                YIELD node AS c, score
                WHERE c.chunk_id IN relevant_ids
                RETURN c.chunk_id AS chunk_id,
                       c.text AS text,
                       c.source_file AS source_file,
                       c.page AS page,
                       score
                ORDER BY score DESC
                LIMIT $k
                """,
                embedding=query_embedding, k=k, model_numbers=model_filter,
            )
        else:
            result = session.run(
                """
                CALL db.index.vector.queryNodes('document_chunk_embeddings', $k, $embedding)
                YIELD node AS c, score
                RETURN c.chunk_id AS chunk_id,
                       c.text AS text,
                       c.source_file AS source_file,
                       c.page AS page,
                       score
                ORDER BY score DESC
                LIMIT $k
                """,
                embedding=query_embedding, k=k,
            )

        return [dict(r) for r in result]


def get_model_suggestions(driver: Driver, partial: str) -> list[str]:
    """Autocomplete model numbers for the Gradio dropdown."""
    with driver.session() as session:
        result = session.run(
            """
            MATCH (m:Model)
            WHERE toLower(m.model_number) CONTAINS toLower($partial)
               OR toLower(m.name) CONTAINS toLower($partial)
            RETURN m.model_number AS model_number
            LIMIT 20
            """,
            partial=partial,
        )
        return [r["model_number"] for r in result]


def get_all_product_lines(driver: Driver) -> list[str]:
    with driver.session() as session:
        result = session.run("MATCH (pl:ProductLine) RETURN pl.name AS name ORDER BY name")
        return [r["name"] for r in result]


def get_products_for_line(driver: Driver, product_line: str) -> list[str]:
    with driver.session() as session:
        result = session.run(
            """
            MATCH (p:Product)-[:BELONGS_TO]->(pl:ProductLine {name: $pl})
            RETURN p.name AS name ORDER BY name
            """,
            pl=product_line,
        )
        return [r["name"] for r in result]


def get_models_for_product(driver: Driver, product_name: str) -> list[str]:
    with driver.session() as session:
        result = session.run(
            """
            MATCH (m:Model)-[:BELONGS_TO]->(p:Product {name: $product})
            RETURN m.model_number AS model_number ORDER BY model_number
            """,
            product=product_name,
        )
        return [r["model_number"] for r in result]
