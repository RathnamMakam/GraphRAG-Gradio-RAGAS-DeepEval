import hashlib
from typing import Any
from neo4j import Driver
from loguru import logger


def _hash(*parts: str) -> str:
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:16]


def upsert_graph_entities(driver: Driver, extracted: dict, source_doc_id: str) -> dict:
    """
    Write all extracted entities and relationships into Neo4j.
    Uses MERGE so re-indexing the same document is idempotent.
    Returns counts of nodes created/merged.
    """
    counts = {k: 0 for k in ["product_lines", "products", "models", "error_codes", "symptoms", "resolution_steps"]}

    with driver.session() as session:
        # Product lines
        for pl in extracted.get("product_lines", []):
            session.run(
                "MERGE (n:ProductLine {name: $name}) SET n.description = $desc",
                name=pl["name"], desc=pl.get("description", ""),
            )
            counts["product_lines"] += 1

        # Products
        for p in extracted.get("products", []):
            pid = p.get("product_id") or _hash(p["name"])
            session.run(
                """
                MERGE (p:Product {product_id: $pid})
                SET p.name = $name
                WITH p
                MATCH (pl:ProductLine {name: $pl_name})
                MERGE (p)-[:BELONGS_TO]->(pl)
                """,
                pid=pid, name=p["name"], pl_name=p.get("product_line", ""),
            )
            counts["products"] += 1

        # Models
        for m in extracted.get("models", []):
            product_name = m.get("product_name", "").strip()
            session.run(
                """
                MERGE (m:Model {model_number: $mn})
                SET m.name = $name, m.product_name = $product_name
                """,
                mn=m["model_number"], name=m.get("name", m["model_number"]),
                product_name=product_name,
            )
            if product_name:
                result = session.run(
                    """
                    MATCH (p:Product)
                    WHERE toLower(trim(p.name)) = toLower($product_name)
                    MATCH (m:Model {model_number: $mn})
                    MERGE (m)-[:BELONGS_TO]->(p)
                    RETURN count(p) AS linked
                    """,
                    product_name=product_name, mn=m["model_number"],
                )
                if result.single()["linked"] == 0:
                    logger.warning(
                        f"Model {m['model_number']}: no Product matched '{product_name}' — node created unlinked."
                    )
            else:
                logger.warning(f"Model {m['model_number']}: product_name missing from extracted data.")
            counts["models"] += 1

        # Error codes
        for ec in extracted.get("error_codes", []):
            session.run(
                """
                MERGE (e:ErrorCode {code: $code})
                SET e.description = $desc, e.severity = $severity
                """,
                code=ec["code"], desc=ec.get("description", ""), severity=ec.get("severity", "medium"),
            )
            for mn in ec.get("model_numbers", []):
                session.run(
                    """
                    MATCH (m:Model {model_number: $mn})
                    MATCH (e:ErrorCode {code: $code})
                    MERGE (m)-[:TRIGGERS]->(e)
                    """,
                    mn=mn, code=ec["code"],
                )
            counts["error_codes"] += 1

        # Symptoms
        for sym in extracted.get("symptoms", []):
            sym_id = _hash(sym["description"])
            session.run(
                "MERGE (s:Symptom {symptom_id: $sid}) SET s.description = $desc",
                sid=sym_id, desc=sym["description"],
            )
            for mn in sym.get("model_numbers", []):
                session.run(
                    """
                    MATCH (m:Model {model_number: $mn})
                    MATCH (s:Symptom {symptom_id: $sid})
                    MERGE (m)-[:EXHIBITS]->(s)
                    """,
                    mn=mn, sid=sym_id,
                )
            for code in sym.get("related_error_codes", []):
                session.run(
                    """
                    MATCH (s:Symptom {symptom_id: $sid})
                    MATCH (e:ErrorCode {code: $code})
                    MERGE (s)-[:CAUSED_BY]->(e)
                    """,
                    sid=sym_id, code=code,
                )
            counts["symptoms"] += 1

        # Resolution steps
        for res in extracted.get("resolution_steps", []):
            error_code = res.get("error_code")
            symptom_desc = res.get("symptom")
            prev_step_id = None

            for step in res.get("steps", []):
                step_id = _hash(
                    error_code or symptom_desc or "general",
                    str(step["step_number"]),
                    step["action"],
                )
                session.run(
                    """
                    MERGE (r:ResolutionStep {step_id: $sid})
                    SET r.step_number = $num,
                        r.action = $action,
                        r.notes = $notes,
                        r.escalation = $esc,
                        r.source_doc_id = $doc_id
                    """,
                    sid=step_id, num=step["step_number"], action=step["action"],
                    notes=step.get("notes"), esc=res.get("escalation"), doc_id=source_doc_id,
                )
                if error_code:
                    session.run(
                        """
                        MATCH (e:ErrorCode {code: $code})
                        MATCH (r:ResolutionStep {step_id: $sid})
                        MERGE (e)-[:RESOLVED_BY]->(r)
                        """,
                        code=error_code, sid=step_id,
                    )
                if symptom_desc:
                    sym_id = _hash(symptom_desc)
                    session.run(
                        """
                        MERGE (s:Symptom {symptom_id: $sym_id}) SET s.description = $desc
                        WITH s
                        MATCH (r:ResolutionStep {step_id: $sid})
                        MERGE (s)-[:RESOLVED_BY]->(r)
                        """,
                        sym_id=sym_id, desc=symptom_desc, sid=step_id,
                    )
                if prev_step_id:
                    session.run(
                        """
                        MATCH (prev:ResolutionStep {step_id: $prev})
                        MATCH (curr:ResolutionStep {step_id: $curr})
                        MERGE (prev)-[:NEXT_STEP]->(curr)
                        """,
                        prev=prev_step_id, curr=step_id,
                    )
                prev_step_id = step_id
                counts["resolution_steps"] += 1

    logger.info(f"Graph upsert complete for doc {source_doc_id}: {counts}")
    return counts


def upsert_document_chunk(
    driver: Driver,
    chunk_id: str,
    text: str,
    embedding: list[float],
    source_file: str,
    page: int,
    doc_id: str,
) -> None:
    with driver.session() as session:
        session.run(
            """
            MERGE (d:Document {doc_id: $doc_id})
            SET d.source_file = $source_file
            MERGE (c:DocumentChunk {chunk_id: $chunk_id})
            SET c.text = $text,
                c.embedding = $embedding,
                c.source_file = $source_file,
                c.page = $page
            MERGE (c)-[:SOURCED_FROM]->(d)
            """,
            doc_id=doc_id, source_file=source_file,
            chunk_id=chunk_id, text=text, embedding=embedding, page=page,
        )


def link_chunk_to_entities(driver: Driver, chunk_id: str, extracted: dict) -> None:
    """Link a document chunk to all error codes and models mentioned in it."""
    with driver.session() as session:
        for ec in extracted.get("error_codes", []):
            session.run(
                """
                MATCH (c:DocumentChunk {chunk_id: $cid})
                MATCH (e:ErrorCode {code: $code})
                MERGE (e)-[:MENTIONED_IN]->(c)
                """,
                cid=chunk_id, code=ec["code"],
            )
        for m in extracted.get("models", []):
            session.run(
                """
                MATCH (c:DocumentChunk {chunk_id: $cid})
                MATCH (m:Model {model_number: $mn})
                MERGE (m)-[:DOCUMENTED_IN]->(c)
                """,
                cid=chunk_id, mn=m["model_number"],
            )


def get_graph_stats(driver: Driver) -> dict:
    with driver.session() as session:
        result = session.run("""
            MATCH (pl:ProductLine) WITH count(pl) AS product_lines
            MATCH (p:Product) WITH product_lines, count(p) AS products
            MATCH (m:Model) WITH product_lines, products, count(m) AS models
            MATCH (e:ErrorCode) WITH product_lines, products, models, count(e) AS error_codes
            MATCH (c:DocumentChunk) WITH product_lines, products, models, error_codes, count(c) AS chunks
            RETURN product_lines, products, models, error_codes, chunks
        """)
        return result.single().data()
