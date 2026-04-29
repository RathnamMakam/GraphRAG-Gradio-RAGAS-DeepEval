from neo4j import Driver
from loguru import logger


CONSTRAINTS = [
    "CREATE CONSTRAINT product_line_name IF NOT EXISTS FOR (n:ProductLine) REQUIRE n.name IS UNIQUE",
    "CREATE CONSTRAINT product_id IF NOT EXISTS FOR (n:Product) REQUIRE n.product_id IS UNIQUE",
    "CREATE CONSTRAINT model_number IF NOT EXISTS FOR (n:Model) REQUIRE n.model_number IS UNIQUE",
    "CREATE CONSTRAINT error_code_id IF NOT EXISTS FOR (n:ErrorCode) REQUIRE n.code IS UNIQUE",
    "CREATE CONSTRAINT doc_chunk_id IF NOT EXISTS FOR (n:DocumentChunk) REQUIRE n.chunk_id IS UNIQUE",
    "CREATE CONSTRAINT document_id IF NOT EXISTS FOR (n:Document) REQUIRE n.doc_id IS UNIQUE",
]

INDEXES = [
    "CREATE INDEX product_name IF NOT EXISTS FOR (n:Product) ON (n.name)",
    "CREATE INDEX model_name IF NOT EXISTS FOR (n:Model) ON (n.name)",
    "CREATE INDEX symptom_desc IF NOT EXISTS FOR (n:Symptom) ON (n.description)",
    "CREATE INDEX resolution_step_idx IF NOT EXISTS FOR (n:ResolutionStep) ON (n.step_id)",
]

VECTOR_INDEX = """
CREATE VECTOR INDEX document_chunk_embeddings IF NOT EXISTS
FOR (n:DocumentChunk)
ON (n.embedding)
OPTIONS {
  indexConfig: {
    `vector.dimensions`: $dimension,
    `vector.similarity_function`: 'cosine'
  }
}
"""

FULLTEXT_INDEX = """
CREATE FULLTEXT INDEX chunk_fulltext IF NOT EXISTS
FOR (n:DocumentChunk)
ON EACH [n.text]
"""


def initialize_schema(driver: Driver, embedding_dimension: int = 1024) -> None:
    with driver.session() as session:
        for constraint in CONSTRAINTS:
            try:
                session.run(constraint)
            except Exception as e:
                logger.warning(f"Constraint may already exist: {e}")

        for index in INDEXES:
            try:
                session.run(index)
            except Exception as e:
                logger.warning(f"Index may already exist: {e}")

        try:
            session.run(VECTOR_INDEX, dimension=embedding_dimension)
        except Exception as e:
            logger.warning(f"Vector index may already exist: {e}")

        try:
            session.run(FULLTEXT_INDEX)
        except Exception as e:
            logger.warning(f"Fulltext index may already exist: {e}")

    logger.info("Neo4j schema initialized.")
