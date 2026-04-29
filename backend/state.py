from neo4j import GraphDatabase, Driver
from loguru import logger
from backend.config import settings

_driver: Driver | None = None


def get_neo4j_driver() -> Driver:
    global _driver
    if _driver is None:
        logger.info(f"Connecting to Neo4j at {settings.neo4j_uri}")
        _driver = GraphDatabase.driver(
            settings.neo4j_uri,
            auth=(settings.neo4j_user, settings.neo4j_password),
        )
        _driver.verify_connectivity()
        logger.info("Neo4j connection established.")
    return _driver


def close_neo4j_driver() -> None:
    global _driver
    if _driver:
        _driver.close()
        _driver = None
