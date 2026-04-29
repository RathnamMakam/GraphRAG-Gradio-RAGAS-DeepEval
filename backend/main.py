from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from backend.api.admin import router as admin_router
from backend.api.query import router as query_router
from backend.config import settings
from backend.graph.schema import initialize_schema
from backend.state import close_neo4j_driver, get_neo4j_driver


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    logger.info("Starting GraphRAG Power Tool Support API...")
    driver = get_neo4j_driver()
    initialize_schema(driver, embedding_dimension=settings.embedding_dimension)
    logger.info("Ready.")
    yield
    # Shutdown
    close_neo4j_driver()
    logger.info("Shutdown complete.")


app = FastAPI(
    title="Power Tool GraphRAG Support API",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(admin_router, prefix="/admin", tags=["Admin"])
app.include_router(query_router, prefix="/query", tags=["Query"])


@app.get("/health", tags=["Health"])
async def health():
    return {
        "status": "ok",
        "llm": settings.llm_base_url,
        "neo4j": settings.neo4j_uri,
        "embedding_model": settings.embedding_model,
        "embedding_device": settings.embedding_device,
    }
