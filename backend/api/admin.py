import os
import shutil
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import JSONResponse
from loguru import logger

from backend.config import settings
from backend.graph.builder import get_graph_stats
from backend.graph.schema import initialize_schema
from backend.rag.ingestion import SUPPORTED_EXTENSIONS, ingest_document
from backend.state import get_neo4j_driver

router = APIRouter()


@router.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    """Accept a document file and save it to the upload directory."""
    ext = Path(file.filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Supported: {', '.join(SUPPORTED_EXTENSIONS)}",
        )

    upload_path = Path(settings.upload_dir)
    upload_path.mkdir(parents=True, exist_ok=True)
    dest = upload_path / file.filename

    with open(dest, "wb") as f:
        shutil.copyfileobj(file.file, f)

    logger.info(f"Uploaded: {file.filename} ({dest.stat().st_size} bytes)")
    return {"filename": file.filename, "path": str(dest), "status": "uploaded"}


@router.post("/index/{filename}")
async def index_document(filename: str):
    """Trigger the ingestion pipeline for an already-uploaded file."""
    file_path = Path(settings.upload_dir) / filename
    if not file_path.exists():
        raise HTTPException(status_code=404, detail=f"File not found: {filename}")

    driver = get_neo4j_driver()
    progress_log: list[str] = []

    try:
        summary = ingest_document(
            file_path=str(file_path),
            driver=driver,
            progress_cb=lambda msg: progress_log.append(msg),
        )
    except Exception as e:
        logger.error(f"Ingestion failed for {filename}: {e}")
        raise HTTPException(status_code=500, detail=str(e))

    return {"summary": summary, "log": progress_log}


@router.post("/index-all")
async def index_all_uploads():
    """Index every file in the upload directory that hasn't been indexed yet."""
    upload_path = Path(settings.upload_dir)
    if not upload_path.exists():
        return {"indexed": [], "message": "Upload directory is empty."}

    driver = get_neo4j_driver()
    results = []

    for file_path in upload_path.iterdir():
        if file_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            continue
        try:
            summary = ingest_document(file_path=str(file_path), driver=driver)
            results.append({"file": file_path.name, "status": "success", "summary": summary})
        except Exception as e:
            logger.error(f"Failed to index {file_path.name}: {e}")
            results.append({"file": file_path.name, "status": "error", "error": str(e)})

    return {"indexed": results}


@router.get("/graph-stats")
async def graph_stats():
    """Return node/relationship counts from Neo4j."""
    driver = get_neo4j_driver()
    try:
        stats = get_graph_stats(driver)
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/init-schema")
async def init_schema():
    """Initialize Neo4j schema (constraints, indexes, vector index)."""
    driver = get_neo4j_driver()
    try:
        initialize_schema(driver, embedding_dimension=settings.embedding_dimension)
        return {"status": "Schema initialized successfully."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/uploads")
async def list_uploads():
    """List files in the upload directory."""
    upload_path = Path(settings.upload_dir)
    if not upload_path.exists():
        return {"files": []}
    files = [
        {"name": f.name, "size_kb": round(f.stat().st_size / 1024, 1)}
        for f in upload_path.iterdir()
        if f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    return {"files": sorted(files, key=lambda x: x["name"])}
