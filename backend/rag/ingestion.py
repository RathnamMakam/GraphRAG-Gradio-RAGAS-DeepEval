import hashlib
import os
from pathlib import Path
from typing import Callable

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader, TextLoader
from loguru import logger
from neo4j import Driver

from backend.config import settings
from backend.graph.builder import (
    upsert_document_chunk,
    upsert_graph_entities,
    link_chunk_to_entities,
)
from backend.rag.embeddings import embed_texts
from backend.rag.extractor import extract_entities_from_chunk, merge_extractions


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"}

_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100,
    separators=["\n\n", "\n", ". ", " ", ""],
)


def _load_document(file_path: str) -> list:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        loader = PyPDFLoader(file_path)
    elif ext == ".docx":
        loader = Docx2txtLoader(file_path)
    elif ext == ".txt":
        loader = TextLoader(file_path, encoding="utf-8")
    else:
        raise ValueError(f"Unsupported file type: {ext}")
    return loader.load()


def _chunk_id(doc_id: str, chunk_index: int) -> str:
    return hashlib.md5(f"{doc_id}_{chunk_index}".encode()).hexdigest()


def ingest_document(
    file_path: str,
    driver: Driver,
    progress_cb: Callable[[str], None] | None = None,
) -> dict:
    """
    Full ingestion pipeline for a single document:
    1. Load & split into chunks
    2. Extract entities from each chunk via Gemma 4
    3. Upsert knowledge graph
    4. Embed chunks and store in Neo4j vector index
    Returns a summary dict.
    """
    def log(msg: str):
        logger.info(msg)
        if progress_cb:
            progress_cb(msg)

    file_path = str(file_path)
    source_file = Path(file_path).name
    doc_id = hashlib.md5(source_file.encode()).hexdigest()[:12]

    log(f"Loading document: {source_file}")
    pages = _load_document(file_path)
    log(f"Loaded {len(pages)} pages.")

    # Split into chunks
    chunks = _splitter.split_documents(pages)
    log(f"Split into {len(chunks)} chunks.")

    # Entity extraction per chunk
    extractions = []
    for i, chunk in enumerate(chunks):
        page_num = chunk.metadata.get("page", i)
        log(f"Extracting entities from chunk {i + 1}/{len(chunks)} (page {page_num})...")
        extraction = extract_entities_from_chunk(chunk.page_content, source_file, page_num)
        extractions.append(extraction)

    # Merge and upsert graph
    log("Building knowledge graph from extracted entities...")
    merged = merge_extractions(extractions)
    graph_counts = upsert_graph_entities(driver, merged, doc_id)
    log(f"Graph updated: {graph_counts}")

    # Embed and store chunks
    log("Generating embeddings for document chunks...")
    texts = [c.page_content for c in chunks]
    embeddings = embed_texts(texts)

    log("Storing chunk embeddings in Neo4j...")
    for i, (chunk, embedding, extraction) in enumerate(zip(chunks, embeddings, extractions)):
        page_num = chunk.metadata.get("page", i)
        cid = _chunk_id(doc_id, i)
        upsert_document_chunk(
            driver=driver,
            chunk_id=cid,
            text=chunk.page_content,
            embedding=embedding,
            source_file=source_file,
            page=page_num,
            doc_id=doc_id,
        )
        link_chunk_to_entities(driver, cid, extraction)

    log(f"Ingestion complete for {source_file}.")
    return {
        "source_file": source_file,
        "doc_id": doc_id,
        "pages": len(pages),
        "chunks": len(chunks),
        "graph": graph_counts,
    }
