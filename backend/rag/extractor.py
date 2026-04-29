import json
import re
from loguru import logger
from backend.llm.client import chat_sync
from backend.llm.prompts import ENTITY_EXTRACTION_SYSTEM, ENTITY_EXTRACTION_USER


_EMPTY = {
    "product_lines": [],
    "products": [],
    "models": [],
    "error_codes": [],
    "symptoms": [],
    "resolution_steps": [],
}


def _parse_json_response(raw: str) -> dict:
    """Extract JSON from LLM output, handling markdown code fences."""
    # Strip markdown code fences if present
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("```").strip()
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse failed: {e}. Raw: {raw[:300]}")
        return _EMPTY


def extract_entities_from_chunk(text: str, source_file: str, page: int) -> dict:
    """
    Use Gemma 4 to extract structured entities from a document chunk.
    Returns the parsed JSON dict (empty dict on failure).
    """
    if not text.strip():
        return _EMPTY

    messages = [
        {"role": "system", "content": ENTITY_EXTRACTION_SYSTEM},
        {
            "role": "user",
            "content": ENTITY_EXTRACTION_USER.format(
                source_file=source_file, page=page, text=text
            ),
        },
    ]

    try:
        raw = chat_sync(messages, temperature=0.0, max_tokens=4096)
        result = _parse_json_response(raw)
        logger.debug(
            f"Extracted from {source_file} p{page}: "
            f"{len(result.get('error_codes', []))} error codes, "
            f"{len(result.get('models', []))} models"
        )
        return result
    except Exception as e:
        logger.error(f"Entity extraction failed for {source_file} p{page}: {e}")
        return _EMPTY


def merge_extractions(extractions: list[dict]) -> dict:
    """
    Merge multiple chunk-level extractions into one deduplicated dict.
    Used to build a full-document summary before graph upsert.
    """
    merged = {k: [] for k in _EMPTY}
    seen: dict[str, set] = {k: set() for k in _EMPTY}

    for extraction in extractions:
        for pl in extraction.get("product_lines", []):
            key = pl["name"]
            if key not in seen["product_lines"]:
                merged["product_lines"].append(pl)
                seen["product_lines"].add(key)

        for p in extraction.get("products", []):
            key = p["name"]
            if key not in seen["products"]:
                merged["products"].append(p)
                seen["products"].add(key)

        for m in extraction.get("models", []):
            key = m["model_number"]
            if key not in seen["models"]:
                merged["models"].append(m)
                seen["models"].add(key)

        for ec in extraction.get("error_codes", []):
            key = ec["code"]
            if key not in seen["error_codes"]:
                merged["error_codes"].append(ec)
                seen["error_codes"].add(key)

        for s in extraction.get("symptoms", []):
            key = s["description"]
            if key not in seen["symptoms"]:
                merged["symptoms"].append(s)
                seen["symptoms"].add(key)

        for r in extraction.get("resolution_steps", []):
            key = f"{r.get('error_code')}_{r.get('symptom')}_{len(r.get('steps', []))}"
            if key not in seen["resolution_steps"]:
                merged["resolution_steps"].append(r)
                seen["resolution_steps"].add(key)

    return merged
