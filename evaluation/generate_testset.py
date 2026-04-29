"""
Generate synthetic Q&A test cases from indexed document chunks.
Run AFTER documents are ingested.

Usage:
    python -m evaluation.generate_testset --output evaluation/test_cases/testset.json
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from neo4j import GraphDatabase
from backend.config import settings
from backend.llm.client import chat_sync
from backend.llm.prompts import SYNTHETIC_QA_SYSTEM, SYNTHETIC_QA_USER
import re


def fetch_sample_chunks(driver, limit: int = 50) -> list[dict]:
    with driver.session() as session:
        result = session.run(
            """
            MATCH (c:DocumentChunk)-[:SOURCED_FROM]->(d:Document)
            WHERE size(c.text) > 200
            RETURN c.chunk_id AS chunk_id, c.text AS text,
                   c.source_file AS source_file, c.page AS page
            ORDER BY rand()
            LIMIT $limit
            """,
            limit=limit,
        )
        return [dict(r) for r in result]


def generate_qa_for_chunk(chunk: dict) -> list[dict]:
    messages = [
        {"role": "system", "content": SYNTHETIC_QA_SYSTEM},
        {
            "role": "user",
            "content": SYNTHETIC_QA_USER.format(
                source_file=chunk["source_file"], text=chunk["text"]
            ),
        },
    ]
    raw = chat_sync(messages, temperature=0.3, max_tokens=1024)
    cleaned = re.sub(r"```(?:json)?\s*", "", raw).strip().rstrip("```").strip()
    try:
        data = json.loads(cleaned)
        cases = data.get("test_cases", [])
        for case in cases:
            case["source_chunk_id"] = chunk["chunk_id"]
            case["source_file"] = chunk["source_file"]
        return cases
    except json.JSONDecodeError:
        return []


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="evaluation/test_cases/testset.json")
    parser.add_argument("--chunks", type=int, default=30, help="Number of chunks to sample")
    args = parser.parse_args()

    driver = GraphDatabase.driver(
        settings.neo4j_uri, auth=(settings.neo4j_user, settings.neo4j_password)
    )

    print(f"Fetching {args.chunks} sample chunks...")
    chunks = fetch_sample_chunks(driver, limit=args.chunks)
    print(f"Got {len(chunks)} chunks. Generating Q&A pairs...")

    all_cases = []
    for i, chunk in enumerate(chunks):
        print(f"  [{i+1}/{len(chunks)}] {chunk['source_file']} p.{chunk['page']}")
        cases = generate_qa_for_chunk(chunk)
        all_cases.extend(cases)
        print(f"    → {len(cases)} test cases generated")

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(all_cases, f, indent=2)

    print(f"\nDone. {len(all_cases)} test cases saved to {output_path}")
    driver.close()


if __name__ == "__main__":
    main()
