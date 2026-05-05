# Day 19 - Lightweight GraphRAG Lab

This project implements a lightweight version of the Day 19 lab using `NetworkX` instead of Neo4j so the full pipeline can run locally with minimal setup.

## What is included

- `data/tech_company_corpus.json`: small synthetic Tech Company Corpus used for the lab
- `data/benchmark_questions.json`: 20 benchmark questions
- `main.py`: builds the graph, runs Flat RAG vs GraphRAG, exports results
- `outputs/benchmark_results.csv`: comparison table after running the script
- `outputs/knowledge_graph.png`: graph screenshot artifact
- `outputs/report.md`: short analysis summary

## Pipeline

1. Load the Tech Company Corpus.
2. Convert company facts into triples.
3. Build a knowledge graph with `NetworkX`.
4. Answer queries with 2-hop graph traversal.
5. Build a Flat RAG baseline using lexical retrieval over raw text.
6. Run 20 benchmark questions and compare both systems.

## Run

```bash
python3 main.py
```

## Why this approach

- Lightweight and easy to demo
- No database setup required
- Still satisfies the lab requirements:
  - graph construction
  - multi-hop querying
  - Flat RAG vs GraphRAG comparison
  - graph visualization artifact
  - short cost/time analysis

## Assumption

The original `Tech Company Corpus` dataset was not provided in the workspace, so this submission uses a compact synthetic corpus focused on major tech companies to demonstrate the full GraphRAG workflow.
# Day19-2A202600465-DongManhHung
