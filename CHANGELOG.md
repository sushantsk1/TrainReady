# Changelog

All notable changes to this project will be documented in this file.

## 0.1.0 - Unreleased

- Initial v1.0 implementation of `trainready`:
  - Streaming dataset ingestion for JSONL, JSON arrays, CSV, and optional Parquet.
  - Structural normalization, exact duplicate, repeated prompt, and split leakage checks.
  - Optional MinHash/LSH lexical near-duplicate and near-split-leakage detection (`[near]`).
  - Optional model-aware tokenizer/chat-template preflight, native generation mask inspection,
    causal target retention analysis, and cross-model comparison (`[model]`).
  - Safe canonical JSONL cleaning (`clean`), single-row inspection (`inspect`), static HTML/JSON
    reports, and Rich terminal output.
