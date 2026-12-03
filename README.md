# RAG Evaluation Framework

[![PyPI](https://img.shields.io/pypi/v/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![Python](https://img.shields.io/pypi/pyversions/rag-evaluation-framework.svg)](https://pypi.org/project/rag-evaluation-framework/)
[![CI](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/buhozurdo/rag-evaluation-framework/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/rag-evaluation-framework.svg)](LICENSE)

**A lightweight, typed Python framework for evaluating, benchmarking,
and regression-testing Retrieval-Augmented Generation (RAG) systems.
Provides deterministic retrieval metrics, LLM-based generation evaluation,
reproducible benchmarks, and configurable CI/CD quality gates — without
locking you into any LLM provider.**

---

## Overview

RAG Evaluation Framework provides a modular evaluation layer for measuring
the quality, reliability, and consistency of Retrieval-Augmented Generation
systems.

It separates evaluation from RAG implementation, allowing different
pipelines, retrieval strategies, embedding models, and LLM providers to be
evaluated through a common set of contracts and metrics.

### Core Capabilities

- **Retrieval Evaluation:** Recall@K, Precision@K, MRR, and NDCG.
- **Generation Evaluation:** Faithfulness and Answer Relevancy.
- **Golden Datasets:** Versionable evaluation datasets with expected results.
- **Regression Testing:** Compare evaluation runs and detect quality degradation.
- **Quality Gates:** Configurable thresholds for automated CI/CD validation.
- **Provider Agnostic:** Integrate different LLM providers through adapters.