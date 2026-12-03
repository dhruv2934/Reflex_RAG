# Architecture and notebook migration

| Layer | Modules | Responsibility |
| --- | --- | --- |
| Entry point | `main.py` | CLI and optional JSON output |
| Pipeline | `pipeline.py` | Initialize dependencies, invoke graph with fresh state |
| Configuration | `config.py`, `logger.py` | Environment values and local logging |
| Retrieval | `retrieval/` | PDF pages, chunks, in-memory FAISS retriever |
| AI core | `core/` | Model factories, five structured-output schemas, prompt templates |
| Workflow | `workflow/` | Typed state, five conditional routers, compiled graph |
| Nodes | `nodes/` | Ten separately injectable node functions |

## Node migration map

| Notebook cell (1-based) | Definition | Destination |
| --- | --- | --- |
| 2, 6 | Installation/model initialization | requirements, config, core, retrieval |
| 3–5 | PDF loading, inspection and splitting | retrieval modules, logging |
| 7 | GraphState | workflow/state.py |
| 8 | decide_retrieval | nodes/retrieval_decision.py |
| 9 | generate_direct | nodes/direct_generation.py |
| 10 | retrieve_documents | nodes/document_retrieval.py |
| 11 | is_relevant | nodes/relevance_grader.py |
| 12 | route_after_decide | workflow/routing.py |
| 13 | generate_from_context | nodes/context_generation.py |
| 14 | is_supported | nodes/support_verifier.py |
| 15 | assess_usefulness | nodes/usefulness_grader.py |
| 16 | rewrite_question | nodes/query_rewriter.py |
| 17 | revise_answer | nodes/answer_reviser.py |
| 18–20 | Other routers and fallback | workflow/routing.py, nodes/fallback.py |
| 21 | graph wiring | workflow/graph.py |
| 22–23 | test queries | tests/test_1.py, tests/test_2.py |

Original prompts and Pydantic schemas are centralized in `core/`. State field names are retained. Document metadata is retained, but evidence is extracted text, not verified page-level citations. LLM support judgments are not guarantees of factual accuracy.

## Deliberate changes

- Remove embedded credentials and notebook install commands; use environment configuration and dependencies.
- Replace `/media` with configurable repository-relative `data/`. Validate missing or empty PDFs and support nested directories.
- Replace global dependencies with explicit injection. Build graph and index once per pipeline instance.
- Replace prints with configurable logging. Notebook previews are not executed.
- Fix query rewrite off-by-one: the second rewrite reaches retrieval; a pre-rewrite guard prevents a third call. Revision count remains cumulative across a request.
- Clear obsolete support and evidence fields on fallback; preserve the original no-relevant-documents branch.
- Initialize fresh state per query and configure graph recursion limits.
- Convert the two notebook demonstrations into deterministic mocked pytest assertions. The free-trial example did not exercise either correction loop.

PDFs are parsed locally, embedded through NVIDIA and indexed in memory. Retrieved context is sent to the configured chat endpoint. No persistent index, reranker, web search, API server or UI has been added.
