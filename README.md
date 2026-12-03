# ReflexRAG

**A self-reflective and self-correcting RAG engine for corporate PDF knowledge bases.**

ReflexRAG implements a Self-RAG-inspired workflow using LangGraph, LangChain, NVIDIA NIM and FAISS. It decides whether to retrieve context, filters retrieved chunks, generates grounded responses, verifies factual support, revises unsupported answers, evaluates usefulness and rewrites queries within bounded loops. The original notebook targets NexaAI Solutions corporate documents. This is an orchestration implementation, not the original trained Self-RAG reflection-token model.

## Architecture

```mermaid
flowchart TD
    START([Start]) --> D[Decide retrieval]
    D -->|No| G[Direct generation]
    G --> END([End])
    D -->|Yes| R[Retrieve documents]
    R --> F[Grade relevance]
    F -->|No relevant chunks| X[Fallback]
    F -->|Relevant chunks| C[Generate from context]
    C --> S[Verify support]
    S -->|Fully supported| U[Assess usefulness]
    S -->|Unsupported; budget remains| V[Revise answer]
    V --> S
    S -->|Revision budget exhausted| X
    U -->|Useful| END
    U -->|Not useful; budget remains| Q[Rewrite query]
    U -->|Rewrite budget exhausted| X
    Q -->|Allowed rewrite| R
    Q -->|Limit exceeded| X
    X --> END
```

See [architecture details](docs/architecture.md) for the module map, state and routing behavior.

## Tech stack

| Component | Technology |
| --- | --- |
| Orchestration | LangGraph |
| Prompts and document abstractions | LangChain |
| Chat model (notebook default) | `nvidia/nemotron-3.5-super-vl-120b-a12b` |
| Embeddings (notebook default) | `nvidia/nemotron-3.5-embed-8b` |
| Vector store | FAISS (in memory) |
| PDF parsing | PyPDFLoader / pypdf |
| Structured output | Pydantic |
| Automated tests | pytest + GitHub Actions |

## Quick start

Use Python 3.11 (recommended) and run these commands from the repository root. Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
python -m pip install -e . --no-deps
```

For macOS/Linux, activate with `source .venv/bin/activate` instead.

1. If `.env` is absent after cloning, copy `.env.example` to `.env` (`Copy-Item .env.example .env` in PowerShell, `cp .env.example .env` on macOS/Linux).
2. Set `NVIDIA_API_KEY` to your **new** NVIDIA API key. Never commit it. The notebook's embedded key must be revoked/rotated before use.
3. Put your PDFs in `data/`. Nested directories and uppercase `.PDF` extensions are supported. Private data is ignored by Git by default; `data/.gitkeep` preserves the folder.
4. Run a question:

```bash
python main.py "How many employees does NexaAI have and where is the headquarters?" --json
python main.py "Do NexaAI plans include a free trial? If yes, how many days?" --json
```

The `--json` flag includes evidence, support/usefulness assessments and retry counters. `--verbose` enables node traces (these may contain document text and queries; use only in trusted environments).

The FAISS index is built in memory on startup; `ReflexRAG.ask()` can be called repeatedly on a single initialized instance. PDF loading and indexing must succeed even for direct-generation queries in this implementation. No source PDFs are bundled. Real answers depend on your PDFs and model behavior; model availability, API access and structured-output support must be confirmed with a live run. The default prompts are company-specific; adjust `core/prompts.py` for another organization. Extracted PDF chunks and questions are sent to NVIDIA endpoints during live execution; use documents you are authorized to send.

## Configuration

| Variable | Default |
| --- | --- |
| `DATA_DIR` | `data` |
| `CHUNK_SIZE` | 600 characters |
| `CHUNK_OVERLAP` | 150 characters |
| `TOP_K` | 3 |
| `TEMPERATURE` | 1 |
| `MAX_COMPLETION_TOKENS` | 1024 |
| `MAX_RETRIES` | 2 answer revisions per request |
| `MAX_REWRITES` | 2 rewritten retrieval attempts per request |

Model identifiers and endpoint URL are also configurable in `.env`. Dependency ranges are provided, not a verified lockfile.

## Tests

```bash
python -m pytest -q
```

- `tests/test_1.py`: original successful retrieval question; checks answer, evidence, support and usefulness.
- `tests/test_2.py`: original free-trial question; checks the no-relevant-document fallback.

Both are deterministic mocked graph tests with no API keys or PDFs required. They do not verify real model quality, PDF parsing, FAISS indexing or the correction loops. Test real behavior with the two CLI commands above. The notebook's second recorded execution took the no-relevance fallback, not the revision loop.

## Publish to GitHub

Create an empty GitHub repository named `reflex-rag`, then run:

```bash
git init
git add .
git status
git diff --cached --name-only
git commit -m "Initial commit: modular self-correcting RAG engine"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/reflex-rag.git
git push -u origin main
```

Verify `.env` and private PDFs are not staged. GitHub Actions runs the mocked graph tests on pushes and pull requests. The `.git` directory is generated locally by Git; do not upload it or the original notebook containing credentials. No software license is included; choose one explicitly if you want to grant reuse rights.
