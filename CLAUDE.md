# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

- Install dependencies: `uv sync` (requires Python >=3.13 and `uv`; there is no `requirements.txt` or pip workflow — all dependency management goes through `uv` and `pyproject.toml`).
- Always run the server via `uv` (`uv run uvicorn ...` or `./run.sh`) — never invoke `pip` or a bare `python`/`uvicorn` directly; this project has no pip-based workflow.
- Run the app: `./run.sh`, or manually `cd backend && uv run uvicorn app:app --reload --port 8000`.
- App: `http://localhost:8000` · API docs: `http://localhost:8000/docs`.
- Requires a `.env` file in the repo root with `ANTHROPIC_API_KEY=...` (loaded by `backend/config.py` via `python-dotenv`; `backend/.env` is also gitignored if placed there instead).
- On Windows, use Git Bash to run `run.sh` and `uv` commands (per README).
- Code quality (dev tools in the `dev` dependency group, configured in `pyproject.toml` and `.flake8`):
  - `./scripts/format.sh` — auto-format: isort (imports) then black (code). Run before committing.
  - `./scripts/lint.sh` — check-only: isort/black `--check` plus flake8; exits non-zero on any issue.
  - `./scripts/check.sh` — full gate: `lint.sh` then `uv run pytest`.
- Tests: `uv run pytest` (tests in `backend/tests/`; `live`-marked tests skip without `ANTHROPIC_API_KEY`).

## Architecture

This is a RAG chatbot over plain-text course transcripts, with a FastAPI backend and a static (no-build-step) HTML/JS frontend.

**Request flow:** `frontend/script.js` → `POST /api/query` (`backend/app.py`) → `RAGSystem.query()` (`backend/rag_system.py`) → `AIGenerator.generate_response()` (`backend/ai_generator.py`), which calls Claude once with the `search_course_content` tool available. Claude decides whether the question needs retrieval; if so it calls the tool, `ToolManager` executes `CourseSearchTool.execute()` (`backend/search_tools.py`), which queries `VectorStore.search()` (`backend/vector_store.py`), and a second (tool-free) Claude call produces the final answer. This is a single fixed round-trip, not a general agentic loop — the system prompt also instructs Claude to make at most one search per query.

**Vector store has two separate ChromaDB collections** (`backend/vector_store.py`):
- `course_catalog` — one document per course (title as the ID), used only to resolve a loose/partial `course_name` string typed by Claude into an exact course title via semantic search (`_resolve_course_name`).
- `course_content` — the actual chunked lesson text, filtered by exact-match metadata (`course_title`, `lesson_number`) after the course name has been resolved.

Both collections share one `SentenceTransformerEmbeddingFunction` (model set in `config.py`).

**Document ingestion** (`backend/document_processor.py`) expects a specific plaintext structure (see files in `docs/`):
```
Course Title: <title>
Course Link: <url>
Course Instructor: <name>

Lesson 0: <lesson title>
Lesson Link: <url>
<lesson body text...>

Lesson 1: <lesson title>
...
```
Text is split into sentence-aware chunks (`chunk_text`) using `CHUNK_SIZE`/`CHUNK_OVERLAP` from `config.py`. Chunks are prefixed with lesson/course context before embedding (e.g. `"Lesson N content: ..."`) so a retrieved chunk is self-describing — but note the prefixing logic differs between the last lesson in a file and all earlier lessons, so don't assume uniform chunk formatting when debugging retrieval quality.

**Startup indexing:** `app.py`'s startup event calls `rag_system.add_course_folder("../docs")` automatically, resolved relative to `backend/`'s cwd. It's incremental — courses already present in `course_catalog` (matched by title) are skipped, so it won't duplicate on restart, and `clear_existing=False` by default.

**Session/history:** `SessionManager` (`backend/session_manager.py`) keeps conversation history in memory only (lost on restart), keyed by an auto-incremented `session_id`. History is capped at `MAX_HISTORY` exchanges and passed to Claude as a flattened text block prepended to the system prompt (not as structured multi-turn messages).

**Source citations:** `CourseSearchTool` stores the sources from its last search as instance state (`last_sources`), which `RAGSystem.query()` reads via `ToolManager.get_last_sources()` and resets after each call. This assumes one query in flight at a time per `RAGSystem` instance (there's a single shared instance in `app.py`) — a source of bugs if concurrent requests are ever an issue.

**Config is centralized** in `backend/config.py` (chunk size/overlap, `MAX_RESULTS`, `MAX_HISTORY`, Claude model name, embedding model name, Chroma path) — change tunables there rather than in individual modules.

**Frontend** (`frontend/`) is plain HTML/CSS/JS with no build step or framework, served directly by FastAPI's `StaticFiles` mount at `/`. It calls `/api/query` and `/api/courses` with relative URLs and renders answers as Markdown via `marked` (loaded from a CDN in `index.html`).
