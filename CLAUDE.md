# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

A memory-enabled chatbot built from scratch using **DSPy** (ReAct agents, structured outputs) and **Qdrant** (vector similarity search). Implements core Mem0 features: persistent, user-scoped, category-tagged long-term memory for LLMs.

## Commands

```bash
# Install dependencies
uv sync

# Initialize Qdrant collection (required before first run)
uv run python -m mem.vectordb

# Run the chatbot (custom DSPy implementation)
uv run main.py            # default user_id=1
uv run main.py <user_id>  # user_id must be an integer

# Run the basic mem0 library chatbot (requires MEM0_API_KEY)
uv run python basic_mem0_chatbot.py
```

No test suite exists in this project.

## Architecture

The system follows this flow: **User Input -> Search Memories -> Generate Response -> Update Memory -> Display Response**

### `mem/` module

- **`response_generator.py`** — Main chat loop. Uses a `dspy.ReAct` agent (`ResponseGenerator` signature) that can call `fetch_similar_memories` as a tool to search Qdrant before generating a response. Decides whether the interaction warrants saving a new memory.
- **`update_memory.py`** — A second `dspy.ReAct` agent (`UpdateMemorySignature`) that receives recent messages + existing similar memories, then decides which tool to call: `add_memory`, `update`, `delete`, or `noop`. This is called only when the response generator flags `save_memory=True`.
- **`vectordb.py`** — Async Qdrant client wrapper. Handles collection creation, upsert, search (with user_id + optional category filtering), deletion, and category faceting. All memories live in a single `"memories"` collection.
- **`generate_embeddings.py`** — Thin async wrapper around OpenAI's `text-embedding-3-small` (64 dimensions).

### Key design details

- All vector/DB operations are async (`AsyncQdrantClient`, `asyncio`).
- Both ReAct agents use `gpt-5-mini` with `reasoning_effort="minimal"` and `temperature=1`.
- Memory search uses a score threshold of 0.1 and returns max 2 results.
- The full in-session transcript is passed to the LLM each turn (no summarization).
- DSPy caching is explicitly disabled (both disk and memory).
- `basic_mem0_chatbot.py` is a standalone script using the hosted Mem0 API — independent from the `mem/` module.

## Environment Variables

- `OPENAI_API_KEY` — Required for both implementations.
- `MEM0_API_KEY` — Only needed for `basic_mem0_chatbot.py`.

The Qdrant cloud URL and API key are currently hardcoded in `mem/vectordb.py`.
