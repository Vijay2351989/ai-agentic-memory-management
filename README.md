# AI Agentic Memory Management

An efficient agentic memory management system for LLMs, built with **DSPy**, **Qdrant**, and **Redis**. It gives chatbots persistent, user-scoped long-term memory and bounded short-term context — without unbounded token growth.

## How It Works

The system separates memory into two layers, each managed independently:

### Short-Term Context (Redis + Summarization)

Conversation history is persisted in Redis per user with a configurable TTL (default 5 hours). Every 5 turns, a **summarizer agent** compacts the oldest messages into a concise summary, preserving key user info and recent context. This keeps the transcript bounded so the LLM never receives an ever-growing conversation window.

### Long-Term Memory (Qdrant Vector DB + Memory Extractor)

Before summarization, a **memory extractor agent** analyzes the conversation chunk and decides what to persist in the vector database. It uses a ReAct agent with four tools:

- **ADD** — store new facts as vector-embedded memories
- **UPDATE** — enrich existing memories with richer detail
- **DELETE** — remove outdated or redundant memories
- **NOOP** — skip when memory is already accurate

These memories are then available to the chatbot via a **semantic search tool** that retrieves relevant context from the vector DB on demand.

### Response Generation

The response generator is a ReAct agent focused solely on answering the user's question. It receives the (bounded) transcript and can optionally call a `fetch_similar_memories` tool to pull relevant long-term memories from Qdrant. It never concerns itself with memory management — that happens independently.

### End-to-End Flow

```
User Input
  -> Response Generator (with memory search tool) -> Answer
  -> Every 5 turns:
       1. Memory Extractor -> Save to Qdrant (ADD/UPDATE/DELETE/NOOP)
       2. Summarizer -> Compact transcript
       3. Save to Redis
```

## Project Structure

```
main.py                     # Entry point
mem/
  response_generator.py     # ReAct agent for chat responses + memory search tool
  update_memory.py          # ReAct agent for memory extraction (ADD/UPDATE/DELETE/NOOP)
  summarizer.py             # Conversation compaction every 5 turns
  chat_history.py           # Redis-backed transcript persistence with TTL
  vectordb.py               # Qdrant vector DB operations
  generate_embeddings.py    # OpenAI embedding generation (text-embedding-3-small, 64d)
```

## Getting Started

### Prerequisites

- Python 3.10+
- [uv](https://docs.astral.sh/uv/) for package management
- Qdrant instance (cloud or local via Docker)
- Redis instance running locally
- OpenAI API key

### Installation

```bash
git clone https://github.com/Vijay2351989/ai-agentic-memory-management.git
cd ai-agentic-memory-management
uv sync
```

### Environment Setup

Create a `.env` file in the project root:

```env
OPENAI_API_KEY=your_openai_key

QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key

REDIS_HOST=localhost
REDIS_PORT=6379
REDIS_USERNAME=your_redis_username
REDIS_PASSWORD=your_redis_password
```

### Initialize Qdrant Collection

```bash
uv run python -m mem.vectordb
```

### Run the Chatbot

```bash
# Default user_id (1)
uv run main.py

# Specify a user_id (must be an integer, all memories are user-scoped)
uv run main.py 2
```

## Key Design Decisions

- **Async throughout** — all vector DB, Redis, and LLM calls are async for efficient concurrency
- **DSPy ReAct agents** — structured tool-calling for both response generation and memory management
- **Decoupled concerns** — the response generator never manages memory; the memory extractor never generates responses
- **Bounded context** — summarization prevents unbounded transcript growth while preserving essential information
- **TTL on transcripts** — Redis keys expire after 5 hours, preventing stale session data from accumulating

## License

See the [LICENSE](LICENSE) file for details.
