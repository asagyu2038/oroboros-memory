<p align="center">
  <br/>
  ◯ ─────────── ◯
  <br/><br/>
  <strong>O U R O B O R O S — M E M O R Y</strong>
  <br/><br/>
  ◯ ─────────── ◯
  <br/>
</p>

<p align="center">
  <strong>The serpent remembers every loop.</strong>
  <br/>
  <sub>A semantic memory extension for Ouroboros — embeds and persists session artifacts so past context informs future builds.</sub>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License"></a>
  <img src="https://img.shields.io/badge/python-≥3.10-blue" alt="Python">
  <img src="https://img.shields.io/badge/tests-806%20passed-brightgreen" alt="Tests">
  <img src="https://img.shields.io/badge/coverage-85%25-yellow" alt="Coverage">
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#why">Why</a> ·
  <a href="#how-it-works">How</a> ·
  <a href="#tools">Tools</a> ·
  <a href="#architecture">Architecture</a>
</p>

---

> *The serpent that forgets its past is doomed to re-question what it already knows.*

Ouroboros is brilliant at clarifying requirements and evolving specs. But each session starts from scratch — past interviews, seeds, runs, and evaluations vanish when the conversation ends.

**ouroboros-memory** fixes this. It embeds session artifacts into a local vector database and recalls them semantically, so future loops build on everything that came before.

---

## Why

Every Ouroboros session produces valuable artifacts:

```
Interview  →  Hidden assumptions uncovered
Seed       →  Crystallized specifications
Run        →  Implementation decisions & patterns
Evaluate   →  Verification results & feedback
```

Without memory, session 10 has no idea what sessions 1–9 discovered. You re-ask the same questions. Re-discover the same constraints. Re-learn the same lessons.

With memory:

```
Session 1:  "What IS a task?" → {Task, Priority, Status, DueDate}
Session 5:  recall_context("task model")
            → Returns Session 1's ontological discovery
            → No need to re-derive what was already settled
```

**The loop accelerates because the serpent remembers.**

---

## Quick Start

**Step 1 — Install:**
```bash
uv pip install ouroboros-memory
```

**Step 2 — Configure Claude Code:**
```bash
ouroboros-memory install
```

This does two things:
- Adds the MCP server entry to `~/.claude/settings.json`
- Adds usage rules to your project's `CLAUDE.md`

**Step 3 — Set your embedding API key:**
```bash
export VOYAGE_API_KEY="your-voyage-ai-key"
```

**Step 4 — Use it:**
```
# Inside a Claude Code session, after an Ouroboros run:
store_session           # Embed & persist the current session
recall_context "auth"   # Semantic search across all past sessions
```

<details>
<summary><strong>What just happened?</strong></summary>

```
store_session  →  Chunked 4 phase artifacts (interview, seed, run, evaluate)
               →  Embedded each chunk via Voyage AI (voyage-4)
               →  Persisted to ~/.ouroboros-memory/memory.db

recall_context →  Embedded the query "auth"
               →  Cosine similarity search across all stored chunks
               →  Returned top-5 most relevant memories
               →  (Also auto-stored any unstored sessions it found)
```

</details>

---

## How It Works

### The Memory Pipeline

```
Ouroboros Session          ouroboros-memory           Vector DB
┌──────────────┐     ┌─────────────────────┐     ┌──────────┐
│  interview   │────▶│  chunk (semantic)    │────▶│          │
│  seed        │────▶│  embed (voyage-4)    │────▶│  SQLite  │
│  run         │────▶│  persist (metadata)  │────▶│  + vec   │
│  evaluate    │────▶│                      │────▶│          │
└──────────────┘     └─────────────────────┘     └──────────┘
                              │
                     ┌────────┴────────┐
                     │  Lazy Store     │
                     │  Auto-captures  │
                     │  unstored       │
                     │  sessions on    │
                     │  recall         │
                     └─────────────────┘
```

### Chunk-Level Embedding

Artifacts aren't embedded as monoliths. Each phase is **chunked** by semantic boundaries — markdown headings, YAML keys, paragraph breaks — then each chunk gets its own embedding vector. This means recall finds the *specific paragraph* that's relevant, not a 2000-line dump.

```
Interview (1500 words)
  → Chunk 1: "Requirements discussion" (embedded)
  → Chunk 2: "Auth constraints"       (embedded)
  → Chunk 3: "Data model decisions"   (embedded)

recall_context("authentication")
  → Returns Chunk 2 with score 0.92
```

### Lazy Store

You don't have to remember to call `store_session`. When `recall_context` runs, it checks for any completed-but-unstored sessions and stores them automatically before searching. **No session is ever lost.**

### Hybrid Search

Recall isn't just vector similarity. It filters by:
1. **Project path** (git root) — only memories from *this* project
2. **Type filter** — narrow to just interviews, or just evaluations
3. **Semantic similarity** — cosine distance against your query

---

## Tools

7 MCP tools, all available inside Claude Code sessions:

| Tool | What It Does |
|:-----|:-------------|
| `store_session` | Embed & persist 4 phase artifacts from a completed session |
| `recall_context` | Semantic search across all stored memories |
| `forget` | Delete memories by session, by project, or wipe all |
| `list_sessions` | View stored sessions with metadata |
| `status` | Storage metrics: session counts, DB size, last stored |
| `insights_digest` | Parse `/insights` reports → store friction patterns |
| `apply_claude_md_suggestions` | Apply approved CLAUDE.md improvements |

### store_session

```
store_session
  project_path: auto-detected from git root
  session_id:   auto-selects latest completed session
  artifacts:    interview, seed, run, evaluate (4 phases)
```

Reads from the Ouroboros database (read-only), chunks each artifact, embeds via Voyage AI, and persists to the memory database. Idempotent — re-running skips already-stored phases.

### recall_context

```
recall_context
  query:        "authentication middleware"
  type_filter:  "interview"    (optional)
  top_k:        5              (default)
```

Returns the top-k most semantically similar chunks, filtered by project and optionally by phase type.

### insights_digest

Parses friction patterns from Ouroboros `/insights` reports and stores them as `type=insight` memories. Also generates CLAUDE.md improvement suggestions that require explicit user approval before being applied.

---

## Architecture

```
src/ouroboros_memory/
├── server.py              MCP server entry point (stdio mode)
├── models.py              Single Memory table with MemoryType enum
├── db.py                  SQLite + sqlite-vec engine management
├── embedder.py            Voyage AI (voyage-4) client
├── chunker.py             Semantic text chunking
├── chunking.py            Phase-aware chunking strategies
├── pipeline.py            Chunk → embed → persist pipeline
├── lazy_store.py          Auto-store unstored sessions on recall
├── ouroboros_reader.py    Adaptive read-only Ouroboros DB reader
├── insights_parser.py     /insights report parser
├── installer.py           settings.json MCP entry management
├── cli/
│   ├── __init__.py        CLI entry point (install/uninstall/serve)
│   ├── claude_md.py       CLAUDE.md rule management
│   └── cleanup.py         Storage purge utilities
└── tools/
    ├── store_session.py   Store session artifacts
    ├── recall.py          Semantic recall with hybrid search
    ├── forget.py          Memory deletion
    ├── list_sessions.py   Session metadata queries
    ├── status.py          Storage statistics
    ├── insights_digest.py /insights report processing
    └── suggest_claude_md.py  CLAUDE.md approval flow
```

### Data Model

One table. Five types. Chunk-level granularity.

```sql
CREATE TABLE memory (
    id            TEXT PRIMARY KEY,   -- UUID v4
    session_id    TEXT NOT NULL,      -- Ouroboros session reference
    project_path  TEXT NOT NULL,      -- Git root path
    type          TEXT NOT NULL,      -- interview|seed|run|evaluate|insight
    content       TEXT NOT NULL,      -- Raw chunk text
    embedding     TEXT,               -- JSON-serialized float vector
    metadata      TEXT,               -- JSON metadata (timestamps, etc.)
    created_at    DATETIME NOT NULL   -- ISO 8601
);
```

Indexes: `(project_path, type)` for hybrid search, `(session_id, type)` for session lookups.

### Key Design Decisions

| Decision | Rationale |
|:---------|:----------|
| **Standalone extension** | No Ouroboros source modification required |
| **Read-only DB access** | Reads from Ouroboros DB, never writes to it |
| **Local SQLite + sqlite-vec** | No external database server needed |
| **Voyage AI embeddings** | High-quality embeddings via `VOYAGE_API_KEY` |
| **Chunk-level, not session-level** | Precise recall of specific paragraphs |
| **Lazy store pattern** | Guaranteed capture — no manual step required |
| **Sentinel markers in CLAUDE.md** | Idempotent section updates, never duplicates |

---

## CLI

```bash
ouroboros-memory install     # Add MCP server + CLAUDE.md rules
ouroboros-memory uninstall   # Remove everything cleanly
ouroboros-memory serve       # Start MCP server manually (stdio)
```

### Uninstall Options

```bash
ouroboros-memory uninstall --dry-run   # Preview what would be removed
ouroboros-memory uninstall --purge     # Also delete vector DB and cache
ouroboros-memory uninstall -y          # Skip confirmation prompt
```

---

## Configuration

| Environment Variable | Required | Description |
|:---------------------|:--------:|:------------|
| `VOYAGE_API_KEY` | Yes | Voyage AI API key for embeddings |
| `OUROBOROS_DB_PATH` | No | Custom path to Ouroboros SQLite database |
| `OUROBOROS_MEMORY_DIR` | No | Custom storage directory (default: `~/.ouroboros-memory/`) |

---

## Development

```bash
# Clone and install dev dependencies
git clone https://github.com/Q00/ouroboros-memory.git
cd ouroboros-memory
uv sync --extra dev

# Run tests
uv run pytest

# Lint & type check
uv run ruff check src/ tests/
uv run mypy src/

# Build
uv build
```

### Test Stats

```
806 tests · 85% coverage · 26 source modules · 28 test modules
All external dependencies mocked (Voyage AI, Ouroboros DB)
```

---

## How It Integrates with Ouroboros

ouroboros-memory is designed to work alongside [Ouroboros](https://github.com/Q00/ouroboros) without modifying it:

```
┌─────────────────────────────────────────────┐
│              Claude Code Session             │
│                                              │
│  ┌──────────────┐    ┌───────────────────┐  │
│  │  Ouroboros    │    │ ouroboros-memory   │  │
│  │              │    │                   │  │
│  │  interview ──┼───▶│  store_session    │  │
│  │  seed      ──┼───▶│  recall_context   │  │
│  │  run       ──┼───▶│  insights_digest  │  │
│  │  evaluate  ──┼───▶│  ...              │  │
│  │              │    │                   │  │
│  └──────────────┘    └───────────────────┘  │
│        │ (read-only)          │              │
│        ▼                      ▼              │
│  .ouroboros/db     ~/.ouroboros-memory/db    │
└─────────────────────────────────────────────┘
```

Ouroboros produces the artifacts. ouroboros-memory preserves and recalls them. Together, the serpent gains long-term memory.

---

## License

MIT

---

<p align="center">
  <sub>The serpent that remembers grows wiser with every loop.</sub>
</p>
