# Changelog

All notable changes to agentu will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [2.13.0] - 2026-12-11

### Added

- **FreeHand Minimal Harness (`agentu.runtime.freehand`)**: Added `FreehandAgent`, `FreehandConfig`, `FreehandMeter`, `FreehandTranscript`, `FreehandResult`, `FREEHAND_SYSTEM_PROMPT`, and the one-line `freehand()` helper (inspired by Microsoft FreeHand, arXiv:2612.02442):
  - ~175-word purely descriptive system prompt with zero workflow prescriptions.
  - Single `bash(command, timeout)` interface with model-chosen per-command timeout (up to `max_timeout=1800s`) and automatic disk spill (`outputs/`) for oversized outputs.
  - Self-editable `transcript.json` context with SHA-256 change detection and automatic rollback to `.state/transcript.last_good.json` on invalid JSON/schema edits.
  - Live one-line `[meter]` footer appended after every tool turn (turn, context %, cumulative tokens, cost, elapsed time, and self-pruned token savings).
- **Reproducible FreeHand Benchmark (`bench/eval_freehand.py`)**: Evaluates FreeHand vs a preset multi-tool harness across 4 real-execution tasks (`long_running_job`, `large_filing_parsing`, `batch_file_transform`, `context_self_pruning`), measuring `4/4` pass with `-73.1%` tool calls (`26 → 7`), `-96.6%` cumulative input tokens (`261,585 → 8,811`), and `-95.9%` cost (`$0.7953 → $0.0323`).

### Fixed

- **`ClaudeDriver` Claude 5.x & Parallel Tool Results**: Merged consecutive `role="tool"` messages into a single Anthropic `user` message with multiple `tool_result` blocks (fixing `400` errors on parallel tool calls) and omitted the deprecated `temperature` parameter on Claude 5.x / Fable models (`claude-sonnet-5-5`, etc.).
- **`OllamaDriver` Native Tool Calling**: Passed `tools` into Ollama `/api/chat` requests and parsed returned `message.tool_calls` instead of returning `[]`, enabling `FreehandAgent` and tool-calling agents across all four drivers.

## [2.12.0] - 2026-11-24

### Added

- **Cloudflare Python Workers (Pyodide) Native Transport (`FetchClientSession`)**: Added `FetchClientSession` / `FetchClientResponse` / `FetchStreamContent` in `agentu._core.http_compat`, automatically activating `pyodide.http.pyfetch` when running inside Cloudflare Python Workers (`sys.platform == "emscripten"`). All 4 `agentu` LLM drivers (`Gemini`, `Claude`, `OpenAI`, `Groq/DeepSeek`) and HTTP tools now run on Cloudflare's $0/month edge tier with zero external dependencies.
- **Zero-Cost Always-On Edge Runtime (`CloudflareAgentApp`)**: Added `agentu.CloudflareAgentApp`, `EdgeRequest`, and `EdgeResponse` (`agentu.runtime.cloudflare`) providing HMAC-SHA256 passcode gating (`HttpOnly; Secure; SameSite=Strict` cookies), `X-Robots-Tag: noindex` privacy headers, `/api/chat`, `/api/tools`, `/api/memory`, Meta WhatsApp Cloud API webhook handling (`/api/webhook/whatsapp`), and Cron Trigger support (`handle_scheduled`).
- **Zero-Filesystem Edge Memory (`InMemoryStorage`)**: Added `InMemoryStorage` in `agentu.memory.storage` with `export_json()` / `import_json()` for hydrating and persisting memory via Cloudflare KV or Durable Objects without local disk access.

## [2.11.1] - 2026-10-29

### Fixed

- Fixed static AST contract lifting (`_parse_contract_ast`) inside `python -c "..."` inline invocations on Python 3.10–3.12 (where `<string>` is not populated in `linecache`) by resolving the inline script AST via `sys.orig_argv`.

## [2.11.0] - 2026-10-29

### Added

- **Zero-Import Plain-Class Schemas & AST Contract Lifting**: `output_type` and `output_schema` now accept plain Python classes (`class Deal: pick: str; price: float`) with zero imports, inline dict shapes (`{"pick": str, "price": float}` hydrated into dot-and-dict `StructRecord`), `@dataclass`, and `TypedDict` alongside progressive Pydantic `BaseModel` duck-typing. Python `def check(self): assert ...` methods are statically parsed via `ast` to lift `minimum`, `maximum`, `exclusiveMinimum`, `exclusiveMaximum`, `minLength`, `maxLength`, `minItems`, `maxItems`, `enum`, and `pattern` directly into JSON Schema before the first LLM call, and report all violated assertions with live field values in a single self-correction turn.
- **Deterministic Pushdown Automaton JSON Healer (`heal_json`)**: Single-pass $O(n)$ stack repair automaton recovers markdown-fenced, prose-wrapped, commented (`//`, `/* */`), single-quoted, unquoted-key, Python-literal (`True`/`False`/`None`), trailing-comma, and `max_tokens`-truncated JSON locally (`100%` recovery across 24 defect classes in `30.5 µs` p50) before burning retry tokens, paired with `camelCase` ↔ `snake_case` alignment and Damerau-Levenshtein ($d \le 2$) typo diagnostics.
- **Fuzzy Fielded Okapi BM25F + Character 3-Gram Tool Discovery**: Upgraded `Agent._find_matching_tools` (`search_tools`) from raw substring word counting to `rank_tools_bm25f` ($k_1=1.5, b=0.75$) across `(name, parameters, description)` with camelCase/snake_case sub-tokenization, suffix stemming, and OOV-gated character 3-gram cosine (`96.7%` Recall@1 / `100%` Recall@3 / `0.983` MRR in `106.9 µs` on a 50-tool enterprise catalog vs `53.3%` naive word overlap).
- **Pure-Stdlib Async HTTP/1.1 + TLS + Chunked SSE Transport**: Added `StdlibClientSession` (`asyncio.open_connection` + `ssl`) with automatic progressive upgrade to `aiohttp` when installed (`pip install "agentu[http]"`).
- **Reproducible Empirical Benchmarks**: Added `bench/run_benchmarks.py` measuring malformed JSON recovery, 50-tool BM25F ranking accuracy/latency, and clean-room cold-start import footprint.

### Changed

- **True Zero Required Dependencies (`dependencies = []`)**: Removed `aiohttp` and `pydantic` from required core dependencies in `pyproject.toml` (`2.01x` faster cold-start import in clean environments); moved to optional `agentu[http]` and `agentu[pydantic]` extras and migrated `AgentConfig` and `JSONSchema` guardrails to pure stdlib.

### Fixed

- Fixed microsecond timestamp drift between `ShortTermMemory` and `LongTermMemory` during `Memory.remember()` when `importance >= 0.7`, ensuring `Memory.recall()` deduplicates dual-written entries deterministically.

## [2.10.1] - 2026-10-29

### Removed

- Removed `@tool`, sync `Agent.run()`, the dual-path native provider tool-calling loop, and the duplicate `docs/` simulator introduced in `2.10.0` — keeping `agentu` async-first (`await agent.infer()`), plain-function-based (`agent.with_tools([fn])` / `Tool(fn, ...)`), on a single unified harness pipeline (`evaluate_tool_use` + `codemode=True`), with a single interactive playground at `https://hemanth.github.io/agentu-codelab/`.

## [2.10.0] - 2026-10-29

### Added

- **Zero-Config Provider & Model Routing**: `Agent("bot", model=...)` now auto-wires native protocol drivers (`GeminiDriver`, `ClaudeDriver`, `OpenAIDriver`, `OllamaDriver`) for cloud model names (`gemini-*`, `claude-*`, `gpt-*`, `deepseek-*`) and `provider/model` specs (`openai/...`, `groq/...`, `deepseek/...`, `ollama/...`), with automatic API-key/base-URL env resolution and local-first fallback.
- **Native Provider Tool-Calling Loop + Rich JSON Schema Tools**: `Tool.to_json_schema()`, `Tool.to_openai_tool()`, and the new `@tool` decorator infer full JSON Schemas (including `Annotated` descriptions, Google/Sphinx docstrings, `Literal`, `Enum`, and nested Pydantic models) and execute multi-turn native function-calling round-trips across all four drivers.
- **Tools + `output_type` Composition**: `agent.with_tools([...]).infer("...", output_type=Model)` now executes tools first and synthesizes a validated Pydantic `InferResult[Model]` with both `.data` and `.tool_calls` preserved.
- **Unified `InferResult[T]` + PEP 561 Typing + Sync `agent.run()`**: Every `infer()` path (conversational, native tools, Code Mode, and structured output) returns a dict-compatible `InferResult`, backed by `@overload` signatures and `py.typed` for static IDE autocomplete, plus `agent.run()` for synchronous scripts.
- **Upgraded `agentu` CLI**: Added `agentu run "<prompt>"` (`--stream`, `--json`, `--agent`) and upgraded `agentu dev` to run inside a single persistent event loop with `/tools`, `/model`, `/stream`, `/history`, `/memory`, and `/clear`.

### Changed

- **Zero-Bloat Core Packaging & Lazy Module Exports**: Trimmed core install dependencies in `pyproject.toml` to just `aiohttp` and `pydantic` (moving `fastapi`/`uvicorn` to `agentu[serve]` and `ddgs` to `agentu[search]`), and converted `agentu.__init__` to PEP 562 lazy loading (`~8.5x` faster cold `import agentu`).
- **Docs & Playground**: Distilled `README.md` into a concise, copy-paste-runnable guide and rebuilt `docs/index.html` + `docs/flow-diagram.svg` with an interactive Harness Switchboard simulator and monochrome architecture blueprint.

### Fixed

- Fixed `agentu dev` creating and destroying a new `asyncio` event loop per prompt (which broke pooled driver HTTP sessions and live MCP connections).
- Fixed zero-tool `agent.infer("Hello")` returning `"No appropriate tool found"` instead of a direct conversational reply.
- Removed module-import-time `logging.basicConfig()` call in `agentu.mcp.tool` so importing MCP adapters never overrides host application logging.

## [2.9.1] - 2026-10-12

### Fixed

- **Structured Output & Typed Generics (`InferResult[T]`)**: `Agent.infer(..., output_type=Model)` and `output_schema` now return `InferResult[T]` instances that subclass `dict`, providing `.data` and `.structured` typed attribute access alongside 100% dictionary compatibility (`isinstance(res, dict)`).
- **Gemini API Key Security**: `GeminiDriver` now passes the API key via the `x-goog-api-key` HTTP header instead of the `?key=` URL query parameter, preventing secret keys from appearing in exception URLs or logs.
- **Explicit Multimodal Metadata Forwarding**: `GeminiDriver` and `ClaudeDriver` now preserve explicit media dict parameters (such as `{"type": "video", "url": "...", "processing": "agentic"}`) when converting content parts.
- **Driver Retry Policy**: `TransportMixin._raw_llm_call` no longer retries non-retryable 4xx HTTP errors (`400`, `401`, `403`, `404`) from provider drivers.
- **Non-Blocking Multimodal I/O**: `TransportMixin` offloads `build_content_parts` (local file reads, `markitdown`, and `youtube-transcript-api` calls) to `asyncio.to_thread` when `images` or `media` are provided.
- **Persistent Driver HTTP Sessions**: `BaseDriver` now pools and reuses a persistent `aiohttp.ClientSession` across turns with explicit `await driver.close()` lifecycle support.

## [2.9.0] - 2026-09-15

### Added

- Native single-image and batch image generation through OpenAI-compatible Images APIs.
- Non-destructive image saving with optional one-call `output_path` support.
- Injectable provider drivers for inference, structured output, multimodal input, and streaming.
- Native Gemini and Claude tool definitions, tool-call parsing, and tool-result round trips.

### Fixed

- Corrected the installed `agentu` CLI entry point and runtime version reporting.
- Included media and structured-output context in cache identity to prevent cross-request collisions.
- Aligned the minimum supported Python version and media dependencies on Python 3.10+.
- Made multimodal capability detection conservative and transport-aware.

### Changed

- Extracted LLM transport, retry, provider dispatch, and SSE handling from the core `Agent` class.

## [2.8.0] - 2026-09-02

### Added

- **Zero-Dependency Native LLM Drivers** (`agentu.drivers`):
  - `BaseDriver`, `OpenAIDriver`, `GeminiDriver`, `ClaudeDriver`, and `OllamaDriver`.
  - Direct REST protocol adapters for Google Gemini, Anthropic Claude Messages, and native Ollama without installing heavy provider SDK packages.
  - Automatic driver selection via `get_driver_for_model(model)` based on model identifier and environment keys.
- **Typed Generics (`Agent[T]` & `InferResult[T]`)**:
  - `InferResult[T]` provides typed `.data` and `.structured` properties with full IDE autocomplete while maintaining 100% dictionary access compatibility (`result["text_response"]`, `result["structured"]`).
- **Interactive Developer Console (`agentu dev`)**:
  - Fast interactive terminal debugging console for live agent testing, tool execution inspects, and prompt iterations.
  - Run via `agentu dev` or `agentu dev my_agent.py`.

## [2.7.1] - 2026-09-02

### Added

- **Capability-Aware Markdown Degradation**: Automatic fallback for models without native video/audio support (Claude, DeepSeek, Llama, Ollama text models).
  - Converts unsupported video links (YouTube, Vimeo, etc.) into Markdown transcripts and audio files into transcribed Markdown via `markitdown` or `youtube-transcript-api`.
  - Seamless fallback into prompt text so non-multimodal models can seamlessly inspect and reason about media attachments.
  - Custom media converters configurable via `agent.with_media_converter(fn)`.
  - New optional extra: `pip install "agentu[media]"` (`markitdown`, `youtube-transcript-api`).
  - Exports: `convert_media_to_markdown` and `detect_model_capabilities`.

## [2.7.0] - 2026-09-02

### Added

- **Multimodal Media Engine**: `media=[...]` is now the core multimodal engine in `agentu` supporting images, video, audio, and documents in a unified list.
  - **Zero-config Auto-detection**: Automatically classifies media inputs by file extension (`.png`, `.mp4`, `.mp3`, `.wav`, `.pdf`), known video/audio domains (YouTube, Vimeo, Loom, TikTok, SoundCloud, Spotify), or data URIs.
  - **Magic Byte Sniffing**: Header sniffing for local files and buffers without extensions (`PNG`, `JPEG`, `GIF`, `WEBP`, `ftyp`, `ID3`, `RIFF`, `%PDF-`).
  - **Explicit Dict Support**: Pass custom provider parameters like `{"type": "video", "url": "...", "processing": "agentic"}` or `{"type": "image", "url": "...", "detail": "high"}` directly.
  - **100% Backward Compatible**: `images=[...]` kwarg continues to work seamlessly on `infer()` and `stream()`.
  - **Exports**: `resolve_media` and `detect_media_kind` exported from top-level `agentu`.

## [2.6.0] - 2026-08-12

### Added

- **Durable Agents**: `agent.with_backend(durable=True)` enables crash-safe, resumable agent state.
  - `AgentLock` — single-writer file lock (`fcntl.flock`) ensuring only one instance of an agent runs at a time.
  - Auto-resume from checkpoint on `agent.start()`.
  - Auto-checkpoint before each tool call (write-ahead).
  - Default SQLite backend at `~/.agentu/agents/{name}.db` when no backend URL is provided.
  - Lock auto-releases on crash or `agent.stop()`.
- **Extended `CheckpointData`**: New `schedule_state` and `inbox_cursor` fields for full agent state snapshots.

## [2.5.6] - 2026-08-07

### Fixed

- **Python 3.9 Compatibility**: Lazy-initialize `asyncio.Semaphore` in `TaskQueue` (supersedes incomplete v2.5.5 PyPI upload that was missing this fix).

## [2.5.5] - 2026-08-07

### Fixed

- **Python 3.9 Compatibility**: Lazy-initialize all `asyncio` primitives (`Event`, `Queue`, `Semaphore`) in `Scheduler`, `MCPSSETransport`, and `TaskQueue` to avoid `RuntimeError: There is no current event loop` during synchronous construction.

## [2.5.4] - 2026-08-07

### Fixed

- **CI Dependencies**: Added `PyYAML` to `dev` dependencies in `pyproject.toml` and added a graceful `pytest.skip` guard in `test_memory_patterns.py` when PyYAML is not installed.

## [2.5.3] - 2026-08-07

### Fixed

- **MCP STDIO Transport**: Lazy-initialize `_read_lock` in `MCPSTDIOTransport` to avoid `RuntimeError: There is no current event loop` during synchronous instantiation under Python 3.9 & 3.10.

## [2.5.2] - 2026-08-06

### Changed

- **`with_plugins()`** — Promoted to the primary method for Agent Plugins, maintaining consistency with `with_tools()`, `with_skills()`, and `with_agents()`. Accepts single path or list of paths. `with_plugin()` remains as an alias.

## [2.5.1] - 2026-08-06

### Changed

- **`with_plugin()`** — Unified to accept either a single plugin path or a list of plugin paths (`Union[str, Path, List[str]]`), matching the pattern of `with_tools()` and `with_skills()`. `with_plugins()` remains as an alias.

## [2.5.0] - 2026-08-06

### Added

- **`with_plugin()` & `with_plugins()`** — Native support for the **Agent Plugins 1.0.0 specification** (backed by Google, Amazon, Microsoft, Cursor, OpenAI, Vercel). Automatically discovers `plugin.json` manifests, Agent Skills from `skills/*/SKILL.md` via `with_skills()`, and MCP servers from `mcp.json` via `with_mcp()`. Enforces path containment (§4.1) and zero-config component discovery.
- `PluginLoader` module (`agentu.plugin.loader.PluginLoader`) for parsing and validating Agent Plugin directory packages.
- 6 new unit tests in `test_plugin.py` covering manifest validation, component discovery, path containment, and multi-plugin loading.

## [2.4.0] - 2026-07-18

### Added

- **`with_agents()`** — give an orchestrator agent access to specialist agents as callable tools. Each child agent becomes a tool (`call_{name}`) that the LLM can invoke dynamically, enabling sequential, parallel, conditional, and looping workflows without a graph framework
- 11 new tests for agent delegation

## [2.3.1] - 2026-07-18

### Changed

- **README**: Expanded Memory section with structured extraction, consolidation, and inbox examples
- **README**: Added `with_consolidation()` and `with_inbox()` to API reference
- **Codelabs**: New `06_memory/` chapter with `always_on_memory.py` and `workspace_agent.py`
- **Codelabs**: Updated `01_basics/memory.py` to show auto-extraction alongside classic pattern

## [2.3.0] - 2026-07-18

### Added

- **Always-on memory patterns** (inspired by [Google's always-on-memory-agent](https://github.com/GoogleCloudPlatform/generative-ai/tree/main/gemini/agents/always-on-memory-agent)):
  - **Structured memory extraction** — `MemoryEntry` now carries `summary`, `entities`, `topics`, `source`, and `consolidated` fields. The LLM auto-extracts these on every `remember()` call by default. No manual tagging needed.
  - **Background consolidation** — `agent.with_consolidation(every=30)` runs a timer that reviews unconsolidated memories, finds cross-cutting patterns, and stores synthesized insights. Like the brain during sleep.
  - **Inbox file watcher** — `agent.with_inbox("./inbox")` polls a directory for new files, processes them via the agent, and moves them to `.processed/`. Workspace-configurable via `inbox.watch` in `agent.yaml`.
  - Auto-extraction skips `conversation`-type memories (chat turns don't need it)
  - Disable with `Agent(..., auto_extract_memory=False)` if you want raw storage
  - `consolidate_memories` tool injected automatically when consolidation is enabled
  - Workspace support: `inbox.watch`, `inbox.poll_interval` in `agent.yaml`
  - 14 new tests across 3 test classes


## [2.2.0] - 2026-07-16

### Added

- **Workspace — filesystem-first agent loading**
  - `Agent.from_workspace(".agentu/")` — load agent from a directory with `agent.yaml`
  - Tool discovery: drop `.py` files in `tools/`, public functions with docstrings become tools
  - Context loading: point at markdown files, they're added to the system prompt
  - System prompt: inline string or `file: ./prompt.md`
  - All `with_*()` chaining still works on top of workspace-loaded agents
  - `WorkspaceConfig` dataclass for parsed YAML configuration
  - `discover_tools()`, `load_context_files()`, `load_workspace()` public functions
  - 36 new tests across 5 test classes

## [2.1.0] - 2026-07-14

### Added

- **Write-ahead checkpointing for mid-tool-call crash recovery**
  - `session.enable_auto_checkpoint()` — checkpoint before each tool call
  - `CheckpointData.was_interrupted` property — detect mid-tool-call crashes on resume
  - `CheckpointData.pending_tool_calls` field — captures in-flight tool state
  - `SessionManager.resume()` exposes interrupted tool name and completed turns in metadata
  - SQLite schema auto-migration for `pending_tool_calls` column
  - WAL pattern: log intent before action, recover from the log
  - 12 new tests in `TestWriteAheadCheckpoint`

## [2.0.0] - 2026-07-06

### Changed

- **Architecture overhaul — god object decomposition**
  - Agent decomposed into 6 focused mixins: `MemoryMixin`, `StorageMixin`, `SandboxMixin`, `HooksMixin`, `ContextMixin`, `WorkflowMixin`
  - `agent.py`: 3,092 → 2,332 lines (25% reduction)
  - `with_vectors()` wired into `remember()` + `recall(semantic=True)`
  - `with_backend()` wired into `checkpoint()` + `resume()` + `serve()`
  - All `with_*()` methods return `Agent` for chaining
  - Fixed async vector backend crash inside event loops
  - Removed duplicate methods across mixins


## [1.20.0] - 2026-06-28

### Added

- **Loop Engineering** — three new primitives inspired by [Addy Osmani's loop engineering](https://addyosmani.com/blog/loop-engineering/):
  - **Scheduled Automations** (`agent.with_schedule()`): Run agents on interval or cron cadences with SQLite-persisted findings inbox. Supports `every=N` minutes, `cron="0 9 * * *"`, and Ralph mode scheduling.
  - **Sub-agents** (`agent.with_subagents()` / `agent.delegate()`): Define maker/checker agent roles from dicts or `.agents/` directory YAML/JSON configs. Built-in maker-checker delegation pattern with configurable correction loops.
  - **Worktree Isolation** (`agent.with_worktree()`): Git worktree management for parallel agent execution without file collisions. Auto-cleanup, branch naming, graceful non-git fallback.
- New `EventType` entries: `SCHEDULE_RUN`, `SCHEDULE_FINDING`, `DELEGATE_START`, `DELEGATE_REVIEW`, `WORKTREE_CREATE`, `WORKTREE_CLEANUP`.
- Lightweight built-in cron parser (zero external dependencies).
- 66 new tests covering all loop engineering features.

## [1.18.1] - 2026-05-18

### Fixed

- **Documentation**: Updated README to include details on the new Rationale Recording (ADR) feature.

## [1.18.0] - 2026-05-17

### Added

- **Rationale Recording**: First-class feature for agents to record architectural decisions and reasoning (ADRs).
- `EventType.RATIONALE` added to the observability pipeline with a new console icon (💡).
- `enable_rationale_recording` parameter in `Agent.__init__` to auto-inject the `record_rationale` tool.
- Rationale events are automatically persisted in SQLite memory as `memory_type="rationale"`.
- Added `rationale_demo.py` example to demonstrate reasoning workflows.

## [1.11.0] - 2026-03-02

### Added

- **Smart caching system** with semantic matching, tiered storage, and background sync
- **`Agent.with_cache(preset=...)`** fluent method with four presets:
  - `"basic"` — memory + SQLite (default, same as `cache=True`)
  - `"smart"` — memory + SQLite + local semantic matching
  - `"offline"` — memory + SQLite + filesystem + semantic + background sync
  - `"distributed"` — memory + Redis + API semantic matching
- **Pluggable storage backends** — `MemoryBackend`, `SQLiteBackend`, `RedisBackend`, `FilesystemBackend` via `CacheStorageBackend` protocol
- **Configurable embedding providers** — `LocalEmbedding` (sentence-transformers), `APIEmbedding` (OpenAI-compatible), `FakeEmbedding` (testing)
- **`SemanticIndex`** — cosine similarity search over cached prompts with configurable threshold (default 0.95)
- **`TieredCache`** — orchestrator with exact-match fast path, tier promotion, and optional semantic fallback
- **`CacheSync`** — background daemon that snapshots cache to disk on interval for offline/warm-start scenarios
- **Extended cache stats** — exact hits, semantic hits, misses, hit rate, per-tier hit counts, embedding count
- **Optional dependencies** — `pip install agentu[semantic]`, `agentu[redis]`, `agentu[cache-all]`
- 40+ new cache tests

### Example

```python
# Preset-based smart caching
agent = Agent("bot").with_cache(preset="smart")

# Offline mode with background sync
agent = Agent("bot").with_cache(preset="offline")

# Backward compatible
agent = Agent("bot", cache=True, cache_ttl=3600)
```

## [1.10.0] - 2026-02-06

### Added

- **Streaming inference** via `agent.stream()` — async generator that yields text chunks in real-time
- Internal `_stream_llm()` method using OpenAI-compatible SSE streaming (`stream: true`)
- Streaming integrates with memory, cache, observer, and conversation history
- 8 new streaming tests

### Example

```python
async for chunk in agent.stream("Explain quantum computing"):
    print(chunk, end="", flush=True)
```

## [1.9.0] - 2026-02-06

### Changed
- **Async MCP Transport**: Replaced `requests` + `threading` with `aiohttp` + `asyncio` for non-blocking MCP communication
- **Async Skill Fetching**: `load_skill()` and `_fetch_github_skill()` now async with `aiohttp`; concurrent loading via `asyncio.gather`
- **Async File I/O**: Checkpoint and prompt file operations wrapped with `asyncio.to_thread()` in workflow, ralph, and serve modules
- **LLM Session Reuse**: `_call_llm()` reuses a single `aiohttp.ClientSession` instead of creating one per call
- **Non-blocking Memory**: `memory.remember()` calls in `infer()` wrapped with `asyncio.to_thread()` to avoid blocking on SQLite
- **`with_mcp()`** and **`with_skills()`** are now async methods
- Removed `requests` from dependencies (replaced entirely by `aiohttp`)
- Updated Python version classifiers to 3.9-3.12

### Added
- `Agent.close()` method for proper async resource cleanup (LLM session + MCP connections)
- `_get_llm_session()` for lazy aiohttp session creation and reuse
- `[project.optional-dependencies] dev` with pytest, pytest-asyncio, httpx

### Fixed
- `Agent.recall()` now forwards `include_short_term` parameter to `Memory.recall()`
- `_match_skills()` improved with bidirectional keyword matching and stem-based matching (5+ char common prefix)

## [1.8.2] - 2026-01-20

### Added
- **Shorthand GitHub Skills**: Use `owner/repo/path` instead of full URLs
  - `with_skills(["hemanth/agentu-skills/pdf-processor"])`
  - Branch support: `owner/repo/path@branch`
  - Full URLs still supported for backward compatibility

## [1.8.1] - 2026-01-18

### Added
- **Skill TTL (Time-to-Live)**: Auto-refresh cached GitHub skills after expiration
  - `with_skills([...], skill_ttl=86400)` - default 24 hours
  - `skill_ttl=None` - cache forever (never refresh)
  - `skill_ttl=0` - always fetch fresh
  - Cache metadata stored in `.cache_meta` file
- `load_skill()` now accepts optional `ttl` parameter

### Changed
- GitHub skills now auto-refresh when cache expires instead of caching forever

## [1.8.0] - 2026-01-17

### Added
- **GitHub Skills Import**: Load reusable skills directly from GitHub URLs
  - `with_skills(["https://github.com/user/repo/tree/main/skill-name"])`
  - Supports HTTPS URLs and SSH format (`git@github.com:...`)
  - Version/branch support: `/tree/v1.0/skill-name`
  - Local caching at `~/.agentu/skills/`
  - Auto-detect skill metadata from `skill.json` or directory name
- `load_skill()` function for programmatic skill loading
- 15 new tests for GitHub skill parsing, fetching, and caching

### Changed
- `with_skills()` now accepts both `Skill` objects and strings (URLs or local paths)
- `requires-python` updated from `>=3.7` to `>=3.9`

## [1.7.1] - 2026-01-15

### Fixed
- `workflow.run()` now returns `{"result": ..., "checkpoint_path": "..."}` when checkpointing enabled
- Added `workflow_id` parameter to `run()` for user-specified checkpoint filenames

## [1.7.0] - 2026-01-15

### Added
- **LLM Response Caching**: Transparent caching with TTL for faster responses and cost savings
  - `LLMCache` class with SQLite storage
  - Exact match using SHA256 hash of prompt + model + temperature
  - Configurable TTL (default: 1 hour)
  - Cache stats (hits, misses, hit rate)
  - `agent = Agent("name", cache=True, cache_ttl=3600)`
- **Workflow Checkpoint/Resume**: Resume interrupted workflows from last step
  - `workflow.run(checkpoint="./checkpoints")` to enable checkpointing
  - `resume_workflow("./checkpoints/workflow_abc.json")` to resume
  - `WorkflowCheckpoint` dataclass for state tracking
  - Automatic checkpoint after each sequential step
- **Ralph Resume**: Continue Ralph loops from checkpoint
  - `ralph_resume(agent, ".ralph_checkpoint.json")` 
  - Restores iteration count, errors, and last result
- `CacheStats` dataclass for cache statistics
- 23 new tests for caching and resume functionality

### Changed
- Bumped version to 1.7.0
- Added `LLMCache`, `CacheStats`, `WorkflowCheckpoint`, `resume_workflow`, `ralph_resume` to exports

## [1.6.1] - 2026-01-09

### Added
- **CLI Tool**: `agentu` command-line interface
  - `agentu ralph PROMPT.md` - Run autonomous loop
  - `agentu serve --port 8000` - Start API server
  - `agentu version` - Show version
  - Options: `--max`, `--timeout`, `--model`, `--api-base`

## [1.6.0] - 2026-01-09

### Added
- **Ralph Mode**: Autonomous agent loop inspired by [ghuntley.com/ralph](https://ghuntley.com/ralph)
  - `agent.ralph()` method for continuous autonomous execution
  - Reads PROMPT.md file with goal and checkpoints
  - Automatic completion detection via checkbox parsing
  - Checkpoint saving every N iterations
  - Max iterations and timeout guards for safety
  - Progress callbacks for monitoring
  - State updates written back to PROMPT.md
- `RalphRunner`, `RalphConfig`, `RalphState` classes in `ralph.py`
- `ralph()` standalone function for simpler usage
- Example: `examples/ralph_demo.py`
- Test suite: `tests/test_ralph.py` (10 tests)

### Changed
- Bumped version to 1.6.0

## [1.5.0] - 2025-12-29

### Added
- **Real-time Observability Dashboard**: Minimalist black/white web UI at `/dashboard` endpoint
  - Live metrics display (tool calls, LLM requests, errors, duration)
  - Event stream with verbose metadata and local timestamps
  - Auto-refresh every second
  - Built with web components (`<metric-card>`, `<event-stream>`)
- **Auto-instrumentation**: Automatic tracking of all tool calls and LLM requests
  - `Observer` class in `observe.py` module
  - Event types: `tool_call`, `llm_request`, `inference_start/end`, `error`, `session_create/end`
  - Trace context manager for timing code blocks
- **Observability API**: 
  - `GET /dashboard` - Serves observability UI
  - `GET /api/metrics` - Returns metrics and events as JSON
- **Flexible Output Formats**:
  - Console: Color-coded output with symbols (🔧, 🤖, ✓, ✗)
  - JSON: Structured logs for parsing
  - Silent: Metrics only, no output
- **Global Configuration**: `observe.configure(output='console'|'json'|'silent', enabled=True)`
- Dashboard integrated into existing FastAPI `serve()` - no separate server needed

### Changed
- Standardized branding from "AgentU" to lowercase "agentu" throughout codebase
- Event timestamps now use local time instead of UTC
- Dashboard HTML moved to `src/agentu/static/` folder for cleaner organization
- Improved event display with tool names, parameters, and query details

### Fixed
- EventType handling now works with both enum and string types
- Metrics update correctly for both EventType enums and string event types

## [1.4.0] - 2025-12-29

### Added
- **Agent Evaluation System**: Test and validate agent responses
  - `evaluate()` function for running test cases
  - Multiple matching strategies: exact, substring, LLM-judge, custom validators
  - `EvalResult` dataclass with pass rate, failed cases, and timing
  - Color-coded console output (✓ green, ✗ red)
  - JSON export via `result.to_json()` and `result.to_dict()`
- Comprehensive test coverage for evaluation features
- Example script demonstrating all evaluation capabilities

### Changed
- Version bumped to 1.4.0
- Added `evaluate`, `EvalResult`, `FailedCase` to package exports

## [1.3.0] - 2025-12-29

### Added
- **Stateful Sessions**: Session-based conversational memory
  - `Session` class for managing agent state across multiple interactions
  - `SessionManager` for handling multiple sessions
  - Automatic conversation history tracking
  - Session persistence and restoration
  - Integration with agent memory system
- Example scripts for session usage
- Comprehensive test coverage for session features

### Changed
- Version bumped to 1.3.0
- Added `Session`, `SessionManager` to package exports

## [1.2.0] - 2024-XX-XX

### Added
- MCP (Model Context Protocol) support
- Workflow system for multi-step agent tasks
- Skills system for reusable agent capabilities
- Memory storage backends (JSON, SQLite)

### Changed
- Improved tool parameter handling
- Enhanced error messages

## [1.1.0] - 2024-XX-XX

### Added
- Memory system with short-term and long-term storage
- Vector similarity search for memory retrieval
- Memory importance scoring

## [1.0.0] - 2024-XX-XX

### Added
- Initial release
- Agent class for creating AI agents
- Tool system for custom functions
- REST API server with FastAPI
- Basic examples and documentation

[1.5.0]: https://github.com/hemanth/agentu/compare/v1.4.0...v1.5.0
[1.4.0]: https://github.com/hemanth/agentu/compare/v1.3.0...v1.4.0
[1.3.0]: https://github.com/hemanth/agentu/compare/v1.2.0...v1.3.0
[1.2.0]: https://github.com/hemanth/agentu/compare/v1.1.0...v1.2.0
[1.1.0]: https://github.com/hemanth/agentu/compare/v1.0.0...v1.1.0
[1.0.0]: https://github.com/hemanth/agentu/releases/tag/v1.0.0

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.0.1] - 2025-01-09

### Added
- **Auto-detection of Ollama models** via `/api/tags` endpoint
- `get_ollama_models()` helper function to fetch available models
- `get_default_model()` helper function to select best available model
- Comprehensive tests for dynamic model detection (7 new tests)

### Changed
- Agent default model now auto-detects from Ollama instead of hardcoding
- Default fallback model changed from `llama2` to `qwen3:latest`
- `SearchAgent` now uses auto-detection instead of hardcoded model
- Agent `model` parameter now defaults to `None` (auto-detect)
- Updated README to highlight auto-detection feature
- All test fixtures updated to use `qwen3:latest`

### Fixed
- Agent initialization now properly detects available models from Ollama
- Graceful fallback to `qwen3:latest` when Ollama is unreachable

## [1.2.0] - 2025-01-20

### Added
- **Skills System**: Progressive loading skills that reduce context by 96%+
  - `Skill` class with 3-level loading (metadata, instructions, resources)
  - `.with_skills()` chainable API for attaching skills to agents
  - Auto-loading: Skills activate automatically based on user prompts
  - `get_skill_resource` tool for on-demand resource access
  - Works with any LLM (Ollama, OpenAI, vLLM, etc.)
- Example PDF processing skill with resources
- 24 new unit tests for Skills functionality

### Changed
- Enhanced `infer()` to auto-detect and activate relevant skills
- Updated context building to include skill instructions when triggered

## [1.1.0] - 2024-12-19

### Added
- **Workflow system** with operator-based composition (`>>` for sequential, `&` for parallel)
- `Agent.__call__()` method to create workflow steps with clean syntax
- Comprehensive workflow tests (18 new tests)
- `workflow.py` module with `Step`, `SequentialStep`, and `ParallelStep` classes
- Automatic context passing between workflow steps
- Lambda support for precise data flow control in workflows
- New workflow examples (`examples/workflow.py`, `examples/orchestrator.py`)

### Changed
- **BREAKING**: Removed `Orchestrator`, `ExecutionMode`, `Task`, and `Message` classes
- **BREAKING**: Removed `add_tool()`, `add_tools()`, `add_agent()`, `add_agents()` methods
- **BREAKING**: Removed `execute_tool()` and `process_input()` (use `call()` and `infer()`)
- Simplified API: `with_tools()` and `with_agents()` now always require lists
- Updated all examples to use new workflow operators
- Simplified README with real-world automated code review example
- Updated MCP implementation to use `with_mcp()` method
- Changed tagline to "The sleekest way to build AI agents"
- Updated default model examples from `llama3` to `qwen3`

### Removed
- Orchestrator-based multi-agent system (replaced by workflow operators)
- Task class for simple use cases (still available for advanced scenarios)
- Backward compatibility aliases
- `SERVING.md` (documentation consolidated into README)
- Redundant example files

### Fixed
- MCP configuration to use correct `type` parameter instead of `auth_type`
- Agent initialization to use `with_mcp()` instead of removed `load_mcp_tools()`
- All orchestrator references updated to use `infer()` instead of `process_input()`
- Test compatibility with new workflow system

## [1.0.0] - 2025-01-09

### Added
- **Workflow system** with operator-based composition (`>>` for sequential, `&` for parallel)
- `Agent.__call__()` method to create workflow steps with clean syntax
- Comprehensive workflow tests (18 new tests)
- `workflow.py` module with `Step`, `SequentialStep`, and `ParallelStep` classes
- Automatic context passing between workflow steps
- Lambda support for precise data flow control in workflows
- New workflow examples (`examples/workflow.py`, `examples/orchestrator.py`)

### Changed
- **BREAKING**: Removed `Orchestrator`, `ExecutionMode`, `Task`, and `Message` classes
- **BREAKING**: Removed `add_tool()`, `add_tools()`, `add_agent()`, `add_agents()` methods
- **BREAKING**: Removed `execute_tool()` and `process_input()` (use `call()` and `infer()`)
- Simplified API: `with_tools()` and `with_agents()` now always require lists
- Updated all examples to use new workflow operators
- Simplified README with real-world automated code review example
- Updated MCP implementation to use `with_mcp()` method
- Changed tagline to "The sleekest way to build AI agents"
- Updated default model examples from `llama3` to `qwen3`

### Removed
- Orchestrator-based multi-agent system (replaced by workflow operators)
- Task class for simple use cases (still available for advanced scenarios)
- Backward compatibility aliases
- `SERVING.md` (documentation consolidated into README)
- Redundant example files

### Fixed
- MCP configuration to use correct `type` parameter instead of `auth_type`
- Agent initialization to use `with_mcp()` instead of removed `load_mcp_tools()`
- All orchestrator references updated to use `infer()` instead of `process_input()`
- Test compatibility with new workflow system

## [0.3.0] - Previous release

Initial release with basic agent functionality, tools, memory, and orchestration.
