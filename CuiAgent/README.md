# CuiAgent — lightweight Agent Harness design

**Status: design specification, not implemented or benchmarked.** The existing
portfolio validation comes first; full GPU training is deferred and biological
experiments are skipped by the user's decision. No paid model API was called.

## Goal and scope

A small Python 3.11+ runtime whose loop, context, permissions, tool registry and
evaluation can be explained without relying on LangChain. DeepSeek, OpenAI and
local Ollama are separate adapters behind one typed interface. The first version
targets bounded local coding/research tasks with explicitly registered tools.
It is not a production sandbox or an autonomous system with unrestricted access.

## Components and contracts

| Component | Contract | Critical invariant |
|---|---|---|
| Agent Loop | run(task, model, tools, limits) -> RunResult | Bounded steps, time, tokens and tool calls |
| Model Adapter | complete(messages, tools) -> ModelTurn | Preserve provider tool-call IDs and required opaque fields |
| Function Calling | parse/validate typed arguments | Validate before executing; malformed arguments do not become code |
| Tool Registry | register/list/execute | Unique names, explicit schemas and side-effect classifications |
| MCP Client | initialize/list_tools/call_tool/close | Negotiate capabilities; untrusted servers cannot grant permissions |
| Context Manager | render/compact complete turns | Keep assistant tool calls and all tool responses together |
| Memory Manager | opt-in read/write/search | Workspace-scoped, inspectable, no automatic secret retention |
| Permission Control | authorize(tool, arguments, scope) | Default deny unknown tools; model text cannot authorize writes |
| Token Tracker | add(provider_usage, estimates) | Distinguish measured usage, estimates and per-provider pricing |
| Agent Evaluation | evaluate(task_set, runner) -> Report | Deterministic offline tasks before paid/live tests |

```mermaid
flowchart LR
  U[User task and permissions] --> L[Bounded agent loop]
  L --> C[Context manager]
  C --> A[Model adapter]
  A --> M[OpenAI / DeepSeek / Ollama]
  A --> L
  L --> V[Schema validation and authorization]
  V --> T[Local tools or MCP client]
  T --> C
  L --> R[Trace, token usage and evaluation]
  C <--> S[Opt-in workspace memory]
```

## Loop semantics

```text
append trusted user task; render tool schemas allowed in this run
while within step/time/token/tool-call limits:
    request one model turn; record returned usage
    append assistant message, preserving tool-call IDs
    if no tool calls: return completed answer
    for each call in order:
        parse JSON -> validate schema -> authorize exact operation
        execute with timeout and bounded output, or produce a structured denial
        append one tool result with the matching ID
    compact only complete conversation units if the context budget requires it
return structured budget exhaustion (partial work and trace retained)
```

Tool exceptions, denials and timeouts become typed results, never hidden successes.
Read-only calls may later run concurrently; side-effecting calls remain sequential
until ordering semantics are tested. No arbitrary `eval`, generated shell command,
unreviewed executable or model-proposed tool registration is permitted by default.

## Provider adapters

- **OpenAI**: Responses adapter for new models; optionally a Chat Completions
  adapter for compatible models. Normalize function calls/results and usage into
  internal types while retaining wire-format fields required for continuation.
- **DeepSeek**: native Chat Completions adapter with tool schemas. Preserve
  provider-required reasoning/tool context across tool turns; never infer support
  merely because an endpoint is called OpenAI-compatible.
- **Ollama**: `/api/chat`, `stream=false` in v0.1; normalize native tool-call
  argument objects and prompt/evaluation counters. Require a tool-capable local
  model; installing/downloading a model is a separate user-approved action.

Credentials come from named environment variables; model names, base URLs and
capabilities are explicit config values. Plus subscriptions do not pay for an
OpenAI API key. Local Ollama needs installed models and sufficient RAM/VRAM.
No live compatibility or performance claims exist until real integration tests.

## MCP subset and lifecycle

Start with newline-delimited JSON-RPC stdio, using an allowlisted executable and
argument vector without a shell. Perform `initialize`, verify negotiated protocol
and capabilities, send `notifications/initialized`, then support paginated
`tools/list`, `tools/call` and orderly shutdown. Correlate IDs and bound stdout,
stderr, execution time and result sizes; reject malformed/unsolicited messages.

Streamable HTTP is the next transport: support JSON and SSE responses, negotiated
protocol headers and session IDs, explicit timeouts and cancellation. Do not call
it a complete MCP client until session, pagination and SSE tests pass. Pin a tested
protocol revision and negotiate server support instead of assuming latest support.
Server descriptions/results are untrusted data; tool names are namespaced and
every remote tool passes the same local authorization gate as a local tool.

## Context and memory

System instructions, current task and authorized scope are retained. Context
pruning removes or summarizes old **complete** assistant/tool groups, never an
individual tool result that would orphan a call. A configurable reserve keeps
space for the next model answer. Summaries remain untrusted task memory.

Use inspectable JSONL/SQLite memory scoped to the workspace, with explicit
remember/delete commands. File tools resolve paths against a sandbox root and
reject traversal and symlink escapes. Persistent memory is opt-in and never
includes credentials. Python checks provide policy boundaries, not OS isolation;
use a separate process/container for stronger execution guarantees.

## Token and cost accounting

Store per-call provider, model, prompt/completion/cached tokens, latency and status.
Use server-reported usage when present; label tokenizer/character estimates clearly.
Pricing is timestamped configuration, never hardcoded as a permanent fact. Stop
before a call when a conservative budget bound cannot be met. Tool output size,
step/time limits and cancellation still apply when usage is unavailable.

## Evaluation and implementation order

1. Typed messages, tool registry, schema checks, permissions and scripted fake model.
2. Bounded loop with tool failures, repeated calls, malformed JSON and budget tests.
3. Context pruning and opt-in memory tests (including traversal/symlink escapes).
4. Adapter request/response fixtures for the three providers; no network required.
5. Local fake MCP subprocess: initialize, tool discovery, execution, pagination,
   errors, malformed messages and timeouts.
6. Task suite: calculator, read-only repository lookup, denied write, multi-step
   tool use and prompt-injection attempts in tool results. Report task success,
   invalid-call rate, unauthorized-action rate, latency and token use.
7. Only after separate approval: a small live provider/Ollama integration suite,
   measuring real success, usage and failures. Do not invent benchmark scores.

Suggested layout: src/cuiagent/{loop,adapters,tools,mcp,context,memory,permissions,
usage,evaluation}.py, tests/, configs/, scripts/, docs/. Split modules only when
their contracts justify it. Initial milestones need no high-level Agent framework.

## References and unresolved work

- [OpenAI API reference](https://developers.openai.com/api/reference)
- [DeepSeek Chat Completions](https://api-docs.deepseek.com/api/create-chat-completion/)
- [Ollama chat API](https://docs.ollama.com/api/chat)
- [MCP transports](https://modelcontextprotocol.io/specification/2025-06-18/basic/transports)

Provider interfaces were checked on 2026-12-17. Implementation, OS isolation,
streaming, model integration, evaluation scores and repository publication are
future milestones. This document does not imply they are already complete.
