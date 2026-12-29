# OpenAI Codex And Bedrock Architecture

Dialeng's provider manager resolves a provider for every prompt request and
caches only initialized transport objects. Conversation state is never cached;
the notebook remains the authoritative context.

## Components

```mermaid
flowchart LR
    Notebook["Notebook provider + model"] --> Service["LLMService"]
    Inventory["Codex and Bedrock credential inventory"] --> Service
    Service --> Codex["OpenAICodexProvider"]
    Service --> Bedrock["ClaudetteProvider (Bedrock)"]
    Skills["Project skills"] --> Codex
    Registry["Built-in, fenced, and CRAFT tools"] --> Codex
    Registry --> Bedrock
```

`LLMService` owns provider/model validation, prompt parsing, variable injection,
tool discovery, and skill augmentation. Providers only translate the normalized
request and emit normalized events.

### Dialog help

`services/llm/dialog_help.py` recognizes product names and common English
questions about notebook behavior. It reads the packaged
[`guide.md`](../../dialeng/builtin_skills/dialog-help/guide.md) once per process.
Both streaming paths add that reference to the system instructions on a
match. The notebook messages, source and context budget stay unchanged.
The Codex skill reader also supports follow-ups through normal skill discovery.

```mermaid
flowchart LR
    Question[Current Prompt] --> Match{Dialeng question?}
    Match -->|No| Normal[Ordinary request or demo]
    Match -->|Yes| Guide[Packaged guide]
    Guide -->|Mock| Local[Up to two matching sections or overview]
    Guide -->|Real provider| System[Reference in system instructions]
```

## Codex Authentication And Transport

Codex credentials come from `DIALENG_OPENAI_CODEX_ACCESS_TOKEN` or Dialeng's
private `~/.dialeng/auth.json` OAuth store. Login uses PKCE and a loopback
callback, with manual completion available when the callback port cannot be
opened. Browser status responses never expose tokens.

A refresh rejected with HTTP 400, 401 or 403 invalidates the provider inventory.
The auth service remembers a digest of the rejected refresh token in memory
and exposes the reconnect option. A new login clears that state. Transient
failures allow a retry.

The Codex provider uses WebSocket first and SSE as a pre-output fallback. It
sends a fresh Responses request with `store=false`, complete text/image context,
tool definitions, and `parallel_tool_calls=false`. Hidden reasoning is never
shown; only supported reasoning summaries are normalized for the UI.

Project skills are discovered from `.agents/skills/` and `.dialeng/skills/`, with
Dialeng-local skills taking precedence over shared skills of the same name.
Their compact metadata
is added to the Codex system prompt, while `read_skill` provides constrained,
on-demand access to skill files.

## Bedrock Transport

The Bedrock provider uses the AWS credential chain and configured region to
construct `AnthropicBedrock`, then passes it to Claudette. It supports the same
provider-neutral notebook context, built-in tools, fenced tools, images, usage,
and output event contract as Codex.

## Selection And Collaboration

Provider and model changes are backend-authoritative and broadcast to every tab.
Codex is the default when both providers are authenticated. A notebook with an
unknown provider cannot run until the user selects an available provider; Dialeng
does not silently reinterpret unsupported provider metadata.

Project configuration is validated before provider initialization. Every model
must explicitly belong to `openai_codex` or `bedrock`; removed provider keys and
unknown provider defaults stop startup with a path-specific diagnostic rather
than being ignored. Import-time bootstrap uses in-memory defaults until the CLI
has selected the actual project root.

### Account model discovery

```mermaid
flowchart TD
    A[Startup or OAuth login] --> B[Codex model catalog]
    C[Settings or real Codex Prompt] --> B
    B -->|Fresh| F[Effective model choices]
    B -->|Expired or missing| D[Authenticated GET /codex/models]
    D -->|Success| E[Filter listed models and rank by default and priority]
    E --> F
    D -->|Failure| G[Last list for this account or static project list]
    G --> F
    F --> H[Keep available notebook choice]
    H -->|Unavailable or new| I[Use available project preference or first ranked model]
```

`OpenAICodexProvider.list_models` uses the same OAuth headers as Responses and
sends the required `client_version` query parameter. The auth service owns an
in-memory `CodexModelCatalog`. Concurrent lookups share a lock. Results expire
after 15 minutes and failed lookups retry on demand after one minute. Login,
logout and rejected refresh credentials clear the catalog. Each parsed
`DialengConfig` reads the same runtime choices, including after Settings reloads.

During startup the server accepts connections while discovery runs. Open
notebooks keep saved model IDs until validation finishes. The server reconciles
idle Codex notebooks and broadcasts updated selectors. A Prompt that arrives
early waits for discovery outside the notebook mutation lock. Settings exposes
the configured preference separately from the effective selection, so unrelated
edits leave the preferred model unchanged.

## Prompt Operation Boundary

Prompt execution has one operation ID from request through terminal commit.
While it is active, notebook mutations, explicit saves, and provider/model
changes receive an immediate `409 prompt_operation_conflict` response with Wait
and Cancel choices. Deleting an open notebook first cancels its active prompt.
Closing a browser tab does not cancel a server-owned run; another tab can keep
observing it and the result remains notebook-authoritative.

```mermaid
sequenceDiagram
    participant UI as Browser
    participant App as Dialeng
    participant LLM as Codex or Bedrock
    UI->>App: POST cell/run
    App-->>UI: prompt_stream_start
    App->>LLM: Stateless full-context request
    LLM-->>App: chunks, tools, usage
    App->>App: Persist output + execution metadata
    App-->>UI: prompt_output_update
    App-->>UI: prompt_execution_update
    App-->>UI: prompt_run_terminal
    App-->>UI: HTTP response completes
```

Prompt Shift+Enter navigation is deferred until `prompt_run_terminal`. This
keeps next-cell creation out of the active mutation window. Cleanup removes the
operation marker in an unconditional `finally` path, so persistence or broadcast
failures cannot permanently block the notebook.

## Diagnostics, Usage, And Failures

Each prompt cell stores `dialeng_llm_execution` metadata containing the provider,
model, transport, operation ID, time to first token, duration, retries, sanitized
request/response IDs, tool-step count, status, and normalized input/cached/output/
total token usage. The compact cell panel renders this metadata, and the toolbar
sums usage across prompt cells. Neither is included by context construction.

Codex failures are mapped to authentication, model entitlement, rate limit,
network, malformed tool call, server, or generic provider categories. The UI
offers Connect, Choose Model, or Retry as appropriate. A failed run with no new
assistant content updates diagnostics but preserves the previously authored
response.

## Validation

Normal CI uses the deterministic provider. Authenticated Codex validation is
explicitly opt-in and uses independent one-call browser scenarios for current
context, images, tools, skills, and persistence/reload. Tests wait for the
backend terminal boundary and capture screenshots, traces, browser errors, and
redacted server logs on failure.
