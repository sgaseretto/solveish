# Editor & Cell Transitions

This document describes how Monaco editors behave during cell lifecycle events (creation, execution, deletion, movement) and how FOUST (Flash of Unstyled Text) is prevented.

## Table of Contents

1. [Expected User Experience](#expected-user-experience)
2. [Cell Lifecycle Events](#cell-lifecycle-events)
3. [How Monaco Editors Are Managed](#how-monaco-editors-are-managed)
4. [Targeted OOB Swaps (FOUST Prevention)](#targeted-oob-swaps-foust-prevention)
5. [HTMX Lifecycle Guards](#htmx-lifecycle-guards)
6. [Scroll Position Preservation](#scroll-position-preservation)
7. [Cell Focus Navigation](#cell-focus-navigation)
8. [Remaining FOUST Cases](#remaining-foust-cases)

## Expected User Experience

### Editing & Navigation
- Code cells display with **full syntax highlighting** at all times
- Scrolling inside an editor **passes through** to the notebook when at the top/bottom of the editor content (no scroll trapping)
- **Shift+Enter** runs the cell and moves focus to the next cell (any type)
- **Ctrl/Cmd+Enter** runs the cell and keeps focus on it
- **Ctrl/Cmd+S** saves the notebook

Header pointer selection happens on `mousedown`. A subsequent click preserves
Shift ranges and Ctrl/Cmd toggles. Shift+Arrow extends from the current range
endpoint while keeping the original anchor. Type shortcuts use the same
version-checked request for every transition, and collapse shortcuts let
`cycleCollapseLevel` persist the level once. Move and delete shortcuts yield
to text editors so Ctrl/Cmd+Backspace edits text safely.

### Running Cells
- While executing, the cell shows a running indicator and streams output
- When execution completes, **only the output and header** are updated
- The editor **retains its syntax-highlighted source code** — no visual disruption
- The notebook scroll position is **preserved**

### Adding / Deleting / Moving Cells
- These operations now update the notebook DOM surgically instead of replacing the entire `#cells` container
- Existing Monaco editors stay attached to their cells during add/delete/move operations
- The backend is the source of truth for cell order; the browser replays that order without guessing local swaps

## Cell Lifecycle Events

```mermaid
stateDiagram-v2
    state "Cell Created" as created
    state "Monaco Init" as init
    state "User Editing" as editing
    state "Cell Executing" as running
    state "Targeted OOB" as oob
    state "Editor Preserved" as preserved

    [*] --> created: + Code button / dialoghelper add_msg()
    created --> init: HTMX outerHTML swap of #cells
    init --> editing: Editor ready with syntax highlighting
    editing --> running: Shift+Enter / Run button
    running --> oob: Execution complete (WebSocket)
    oob --> preserved: Only output + header replaced
    preserved --> editing: Editor DOM untouched
```

### What triggers each event

| Event | Trigger | Broadcast Type | Editor Impact |
|-------|---------|---------------|---------------|
| Cell executed | Run button, Shift+Enter | `CellOutputOOB` + `CellHeaderOOB` | **Preserved** |
| Source edit (dialoghelper) | `msg_str_replace_`, etc. | JSON `cell_source_update` | **Preserved** (setValue) |
| State toggle | Toggle button | `CellHeaderOOB` + JSON `cell_class_update` | **Preserved** |
| Collapse toggle | Collapse button | JSON `cell_collapse_update` | **Preserved** |
| Cell added | + Code button, `add_msg()`, `a`/`b` | JSON `cell_add` | **Preserved** (structure reconcile) |
| Cell deleted | Delete button, `D D`, cut | JSON `cell_delete` | **Preserved** (structure reconcile) |
| Cell moved | Arrow buttons, `Alt+↑/↓` | JSON `cell_move` | **Preserved** (structure reconcile) |
| Cell type changed | Type dropdown | `CellViewOOB` | Destroyed & recreated |

## How Monaco Editors Are Managed

### Initialization Flow

```mermaid
sequenceDiagram
    participant Settle as htmx:afterSettle
    participant Init as initMonacoEditor()
    participant Monaco as monaco.editor.create()
    participant Worker as Tokenizer (web worker)
    participant DOM as Browser DOM

    Settle->>Init: initCell(cellId)
    Init->>Init: Check: editor exists + container has .monaco-editor?
    alt Editor already exists (no DOM replacement)
        Init-->>Settle: Return existing editor (skip re-init)
    else New cell or DOM was replaced
        Init->>Init: container.style.opacity = '0'
        Init->>Monaco: create(container, {value, language, ...})
        Monaco->>DOM: Render text (unstyled, white)
        Monaco->>Worker: Request tokenization
        Note over Init,DOM: Poll: requestAnimationFrame(pollTokens)
        Worker-->>DOM: Apply token classes (mtk1, mtk6, mtk9, ...)
        Init->>Init: Detect mtk classes > mtk1
        Init->>DOM: container.style.opacity = '1'
    end
```

### Editor Skip Guard

When `initMonacoEditor()` is called on a cell that already has a working editor (e.g., from `htmx:afterSettle` firing after a `hx_swap="none"` response), it skips re-initialization:

```javascript
if (monacoEditors[cellId]) {
    if (container.querySelector('.monaco-editor')) {
        return monacoEditors[cellId];  // Editor is fine, skip
    }
    // Container was replaced — destroy old editor, create new one
    monacoEditors[cellId].dispose();
    delete monacoEditors[cellId];
}
```

### Editor Disposal

When HTMX is about to replace cell DOM, the `htmx:beforeSwap` handler:
1. **Checks swap style** — if `swapStyle === 'none'` or response is empty, skips disposal entirely
2. Queries for `.monaco-container` elements within the swap target
3. Calls `editor.dispose()` on each to free memory and event listeners
4. Removes the editor from the `monacoEditors` registry

## Targeted OOB Swaps (FOUST Prevention)

### The Problem

Previously, executing a code cell broadcast `CellViewOOB(cell, nb_id)` which replaced the entire `#cell-{id}` DOM. This destroyed the Monaco editor and forced a new one to be created, causing a visible flash of unstyled white text before tokenization completed.

### The Solution

Execution now broadcasts **two targeted OOB swaps** that replace only the output and header sections:

```mermaid
flowchart LR
    subgraph Before["Before (FOUST)"]
        A["CellViewOOB"] --> B["Replace #cell-{id}"]
        B --> C["Destroy Monaco editor"]
        C --> D["Recreate editor → FOUST"]
    end

    subgraph After["After (No FOUST)"]
        E["CellOutputOOB"] --> F["Replace #output-{id}"]
        G["CellHeaderOOB"] --> H["Replace #header-{id}"]
        F --> I["Monaco editor untouched"]
        H --> I
    end
```

### Server-Side OOB Components (`dialeng/ui/oob.py`)

```python
def CellOutputOOB(cell):
    """Replace only the output div — preserves Monaco editor DOM."""
    return Div(
        *output_content(cell),
        id=f"output-{cell.id}",
        cls=output_classes(cell),
        hx_swap_oob="true"
    )

def CellHeaderOOB(cell, notebook_id):
    """Replace only the header div — preserves Monaco editor DOM."""
    return Div(
        *CellHeader(cell, notebook_id).children,
        id=f"header-{cell.id}",
        hx_swap_oob="true"
    )
```

### Client-Side Processing (`processOOBSwap`)

The `processOOBSwap` function handles three target patterns:

| Target ID Pattern | Handler | Action |
|-------------------|---------|--------|
| `cell-{id}` | Full cell swap | Replace cell, reinit Monaco |
| `output-{id}` / `header-{id}` | Targeted swap | Replace element, process HTMX bindings |
| `cells` | Full container swap | Replace all cells, reinit all editors |

### JSON WebSocket Messages

For operations that change source code or cell classes, JSON messages update the existing editor in-place:

| Message Type | Fields | Client Action |
|-------------|--------|---------------|
| `cell_source_update` | `cell_id`, `source`, `version`, `notebook_revision` | `editor.setValue(source)` and update hidden expected-version state |
| `cell_class_update` | `cell_id`, `cls` | `cell.className = cls` — no DOM replacement |
| `cell_conflict` | `cell_id`, `expected_version`, `actual_version` | Show a warning and keep the backend-authored cell state |

## Backend Revisions And Conflict Checks

Cell source and output edits use two revision layers:

- `cell.version`: persisted on the runtime cell object and incremented when source or output changes.
- `notebook_revision`: runtime-only counter incremented for backend-authoritative mutations such as add, delete, move, source/output edits, type changes, and dialoghelper edits.

Editable cell fragments render a hidden `expected_version` input. Browser posts include that value when committing source/output or when running a cell with unsaved editor text. The server accepts the edit only if the expected version still matches the current backend cell version.

```mermaid
sequenceDiagram
    participant TabA as "Tab A"
    participant TabB as "Tab B"
    participant Server as "Dialeng server"

    TabA->>Server: POST source expected_version=3
    Server->>Server: update source, cell.version=4, notebook_revision=12
    Server-->>TabA: cell_source_update version=4
    Server-->>TabB: cell_source_update version=4

    TabB->>Server: POST stale source expected_version=3
    Server-->>TabB: cell_conflict actual_version=4
    Server-->>TabB: cell_source_update version=4
```

This keeps multi-tab behavior backend-authoritative without introducing collaborative merge semantics. Stale edits are rejected, and the browser updates the hidden expected-version field from snapshots and websocket messages.

## Broadcast Service

Raw WebSocket connection bookkeeping is centralized in `dialeng/services/broadcast_service.py`.

The app-level helpers still own notebook-specific payloads (`cell_add`, `cell_move`, `kernel_snapshot`, stream chunks), but `BroadcastManager` owns:

- registering and removing per-notebook websocket send callables
- broadcasting raw text or JSON
- pruning dead senders after failed sends
- broadcasting JSON to every active notebook

Keeping this logic out of individual routes prevents stale websocket references and makes prompt/code/kernel broadcasts share the same cleanup path.

## HTMX Lifecycle Guards

### Why Guards Are Needed

The code cell run button has `hx_swap="none"` — the server returns an empty string and no DOM replacement happens. However, HTMX still fires `htmx:beforeSwap` and `htmx:afterSettle` events. Without guards, these handlers would destroy and recreate the editor unnecessarily.

### Guard 1: `htmx:beforeSwap` — Skip Disposal

```javascript
document.addEventListener('htmx:beforeSwap', (e) => {
    // Skip editor destruction when no actual DOM replacement will happen
    const swapStyle = e.detail.swapStyle;
    if (swapStyle === 'none' || e.detail.serverResponse === '') {
        return;  // Don't destroy editors
    }
    // ... normal disposal logic for actual swaps
});
```

### Guard 2: `initMonacoEditor` — Skip Re-Init

```javascript
// If editor already exists and container still has .monaco-editor,
// the DOM wasn't replaced — skip re-initialization
if (monacoEditors[cellId] && container.querySelector('.monaco-editor')) {
    return monacoEditors[cellId];
}
```

### How They Work Together

```mermaid
sequenceDiagram
    participant User as User (Shift+Enter)
    participant HTMX as HTMX
    participant Before as htmx:beforeSwap
    participant After as htmx:afterSettle
    participant Init as initMonacoEditor

    User->>HTMX: Click run (hx_swap="none")
    HTMX->>Before: beforeSwap event
    Before->>Before: swapStyle === 'none' → SKIP disposal
    Note over Before: Editor stays alive
    HTMX->>After: afterSettle event
    After->>Init: initCell(cellId)
    Init->>Init: container has .monaco-editor → SKIP re-init
    Note over Init: Editor preserved, no FOUST
```

## Scroll Position Preservation

The notebook used to rely on HTMX `outerHTML` swaps for structural operations. Add/delete/move now use granular JSON messages and in-place DOM moves instead, so the old full-container replacement path is no longer the normal case.

### Mitigations

1. **`show:none`** on `hx_swap` — tells HTMX not to scroll after swap
2. **Scroll save/restore** — `window.scrollY` is saved in `htmx:beforeSwap` and restored in both `htmx:afterSwap` (immediate) and `htmx:afterSettle` (after Monaco init)
3. **`requestAnimationFrame` restore** — final scroll restore uses `requestAnimationFrame` to catch async layout shifts from Monaco

## Cell Focus Navigation

### Run Focus Flow

A normal toolbar Run or Shift+Enter advances to the next cell regardless of
the source or destination cell type. The browser that initiated the run owns
this navigation; the backend owns execution state and output, but never sends
a delayed focus command when a prompt finishes.

```javascript
document.addEventListener('htmx:beforeRequest', (event) => {
    if (!isCellRunRequest(event)) return;
    const advance = runIntentTracker.consume(event.detail.elt);
    if (!advance || !kernelAcceptedRun(event)) return;

    // Let the originating click finish before selecting the destination.
    requestAnimationFrame(() => moveToNextCell(sourceCell));
});

async function focusNextCell(cellId) {
    const cell = document.getElementById(`cell-${cellId}`);
    cell.scrollIntoView({behavior: 'auto', block: 'nearest'});
    await focusCellWithoutScroll(cellId, window.scrollY);
    cell.scrollIntoView({behavior: 'auto', block: 'nearest'});
}
```

`RunIntentTracker` makes the semantic difference explicit: normal Run and
Shift+Enter advance, while Ctrl/Cmd+Enter and batch runs stay in place. The
intent is consumed once, including after a kernel-selection flow, so keyboard
handlers and the HTMX request cannot both advance the notebook.

The animation-frame boundary is required because the original Run button
click also bubbles through the source cell's selection handler. Advancing
synchronously would focus the next editor and then re-highlight the source
cell. `focusCellWithoutScroll()` uses `preventScroll`, waits for lazy Monaco
initialization, and restores the revealed viewport anchor so browser focus
cannot scroll the document back to the top.

For a final cell, `moveToNextCell()` submits one backend-authoritative cell add.
The resulting structural WebSocket event inserts and focuses that new cell.
Prompt and code run responses both use `hx_swap="none"`; streamed/OOB output
updates do not replace the whole cell or alter local focus.

### Edits immediately before a Prompt

Monaco writes through a hidden textarea. When a user edits code and leaves
the editor, Dialeng triggers that field's HTMX blur handler. Keyboard Save
also commits the focused editor. A remote `setValue()` requires no new write.

```mermaid
sequenceDiagram
    participant Editor
    participant Browser
    participant Server
    Editor->>Browser: Leave an edited cell
    Browser->>Server: Send versioned edit
    Editor->>Browser: Click Run on a later Prompt
    Browser->>Browser: Defer the request while writes are pending
    Server-->>Browser: Confirm edit
    Browser->>Server: Run Prompt
    Server->>Server: Build context in notebook order
    Server-->>Browser: Start stream and deliver reply
```

`trackNotebookWrite` registers HTMX cell writes and fetch requests such as
edited replies and visibility changes. The inspector, Prompt Run and Save
wait for those writes. An unsuccessful pending edit stops the dependent
action. The server's `prompt_stream_start` starts the generating indicator.
Completed text is preserved verbatim because similar JSON rows and repeated
passages can be intentional.

### Run Control Lifecycle

Run and Cancel controls are updated by one idempotent client helper rather than
by whichever event happens to arrive last. A running transition adds the
`streaming` class, disables and hides Run, and shows Cancel. Completion,
cancellation, request failure, timeout, and no-kernel recovery all perform the
inverse transition and explicitly set `runButton.disabled = false`.

This explicit unlock matters for prompt reruns. Prompt completion also sends a
granular header update, but that update is not responsible for restoring the
button. If a collaboration event is delayed or skipped, the existing DOM button
is still runnable. Changing mode, provider, or model therefore cannot preserve a
stale disabled button from an earlier Mock or provider-backed run.

## Granular DOM Operations (Phase 3 — FOUST Elimination)

### Collapse-Section Toggle

Collapse toggling sends a `cell_collapse_update` JSON message. The client-side `setCollapseLevel()` function updates CSS classes in-place — no DOM replacement.

### Cell Delete

Deletion sends a `cell_delete` JSON message with the updated `ordered_cell_ids`. The client disposes the deleted cell's Monaco editor. After validating the order, the controller removes the obsolete cell and its trailing add row. Deleting the final cell leaves the leading add row available.

### Cell Move

Move sends a `cell_move` JSON message with the backend-authoritative `ordered_cell_ids` list. The client snapshots each cell and its trailing add row. `StructureController.plan` checks the complete order for duplicate IDs and missing units before `apply` changes any nodes.

The controller walks from the end for downward moves and from the start for upward moves. It skips siblings already in place. This allows a long cut and paste to move the selected nodes while leaving the intervening cells attached. It uses `moveBefore` for existing nodes when available and falls back to `insertBefore`. If a child contains focus, the two passes meet at that child and leave it in place. This preserves text selection even when another tab moves the active cell.

This is stricter than the earlier adjacent-swap approach:

- the backend owns notebook order
- the browser does not infer order from its current DOM neighbors
- the initiating tab does not perform an HTMX swap for moves; it only applies the WebSocket order update
- prompt cells with rendered output and the cells around them can move repeatedly without the UI getting stuck in a stale local ordering

```mermaid
flowchart LR
    A["Move button"] --> B["Notebook.move_cell(...)"]
    B --> C["Broadcast ordered_cell_ids"]
    C --> D["Browser reorders existing DOM nodes"]
    D --> E["Monaco editors preserved"]
```

### Cell Add

Addition sends a `cell_add` JSON message with both `ordered_cell_ids` and the rendered HTML for the newly inserted cell. The client folds that new cell into the same structure-reconciliation pass used by delete/move, initializes HTMX bindings and Monaco only for the inserted cell, and preserves the current viewport anchor during the reconcile before doing any follow-up reveal/focus work for the new cell.

### Structural Invariant

Add, delete, and move now share one invariant:

- the backend notebook list is the sole source of truth for cell order
- structural WebSocket messages always carry `ordered_cell_ids`
- the browser checks the entire order, then updates only mismatched nodes using the snapshot and any new FastHTML fragments
- structural HTTP responses are empty, so the initiating tab does not mix HTMX swaps with WebSocket structure updates
- structural adds preserve the user's current viewport context by anchoring on the focused or nearby visible cell
- last-cell `Shift+Enter` keeps that same viewport anchor during the structural add, then reveals the newly inserted cell with a minimal `scrollIntoView({block: 'nearest'})` adjustment before focusing its editor

```mermaid
flowchart LR
    A["Backend notebook state"] --> B["ordered_cell_ids payload"]
    B --> C["Browser snapshot existing cell units"]
    C --> D["Merge inserted cell HTML if needed"]
    D --> E{"Complete and unique order?"}
    E -->|No| R["Reload authoritative state"]
    E -->|Yes| F["Remove obsolete nodes and place mismatched siblings"]
    F --> G["Process new cells and add rows with HTMX"]
    G --> H["Restore the viewport anchor"]
```

### Prompt Cell Completion

Prompt completion sends `CellHeaderOOB` + `cell_class_update` JSON. The output
was already streamed via `stream_chunk`/`stream_end` messages during execution.
The run route returns an empty response and does not append a cell, replace the
prompt cell, or direct browser focus. This keeps navigation local to the tab
that initiated the run and prevents completion from pulling another tab or a
long notebook back to an obsolete scroll position.

### Remaining FOUST Case

| Operation | Current Broadcast | FOUST? | Notes |
|-----------|------------------|--------|-------|
| Cell type change | `CellViewOOB` | Yes | Inherent — input section changes fundamentally (Monaco ↔ textarea) |

Cell type change is the only remaining case and is intentional: the entire input section changes structure, so full DOM replacement is correct.

The initiating tab still uses `hx_swap="none"` for the type selector. That keeps the route backend-authoritative:

- the POST mutates notebook state
- the server broadcasts `CellViewOOB`
- every tab, including the one that triggered the change, applies the same replacement path

That avoids mixing a local HTMX swap on one tab with an OOB replacement on the others.

## Cell tools

See the [user guide](../guides/how_to_use_a_dialog.md#cell-tools) for shortcuts
and examples. FastHTML renders header controls. `cell_tools.js` delegates
events from the document so new cells and headers replaced by HTMX work
without binding handlers again.

```mermaid
flowchart LR
    Editor[Editor or reviewed replacement] --> Check[Check text and cell version]
    History[Per-cell undo or redo] --> Check
    Check --> Route[Source or reply route]
    Route --> Broadcast[Server update]
    Broadcast --> Stack[Record acknowledged edit in each tab]
    Broadcast --> View[Refresh preview, estimate and live window]
    View --> Fold[Recompute section ranges if needed]
```

### Presentation and history

- The tab tracks the last 40 committed changes across source and Prompt output
  for each cell ID. An acknowledged undo moves the entry to the redo stack.
  A new edit clears redo. Removing a cell, changing its type or reloading
  clears its history. Text editors retain their own undo behavior while focused.
- A stack of Markdown heading levels bounds each section in document order.
  The browser hides descendants and their preceding add rows with CSS.
  The server stores `heading_collapsed` and broadcasts `cell_heading_update`.
  A fold never changes context eligibility. The outline can reveal a target
  by expanding its ancestors.
- Header estimates divide input and textual output length by four and round
  up. A folded section sums its descendants' estimates. The browser batches
  changes and reuses cached levels and estimates when the structure changes.
- Live windows mirror rendered content in a sandboxed iframe. The opener
  removes embedded controls and scripts and sets a restrictive content
  security policy. Closing the originating tab ends live updates.

### Prompts and external data

- Monaco registers a Super Edit context action on each notebook editor for
  a single selection. It commits pending typing and captures the selected
  offsets before opening the shared preview. The context action requires a
  selection even if the menu loses focus.
- The Note context menu snapshots the textarea selection or maps a rendered
  range to the same occurrence in the source. If the number of occurrences
  differs or Markdown syntax interrupts the match, it opens the editor for
  explicit selection. Shift+right-click bypasses the custom menu.
- The Super Edit shortcut explicitly commits pending Monaco input before
  opening the dialog. A blur save may update the cell version while the
  dialog opens. Preview rechecks the original text and records the version
  used by Apply, which still checks both text and version.
- Super Edit uses the selected provider with the cell text, selection,
  instruction and preceding context. It runs the context and request
  extension hooks and requests a text proposal without notebook tool calls.
  Applying the proposal checks the original cell version and text.
- Quick continuation inserts a Prompt through the usual add route, reads
  its ID from `X-Dialeng-Cell` and invokes its Run control. A response
  prefill travels with one run as `response_prefix`. Dialeng asks for the
  continuation and preserves the prefix in the completed reply.
- The browser converts uploads, clipboard images and single-frame captures
  to bounded JPEGs. The image route verifies the version and decodes the
  image with Pillow before appending a content-addressed Markdown reference.
  Jupyter attachments persist with the cell. Saving omits unreferenced
  Dialeng images. Only referenced images enter eligible multimodal messages.
- The research route runs DDGS in a worker thread using the explicit query.
  The browser inserts only selected excerpts and numbered HTTP(S) links.
  The Anki route uses genanki to package escaped text in a temporary directory.
  Deck name and card front determine the note GUID.

Run `uv run pytest tests/test_cell_tools.py tests/e2e/test_cell_tools.py`
to check serialization, provider input, browser interactions and exports.
The browser tests use a deterministic provider, fixed search results and a
canvas stream for screen capture.
