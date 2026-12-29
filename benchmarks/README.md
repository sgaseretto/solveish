# Dialeng Performance Benchmarks

Run the reproducible server-side baseline from the repository root:

```bash
uv run python benchmarks/performance_baseline.py
```

The default run measures notebook serialization, notebook loading, prompt
context construction, and file-explorer directory scans for 20, 100, and 250
cells. Results are JSON so they can be compared in CI or attached to a pull
request.

```bash
uv run python benchmarks/performance_baseline.py \
  --sizes 20,100,250 \
  --repeats 10 \
  --output tmp/performance-baseline.json
```

## Local HTTP connections in Chromium

With the development dependencies and Playwright Chromium installed, run

```bash
uv run python -m benchmarks.loopback_http \
  --sizes 30,250,500 --pairs 4 --cycles 8 \
  --output test-results/loopback-main.json
```

The benchmark starts two temporary Dialeng servers on loopback with the
deterministic test provider. One uses the normal local `Connection: close`
policy, the other permits reuse. Both use a 300-second idle timeout to
isolate active work from expired sockets. The benchmark warms each server,
alternates the policy order between pairs, and uses a fresh browser context
per trial. It never opens the running server's notebooks.

Each trial reloads a mixed Note, Code and Prompt dialog, times 50 sequential
uncached health checks, edits four Notes per cycle, then runs one add, move
and delete sequence per cycle in the middle of the dialog. It saves and
checks the persisted cell order and edited sources. No model runs.

Compare medians across trials at the same size. The JSON records milliseconds
for the following timings.

- `load` ends at the browser load event. `previews` ends at the last Markdown
  response observed before the health checks. `markdown` counts those responses.
- `batch` covers all edits and structural changes, excluding health checks
  and Save. Operation timings include the server acknowledgement and a layout
  read. They can overlap background preview requests.
- `structural` covers just the add, move and delete cycles within `batch`.
- `reconcile` measures the synchronous portion of `reconcileCellStructure`
  inside each structural change. It is already included in the operation time.
- `connections` counts distinct Chromium connection IDs across the reload,
  health checks, edits and Save. `responses` counts local network responses.

These benchmarks are diagnostic tools. Browser scheduling and background
requests can vary between trials, so small differences need repeated runs.

## Incremental cell updates in Chromium

Use the same workload to compare two ways to apply the server's cell order.

```bash
uv run python -m benchmarks.loopback_http --compare-dom \
  --sizes 30,250,500 --pairs 4 --cycles 8 \
  --output test-results/dom-comparison.json
```

Both servers close direct local HTTP connections. The `full` trial overrides
only the browser's `dialengStructure.apply` method with the previous fragment
and `replaceChildren` implementation. The `incremental` trial runs the shipped
code. Neither changes the server's FastHTML fragments or WebSocket messages.
The summary compares median `structural` time across trials at each size.
With the settings above, each trial includes eight adds, eight moves and
eight deletes. Inspect `reconcile` in the JSON to isolate synchronous browser
work within those 24 operations. Each trial checks the alternating cells and
add rows, cell IDs, final order and saved edits.
