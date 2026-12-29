"""Compare local HTTP or DOM update policies on disposable notebooks in Chromium."""

from __future__ import annotations

import argparse
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path

import httpx
from playwright.sync_api import sync_playwright

from benchmarks.performance_baseline import build_notebook
from dialeng.document.notebook import Notebook
from tests.e2e.support.project_factory import E2EProject


# Only the comparison subprocess disables the middleware. Keep the timeout
# identical and longer than a trial, so socket expiration cannot bias latency.
SERVER = """
import sys
import uvicorn
from dialeng.app import app
from dialeng.services.loopback_http import LoopbackHTTPMiddleware

if sys.argv[2] == "reuse":
    app.user_middleware = [m for m in app.user_middleware if m.cls is not LoopbackHTTPMiddleware]
uvicorn.run(app, host="127.0.0.1", port=int(sys.argv[1]), timeout_keep_alive=300, access_log=False, log_level="warning")
"""


@contextmanager
def server(root, policy):
    project = E2EProject(root / "project")
    project.write_config()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    env = dict(
        os.environ,
        DIALENG_E2E="1",
        DIALENG_NOTEBOOKS_DIR=str(project.root),
        HOME=str(root),
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", SERVER, str(port), policy],
        env=env,
        stdout=subprocess.DEVNULL,
    )
    try:
        with httpx.Client(base_url=url, trust_env=False) as client:
            for _ in range(200):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited during startup")
                try:
                    health = client.get("/healthz").raise_for_status()
                    assert health.json()["e2e"]
                    assert (health.headers.get("connection") == "close") == (
                        policy == "close"
                    )
                    break
                except httpx.ConnectError:
                    time.sleep(0.05)
            else:
                raise TimeoutError("Server startup")
        yield url, project.root
    finally:
        proc.terminate()
        proc.wait(timeout=15)


def trial(browser, instance, size, name, cycles, policy):
    url, root = instance
    notebook = build_notebook(size)
    notebook.id = name
    path = root / f"{name}.ipynb"
    notebook.save(path)
    ids = [cell.id for cell in notebook.cells]
    notes = [c.id for c in notebook.cells if c.cell_type == "note"]
    page = browser.new_page(viewport={"width": 1440, "height": 960})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.on("response", lambda r: errors.append(r.status) if r.status >= 400 else None)
    page.add_init_script("performance.setResourceTimingBufferSize(10000)")
    cdp = page.context.new_cdp_session(page)
    cdp.send("Network.enable")
    connections = []

    def record(event):
        response = event["response"]
        if response["url"].startswith(url + "/") and not response.get("fromDiskCache"):
            connections.append(response["connectionId"])

    cdp.on("Network.responseReceived", record)
    try:
        page.goto(f"{url}/dialeng/?name={name}")
        ready = """n => isWebSocketHealthy() && performance.getEntriesByType('resource')
            .filter(e => e.name.endsWith('/render-markdown')).length >= n"""
        page.wait_for_function(ready, arg=len(notes))
        connections.clear()
        page.reload()
        page.wait_for_function(ready, arg=len(notes))
        page.locator("#kernel-modal-overlay").get_by_role(
            "button", name="Cancel"
        ).click()
        page.wait_for_timeout(400)
        data = page.evaluate(
            Path(__file__).with_suffix(".js").read_text(), [notes, cycles, policy]
        )
        assert not errors, errors
        assert data.pop("ids") == ids
        saved = Notebook.load(path)
        assert [c.id for c in saved.cells] == ids
        for cid, source in data.pop("edits").items():
            assert saved.get_cell(cid).source == source
        return {
            **data,
            "connections": len(set(connections)),
            "responses": len(connections),
        }
    finally:
        page.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sizes", default="30,250,500")
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--cycles", type=int, default=8)
    parser.add_argument(
        "--compare-dom",
        action="store_true",
        help="Compare full and incremental updates with normal local HTTP settings",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    sizes = [int(s) for s in args.sizes.split(",")]
    if min(sizes) < 6 or min(args.pairs, args.cycles) < 1:
        parser.error("Use sizes >= 6 and positive pairs and cycles")
    results = []
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
        policies = ("full", "incremental") if args.compare_dom else ("close", "reuse")
        instances = {
            policy: stack.enter_context(
                server(Path(tmp) / policy, "reuse" if policy == "reuse" else "close")
            )
            for policy in policies
        }
        pw = stack.enter_context(sync_playwright())
        browser = pw.chromium.launch()
        stack.callback(browser.close)
        for policy, instance in instances.items():
            trial(browser, instance, 12, "warmup", 1, policy)
        for pair in range(args.pairs):
            for size in sizes:
                name = f"bench{size}r{pair}"
                for policy in policies if pair % 2 == 0 else reversed(policies):
                    data = trial(
                        browser, instances[policy], size, name, args.cycles, policy
                    )
                    results.append(dict(size=size, policy=policy, pair=pair, **data))
                    args.output.write_text(json.dumps(results, indent=2))
                    print(
                        size,
                        pair,
                        policy,
                        {
                            k: round(
                                statistics.median(v) if isinstance(v, list) else v, 2
                            )
                            for k, v in data.items()
                        },
                        flush=True,
                    )
    if args.compare_dom:
        print("Median time for all add, move and delete cycles")
        for size in sizes:
            full, incremental = (
                statistics.median(
                    row["structural"]
                    for row in results
                    if row["size"] == size and row["policy"] == policy
                )
                for policy in policies
            )
            print(
                f"{size} cells  full {full:.1f} ms  incremental {incremental:.1f} ms  "
                f"time saved {1 - incremental / full:.1%}"
            )


if __name__ == "__main__":
    main()
