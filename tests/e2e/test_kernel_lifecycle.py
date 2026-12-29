"""Local-kernel and browser-connection lifecycle behavior."""

import pytest
from playwright.sync_api import expect

from .support.assertions import attach_local_kernel, open_notebook


pytestmark = pytest.mark.e2e


def test_kernel_attach_restart_terminate_and_reconnect(page, e2e_server):
    open_notebook(page, e2e_server["base_url"], "kernel", close_kernel_modal=False)
    attach_local_kernel(page)
    expect(page.locator("#kernel-dot")).to_have_attribute("title", "Kernel: idle")

    generation = page.evaluate(
        "async () => (await (await fetch('/dialeng/kernel/diagnostics')).json()).runtime.kernel_generation"
    )
    with page.expect_response(lambda response: response.url.endswith("/kernel/restart")):
        page.locator("button[title='Restart kernel']").click()
    page.wait_for_function(
        """async generation => {
            const response = await fetch('/dialeng/kernel/diagnostics');
            const data = await response.json();
            return data.runtime.kernel_generation > generation && data.kernel.is_alive;
        }""",
        arg=generation,
        timeout=20_000,
    )
    expect(page.locator("#kernel-dot")).to_have_attribute("title", "Kernel: idle", timeout=20_000)

    response = page.request.post(
        f"{e2e_server['base_url']}/dialeng/kernel/__e2e__/websocket/disconnect"
    )
    assert response.ok
    page.wait_for_function(
        """async () => {
            const response = await fetch('/dialeng/kernel/diagnostics');
            const data = await response.json();
            return data.runtime.websocket_clients === 1;
        }""",
        timeout=20_000,
    )

    response = page.request.post(
        f"{e2e_server['base_url']}/dialeng/kernel/__e2e__/kernel/terminate"
    )
    assert response.ok and response.json()["ok"]
    expect(page.locator("#kernel-dot")).to_have_attribute(
        "title", "Kernel: disconnected", timeout=10_000
    )

    with page.expect_response(lambda response: response.url.endswith("/kernel/restart")):
        page.locator("button[title='Restart kernel']").click()
    expect(page.locator("#kernel-dot")).to_have_attribute("title", "Kernel: idle", timeout=20_000)


def test_stalled_first_connection_recovers_missed_add(page, e2e_server):
    # Stall just the first handshake. A normal retry must join with the old
    # revisions and recover the add that was accepted while disconnected.
    page.add_init_script("""
        const NativeSocket = window.WebSocket;
        let first = true;
        window.WebSocket = new Proxy(NativeSocket, {
            construct(target, args) {
                if (!first) return new NativeSocket(...args);
                first = false;
                return {
                    readyState: NativeSocket.CONNECTING,
                    close() { this.onclose?.(); },
                };
            },
        });
    """)
    open_notebook(page, e2e_server["base_url"], "mutations")
    with page.expect_response(lambda res: "/cell/add?" in res.url) as added:
        page.locator("#cells > .add-row").first.get_by_role("button", name="Prompt").click()
    assert added.value.ok
    expect(page.locator("#cells > .cell")).to_have_count(4, timeout=18_000)
    expect(page.locator("#cells > .cell").first).to_have_attribute("data-type", "prompt")
    expect(page.locator("#cells > .add-row")).to_have_count(5)
