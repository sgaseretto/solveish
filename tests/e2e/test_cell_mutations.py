"""Backend-authoritative cell structure operations."""

import pytest
from playwright.sync_api import expect

from .support.assertions import (
    attach_local_kernel,
    cell_ids,
    expect_cell_count,
    open_notebook,
)


pytestmark = pytest.mark.e2e


def test_long_moves_only_relocate_the_moved_pair(page, e2e_server):
    open_notebook(page, e2e_server["base_url"], "long")
    # Observe direct children to catch detach/reattach even when IDs, order
    # and editor objects would look correct after a full rebuild.
    page.evaluate("""() => {
        const root = document.getElementById('cells');
        const original = [...root.children];
        const cell = original[1];
        const row = original[2];
        const ids = getOrderedCells().map(c => c.id.slice(5));
        const observer = new MutationObserver(() => {});
        observer.observe(root, {childList: true});
        function check(order, expected, moved) {
            if (!reconcileCellStructure({orderedIds: order, preserveViewportCellId: ids[0]}))
                throw Error('Reconciliation failed');
            const records = observer.takeRecords();
            const detached = records.flatMap(r => [...r.removedNodes]);
            if (detached.length !== (moved ? 2 : 0) ||
                detached.some(node => node !== cell && node !== row))
                throw Error('Unexpected nodes detached');
            if (root.children.length !== expected.length ||
                expected.some((node, i) => root.children[i] !== node))
                throw Error('Cell or add-row identity changed');
        }
        check(ids, original, false);
        check([...ids.slice(1), ids[0]], [original[0], ...original.slice(3), cell, row], true);
        check(ids, original, true);
        observer.disconnect();
    }""")


def test_detached_controls_do_not_refresh_unrelated_notes(page, e2e_server):
    from .support.project_factory import CellSpec

    e2e_server["project"].write_notebook("previews", [
        CellSpec("note", "First", "note0001"),
        CellSpec("note", "Second", "note0002"),
    ])
    open_notebook(page, e2e_server["base_url"], "previews")
    first = page.locator("#preview-note0001")
    second = page.locator("#preview-note0002")
    before = int(first.get_attribute("data-render-version"))
    other = int(second.get_attribute("data-render-version"))

    # Reproduce a move control disappearing before the delayed settle handler.
    # Queue a real cell target last so its preview acts as a completion signal.
    page.evaluate("""() => {
        const settle = target => document.dispatchEvent(
            new CustomEvent('htmx:afterSettle', {detail: {target}}));
        const button = document.querySelector('#cell-note0001 [title="Move down"]');
        settle(button);
        button.remove();
        settle(document.getElementById('cell-note0002'));
    }""")
    expect(second).to_have_attribute("data-render-version", str(other + 1))
    expect(first).to_have_attribute("data-render-version", str(before))

    # Replacing the entire list must still initialize both live previews.
    page.evaluate("""() => {
        const target = document.getElementById('cells').cloneNode(false);
        document.dispatchEvent(new CustomEvent('htmx:afterSettle', {detail: {target}}));
    }""")
    expect(first).to_have_attribute("data-render-version", str(before + 1))
    expect(second).to_have_attribute("data-render-version", str(other + 2))


def test_add_convert_move_duplicate_merge_and_delete(page, e2e_server):
    open_notebook(page, e2e_server["base_url"], "mutations", close_kernel_modal=False)
    attach_local_kernel(page)
    expect_cell_count(page, 3)

    first = page.locator("#cell-mut00001")
    first.locator(".btn-run").click()
    expect(first.locator(".cell-output")).to_contain_text("", timeout=20_000)
    expect(first.locator(".cell-meta")).to_contain_text("[1]", timeout=20_000)

    with page.expect_response(lambda response: response.url.endswith("/type")):
        first.locator(".type-select").select_option("note")
    expect(first).to_have_attribute("data-type", "note")
    expect(first).to_contain_text("first = 1")

    with page.expect_response(lambda response: response.url.endswith("/type")):
        first.locator(".type-select").select_option("prompt")
    expect(first).to_have_attribute("data-type", "prompt")
    expect(first.locator('textarea[name="prompt_source"]')).to_have_value("first = 1")

    page.locator("#cells > .add-row").last.get_by_role("button", name="Code").click()
    expect_cell_count(page, 4)
    added_id = cell_ids(page)[-1]

    before_move = cell_ids(page)
    page.locator("#cell-mut00002 button[title='Move down']").click()
    page.wait_for_function(
        "before => [...document.querySelectorAll('#cells > .cell')].map(c => c.id).join(',') !== before",
        arg=",".join(f"cell-{cell_id}" for cell_id in before_move),
    )
    assert cell_ids(page).index("mut00002") == before_move.index("mut00002") + 1

    duplicate_source_id = cell_ids(page)[0]
    page.locator(f"#cell-{duplicate_source_id} .cell-header").click()
    page.keyboard.press("q")
    expect_cell_count(page, 5)

    merge_id = cell_ids(page)[1]
    page.locator(f"#cell-{merge_id} .cell-header").click()
    page.keyboard.press("Shift+M")
    expect_cell_count(page, 4)

    page.locator(f"#cell-{added_id} button[title^='Delete']").click()
    expect_cell_count(page, 3)


def test_clipboard_preserves_prompt_and_saved_order(page, e2e_server):
    from dialeng.document.notebook import Notebook
    from .support.project_factory import CellSpec

    path = e2e_server["project"].write_notebook("clipboard", [
        CellSpec("note", "Start", "start001"),
        CellSpec("prompt", "Why?", "ask00001", "Because."),
        CellSpec("code", "result = 42", "code0001"),
    ])
    open_notebook(page, e2e_server["base_url"], "clipboard")

    def command(cell_id, key):
        page.locator(f"#cell-{cell_id} .cell-header").click()
        page.keyboard.press(key)

    command("ask00001", "x")
    command("code0001", "v")
    expect(page.locator("#cells > .cell").last).to_have_id("cell-ask00001")
    expect(page.locator("#cell-ask00001 .ai-preview")).to_contain_text("Because.")
    command("ask00001", "c")
    command("start001", "v")
    expect_cell_count(page, 4)
    copied = cell_ids(page)[1]
    expect(page.locator(f"#prompt-{copied}")).to_have_value("Why?")
    expect(page.locator("#cells > .add-row")).to_have_count(5)
    with page.expect_response(lambda response: response.url.endswith("/save")) as saved:
        page.locator("#save-btn").click()
    assert saved.value.ok
    notebook = Notebook.load(path)
    assert [c.id for c in notebook.cells] == ["start001", copied, "code0001", "ask00001"]
    assert [c.source for c in notebook.cells] == ["Start", "Why?", "result = 42", "Why?"]
    assert notebook.cells[-1].output == "Because."


def test_multi_cell_paste_and_delete_to_empty_in_two_tabs(page, browser_context, e2e_server):
    peer = browser_context.new_page()
    for tab in (page, peer):
        open_notebook(tab, e2e_server["base_url"], "mutations")
    page.locator("#cell-mut00001 .cell-header").click()
    page.locator("#cell-mut00002 .cell-header").click(modifiers=["Shift"])
    page.keyboard.press("c")
    page.locator("#cell-mut00003 .cell-header").click()
    with page.expect_response(lambda response: response.url.endswith("/paste")) as paste:
        page.keyboard.press("v")
    assert paste.value.ok
    for tab in (page, peer):
        expect_cell_count(tab, 5)
        expect(tab.locator("#cells > .add-row")).to_have_count(6)
        expect(tab.locator("#cells > .cell").last).to_contain_text("Middle")
    assert cell_ids(page) == cell_ids(peer)
    for remaining in reversed(range(5)):
        page.locator("#cells > .cell").first.locator("button[title^='Delete']").click()
        for tab in (page, peer):
            expect_cell_count(tab, remaining)
            expect(tab.locator("#cells > .add-row")).to_have_count(remaining + 1)
    page.locator("#cells > .add-row").get_by_role("button", name="Prompt").click()
    for tab in (page, peer):
        expect_cell_count(tab, 1)
        expect(tab.locator("#cells > .cell")).to_have_attribute("data-type", "prompt")
        expect(tab.locator("#cells > .add-row")).to_have_count(2)


def test_editor_delete_word_and_command_shortcuts(page, e2e_server):
    open_notebook(page, e2e_server["base_url"], "providers")
    cell = page.locator("#cell-pro00001")
    source = cell.locator('textarea[name="prompt_source"]')
    source.fill("Keep this")
    source.evaluate("el => el.setSelectionRange(5, 9)")
    source.press("Control+Backspace")
    expect(source).to_have_value("Keep ")
    with page.expect_response(lambda res: res.url.endswith("/source")):
        source.press("Escape")
    cell.locator(".cell-header").click()
    mutations = []
    page.on("request", lambda req: mutations.append(req.url) if req.url.endswith("/type") else None)
    for key, target in [("K", "note"), ("L", "prompt"), ("K", "note")]:
        with page.expect_response(lambda res: res.url.endswith("/type")) as change:
            page.keyboard.press(f"Control+Shift+{key}")
        assert change.value.ok
        expect(cell).to_have_attribute("data-type", target)
    assert len(mutations) == 3
    expect(cell).to_contain_text("Keep")
    cell.locator(".cell-header").click()
    collapses = []
    page.on("request", lambda req: collapses.append(req.url) if req.url.endswith("/collapse-section") else None)
    with page.expect_response(lambda res: res.url.endswith("/collapse-section")):
        page.keyboard.press("i")
    with page.expect_response(lambda res: res.url.endswith("/save")) as save:
        page.keyboard.press("s")
        page.keyboard.press("s")
    assert save.value.ok
    assert len(collapses) == 1
