"""Compare the UI, context inspector and messages delivered to a real provider interface."""
import json

import pytest
from playwright.sync_api import expect

from dialeng.document.notebook import Notebook
from .support.assertions import (
    add_cell_at, attach_local_kernel, cell_ids, delete_cell, edit_note,
    edit_prompt_input, edit_prompt_output, move_cell,
    expect_cell_count, open_notebook, run_prompt,
)
from .support.project_factory import CellSpec

pytestmark = pytest.mark.e2e
ASK = "probe001"


def _open(page, server, before=(), after=()):
    path = server["project"].write_notebook("probe", [
        *before, CellSpec("prompt", "E2E echo context", ASK), *after,
        CellSpec("note", "Never in context", "tail0001"),
    ], mode="concise")
    open_notebook(page, server["base_url"], "probe", close_kernel_modal=False)
    attach_local_kernel(page)
    return path


def _check(page, expected):
    ids = cell_ids(page)
    assert len(ids) == len(set(ids))
    expect(page.locator("#cells > .add-row")).to_have_count(len(ids) + 1)
    run_prompt(page, ASK)
    messages = json.loads(page.locator(f"#output-{ASK}").input_value())
    assert messages == [
        {"role": role, "content": text}
        for _, role, text in expected
    ]
    with page.expect_response(lambda r: r.url.endswith(f"/{ASK}/context")) as inspector:
        page.locator(f"#cell-{ASK} [title='Inspect LLM context']").click()
    report = inspector.value.json()
    assert [(item["cell_id"], item["index"]) for item in report["included_cells"]] == [
        (cid, ids.index(cid)) for cid in dict.fromkeys(cid for cid, _, _ in expected)
    ]
    expect(page.locator(".context-inspector-close")).to_be_visible()
    page.locator(".context-inspector-close").click()


def test_context_follows_edits_and_prompt_boundary(page, e2e_server):
    _open(page, e2e_server, [CellSpec("note", "Alpha", "note0001")],
          [CellSpec("note", "Below", "note0002")])
    a = ("note0001", "user", "Alpha")
    below = ("note0002", "user", "Below")
    _check(page, [a])
    cid = add_cell_at(page, 1, "Note")
    edit_note(page, cid, "Beta")
    b = (cid, "user", "Beta")
    _check(page, [a, b])
    move_cell(page, cid, "up")
    _check(page, [b, a])
    move_cell(page, ASK, "up")
    _check(page, [b])
    move_cell(page, ASK, "down")
    _check(page, [b, a])
    move_cell(page, "note0002", "up")
    _check(page, [b, a, below])
    delete_cell(page, "note0001")
    _check(page, [b, below])
    delete_cell(page, cid)
    _check(page, [below])
    delete_cell(page, "note0002")
    _check(page, [])


def test_many_blank_cells_and_sparse_edits(page, e2e_server):
    path = _open(page, e2e_server, [CellSpec("note", "Alpha", "note0001")])
    a = ("note0001", "user", "Alpha")
    # Burst clicks at one insertion point before the first response arrives.
    page.locator("#cells > .add-row").nth(1).evaluate("""row => {
        const buttons = [...row.querySelectorAll('button')];
        for (let i = 0; i < 30; ++i) buttons[i % 3].click();
    }""")
    expect(page.locator("#cells > .cell")).to_have_count(33, timeout=20000)
    ids = cell_ids(page)
    assert ids[0] == a[0] and ids[-2] == ASK
    _check(page, [a])
    first, last = ids[2], ids[29]
    edit_note(page, first, "First")
    f = (first, "user", "First")
    _check(page, [a, f])
    edit_note(page, last, "Last")
    z = (last, "user", "Last")
    _check(page, [a, f, z])
    edit_prompt_input(page, ids[15], "Middle question")
    q = (ids[15], "user", "Middle question")
    _check(page, [a, f, q, z])
    for i in (1, 10, 30):
        delete_cell(page, ids[i])
        _check(page, [a, f, q, z])
    move_cell(page, first, "up")
    _check(page, [f, a, q, z])
    delete_cell(page, ids[15])
    _check(page, [f, a, z])
    move_cell(page, last, "down")
    _check(page, [f, a])
    edit_note(page, first, "")
    _check(page, [a])
    with page.expect_response(lambda r: r.url.endswith("/probe/save")) as saved:
        page.locator("#save-btn").click()
    assert saved.value.ok
    order = cell_ids(page)
    assert [c.id for c in Notebook.load(path).cells] == order
    page.reload(timeout=30_000)
    expect_cell_count(page, len(order))
    assert cell_ids(page) == order
    _check(page, [a])


def test_unrun_monaco_edit_before_prompt(page, e2e_server):
    _open(page, e2e_server, [CellSpec("code", "", "snippet1")])
    editor = page.locator("#monaco-snippet1 .view-lines")
    editor.click()
    page.keyboard.insert_text("value = 42")
    expect(page.locator("#source-snippet1")).to_have_value("value = 42")
    _check(page, [("snippet1", "user", [{"type": "text", "text": "```python\nvalue = 42\n```"}])])


def test_run_after_delayed_note_edit(page, e2e_server):
    _open(page, e2e_server, [CellSpec("note", "Old", "note0001")])
    pending = []
    page.route("**/note0001/source", lambda route: pending.append(route))
    edit_note(page, "note0001", "Fresh", blur=False)
    with page.expect_response(lambda r: r.url.endswith(f"/{ASK}/run"), timeout=8000) as run:
        with page.expect_request("**/note0001/source"):
            page.locator(f"#cell-{ASK} .btn-run").click()
        page.wait_for_timeout(200)
        pending[0].continue_()
    assert run.value.ok
    expect(page.locator(f"#output-{ASK}")).to_have_value(json.dumps([{"role": "user", "content": "Fresh"}]))


def test_visibility_and_edited_reply_after_cut_paste(page, browser_context, e2e_server):
    _open(page, e2e_server, [
        CellSpec("note", "Flag", "flag0001"),
        CellSpec("prompt", "Earlier", "early001", "Original"),
    ])
    peer = browser_context.new_page()
    open_notebook(peer, e2e_server["base_url"], "probe")
    note = ("flag0001", "user", "Flag")
    question = ("early001", "user", "Earlier")
    reply = ("early001", "assistant", "Original")
    _check(page, [note, question, reply])
    page.locator("#cell-flag0001 [title^='Toggle pin']").click()
    _check(page, [note, question, reply])
    page.locator("#cell-flag0001 [title^='Toggle AI visibility']").click()
    _check(page, [question, reply])
    edit_prompt_output(page, "early001", "Edited")
    reply = ("early001", "assistant", "Edited")
    _check(page, [question, reply])
    edit_prompt_input(page, "early001", "Revised")
    question = ("early001", "user", "Revised")
    _check(page, [question, reply])
    page.locator("#cell-early001 .cell-header").click()
    page.keyboard.press("x")
    page.locator(f"#cell-{ASK} .cell-header").click()
    page.keyboard.press("v")
    for tab in (page, peer):
        expect(tab.locator("#cells > .cell").nth(2)).to_have_id("cell-early001")
        expect(tab.locator("#cell-early001 .ai-preview")).to_contain_text("Edited")
    _check(page, [])
    move_cell(peer, "early001", "up")
    expect(page.locator("#cells > .cell").nth(1)).to_have_id("cell-early001")
    _check(page, [question, reply])
    page.locator("#cell-flag0001 [title^='Toggle AI visibility']").click()
    _check(page, [note, question, reply])


def test_monaco_save_without_blur_then_edit_and_execute(page, e2e_server):
    path = _open(page, e2e_server, [CellSpec("code", "", "snippet1")])
    editor = page.locator("#monaco-snippet1 .view-lines")
    editor.click()
    page.keyboard.insert_text("print(123)")
    with page.expect_response(lambda r: r.url.endswith("/probe/save")) as save:
        page.keyboard.press("ControlOrMeta+s")
    assert save.value.ok
    assert Notebook.load(path).cells[0].source == "print(123)"
    editor.click()
    page.keyboard.press("End")
    page.keyboard.insert_text("  # updated")
    page.locator("#cell-snippet1 .btn-run").click()
    expect(page.locator("#output-snippet1")).to_contain_text("123", timeout=15000)
    run_prompt(page, ASK)
    messages = json.loads(page.locator(f"#output-{ASK}").input_value())
    assert len(messages) == 1
    blocks = messages[0]["content"]
    assert "print(123)  # updated" in blocks[0]["text"]
    assert "123" in blocks[1]["text"]
