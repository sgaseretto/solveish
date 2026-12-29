"""Semantic browser assertions and interactions."""

from __future__ import annotations

import re
from urllib.parse import quote

from playwright.sync_api import Page, expect


def open_notebook(page: Page, base_url: str, name: str, *, close_kernel_modal: bool = True) -> None:
    page.goto(f"{base_url}/dialeng/?name={quote(name)}")
    expect(page.locator("#cells")).to_be_visible()
    expect(page.locator("#cells > .cell").first).to_be_visible()
    if close_kernel_modal:
        modal = page.locator("#kernel-modal-overlay")
        if modal.count() and "visible" in (modal.get_attribute("class") or ""):
            modal.get_by_role("button", name="Cancel").click()
            expect(modal).not_to_have_class("visible")


def cell_ids(page: Page) -> list[str]:
    return page.locator("#cells > .cell").evaluate_all(
        "cells => cells.map(cell => cell.id.replace('cell-', ''))"
    )


def expect_cell_count(page: Page, count: int) -> None:
    expect(page.locator("#cells > .cell")).to_have_count(count)


def attach_local_kernel(page: Page) -> None:
    modal = page.locator("#kernel-modal-overlay")
    if "visible" not in (modal.get_attribute("class") or ""):
        page.locator("#kernel-status-bar").click()
        expect(modal).to_have_class(re.compile(r"\bvisible\b"))
    modal.locator('.kernel-option[data-kernel="local"]').click()
    modal.get_by_role("button", name="Apply").click()
    expect(modal).not_to_have_class("visible")
    # A clean environment may need to build Matplotlib's font cache before the
    # first local kernel becomes ready. The UI must remain initializing until
    # notebook setup has actually completed rather than exposing a false idle.
    expect(page.locator("#kernel-dot")).to_have_attribute("title", "Kernel: idle", timeout=45_000)


def run_prompt(page: Page, cell_id: str) -> None:
    cell = page.locator(f"#cell-{cell_id}")
    version = cell.locator(f"#version-{cell_id}").input_value()
    with page.expect_response(
        lambda response: response.url.endswith(f"/cell/{cell_id}/run"),
        timeout=120_000,
    ) as completed:
        cell.locator(".btn-run").click()
    assert completed.value.ok, completed.value.text()
    expect(cell.locator(f"#version-{cell_id}")).not_to_have_value(version, timeout=20_000)
    expect(cell.locator(".btn-run")).to_be_visible(timeout=20_000)


def edit_prompt_input(page: Page, cell_id: str, value: str) -> None:
    cell = page.locator(f"#cell-{cell_id}")
    textarea = cell.locator('textarea[name="prompt_source"]')
    if not textarea.is_visible():
        cell.locator(".prompt-preview").dblclick()
    expect(textarea).to_be_visible()
    textarea.fill(value)
    with page.expect_response(lambda response: response.url.endswith(f"/{cell_id}/source")):
        textarea.blur()
    preview = cell.locator(".prompt-preview")
    if preview.count():
        expect(preview).to_contain_text(value)
    else:
        expect(textarea).to_have_value(value)


def edit_prompt_output(page: Page, cell_id: str, value: str) -> None:
    cell = page.locator(f"#cell-{cell_id}")
    textarea = cell.locator('textarea[name="output"]')
    cell.locator(".ai-preview").dblclick()
    expect(textarea).to_be_visible()
    textarea.fill(value)
    with page.expect_response(lambda response: response.url.endswith(f"/{cell_id}/output")):
        textarea.blur()
    expect(cell.locator(".ai-preview")).to_contain_text(value)


def edit_note(page, cid, text, *, blur=True):
    source = page.locator(f"#source-{cid}")
    if not source.is_visible():
        page.locator(f"#preview-{cid}").dblclick()
    source.fill(text)
    if blur:
        with page.expect_response(lambda r: r.url.endswith(f"/{cid}/source")) as saved:
            source.press("Escape")
        assert saved.value.ok
        expect(page.locator(f"#preview-{cid}")).to_contain_text(text)


def add_cell_at(page, pos, kind):
    before = cell_ids(page)
    row = page.locator("#cells > .add-row").nth(pos)
    row.get_by_role("button", name=kind, exact=True).click()
    expect_cell_count(page, len(before) + 1)
    after = cell_ids(page)
    assert after[:pos] + after[pos + 1:] == before
    return after[pos]


def move_cell(page, cid, direction):
    ids = cell_ids(page)
    target = ids.index(cid) + (1 if direction == "down" else -1)
    ids.remove(cid)
    ids.insert(target, cid)
    page.locator(f"#cell-{cid} button[title='Move {direction}']").click()
    expect(page.locator("#cells > .cell").nth(target)).to_have_id(f"cell-{cid}")
    assert cell_ids(page) == ids


def delete_cell(page, cid):
    page.locator(f"#cell-{cid} .btn-delete").click()
    expect(page.locator(f"#cell-{cid}")).to_have_count(0)
