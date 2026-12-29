"""Opt-in browser validation against the real OpenAI Codex transport."""

from __future__ import annotations

import os
import re

import pytest
from playwright.sync_api import expect

from .support.assertions import attach_local_kernel, open_notebook


pytestmark = [
    pytest.mark.external_openai,
    pytest.mark.skipif(
        os.environ.get("DIALENG_RUN_EXTERNAL_OPENAI") != "1",
        reason="set DIALENG_RUN_EXTERNAL_OPENAI=1 to use stored Codex authentication",
    ),
]


def _open_codex(page, server, name: str):
    auth = page.request.get(f"{server['base_url']}/auth/openai/status")
    assert auth.ok
    assert auth.json().get("authenticated"), (
        "OpenAI Codex is not authenticated. Connect OAuth or set "
        "DIALENG_OPENAI_CODEX_ACCESS_TOKEN before running external tests."
    )
    open_notebook(page, server["base_url"], name, close_kernel_modal=False)
    attach_local_kernel(page)
    expect(page.locator("#provider-select")).to_have_value("openai_codex")
    expect(page.locator("#model-select")).not_to_have_value("", timeout=20_000)
    status = page.request.get(f"{server['base_url']}/dialeng/{name}/llm/status").json()
    codex = next(p for p in status["providers"] if p["id"] == "openai_codex")
    assert status["selected_model"] in {model["id"] for model in codex["models"]}
    expect(page.locator("#model-select")).to_have_value(status["selected_model"])
    return status["selected_model"]


def _run_prompt(page, cell_id: str, expected) -> dict:
    cell = page.locator(f"#cell-{cell_id}")
    with page.expect_response(
        lambda response: response.url.endswith(f"/cell/{cell_id}/run"),
        timeout=120_000,
    ) as completed:
        page.evaluate(
            "cellId => clickCellRunButton(document.getElementById(`cell-${cellId}`), {advance: false})",
            cell_id,
        )
    assert completed.value.ok, completed.value.text()
    expect(cell.locator(".ai-preview")).to_contain_text(expected, timeout=120_000)
    expect(cell.locator(".btn-run")).to_be_visible(timeout=120_000)
    expect(cell).not_to_have_class(re.compile(r"\bstreaming\b"), timeout=120_000)
    page.wait_for_timeout(150)
    return completed.value.headers


def _run_code(page, cell_id: str, expected_output: str) -> None:
    cell = page.locator(f"#cell-{cell_id}")
    cell.locator(".btn-run").click()
    expect(cell.locator(".cell-output")).to_contain_text(expected_output, timeout=60_000)


def test_real_codex_uses_current_notebook_context(external_codex_page, external_codex_server):
    page = external_codex_page
    _open_codex(page, external_codex_server, "codex-context")
    _run_prompt(page, "cdxprm01", "Jane Doe")
    expect(page.locator("#cell-cdxprm01 .ai-preview")).not_to_contain_text("Joe Doe")


def test_real_codex_receives_code_cell_images(external_codex_page, external_codex_server):
    page = external_codex_page
    _open_codex(page, external_codex_server, "codex-image")
    page.locator("#cell-cdximg01 .btn-run").click()
    expect(page.locator("#cell-cdximg01 img.mime-image")).to_be_visible()
    _run_prompt(page, "cdxprm02", re.compile("red", re.IGNORECASE))
    expect(page.locator("#cell-cdxprm02 .ai-preview")).to_contain_text(
        re.compile("blue", re.IGNORECASE)
    )


def test_real_codex_calls_kernel_tools(external_codex_page, external_codex_server):
    page = external_codex_page
    _open_codex(page, external_codex_server, "codex-tool")
    _run_code(page, "cdxtol01", "DIALENG_TOOL_READY")
    _run_prompt(page, "cdxprm03", "DIALENG_TOOL_OK:notebook")


def test_real_codex_loads_project_skills(external_codex_page, external_codex_server):
    page = external_codex_page
    _open_codex(page, external_codex_server, "codex-skill")
    _run_prompt(page, "cdxprm04", "DIALENG_SKILL_OK")


def test_real_codex_output_saves_and_reloads(external_codex_page, external_codex_server):
    page = external_codex_page
    model = _open_codex(page, external_codex_server, "codex-persistence")
    _run_prompt(page, "cdxprm05", "DIALENG_PERSIST_OK")
    expect(page.locator("#cell-cdxprm05 .prompt-diagnostics")).to_contain_text(model)
    expect(page.locator("#notebook-llm-usage")).not_to_have_text("0 tok")
    expect(page.locator("#notebook-save-state")).to_have_class(
        "notebook-save-state modified", timeout=20_000
    )
    with page.expect_response(lambda response: response.url.endswith("/save")) as saved:
        page.locator("#save-btn").click()
    assert saved.value.ok, saved.value.text()
    expect(page.locator("#notebook-save-state")).to_have_class(
        "notebook-save-state saved", timeout=20_000
    )
    page.reload()
    expect(page.locator("#cell-cdxprm05 .ai-preview")).to_contain_text(
        "DIALENG_PERSIST_OK"
    )
    expect(page.locator("#cell-cdxprm05 .prompt-diagnostics")).to_contain_text(model)


def test_real_codex_explains_dialog_context(external_codex_page, external_codex_server):
    """Ask about product defaults in a synthetic notebook without a source checkout."""
    from .support.project_factory import CellSpec

    page = external_codex_page
    external_codex_server["project"].write_notebook(
        "dialog-help",
        [CellSpec("prompt", "In a Dialeng dialog, what are the default character target "
                  "and unpinned cell limit for prompt context? Give both numbers.", "help0001")],
        mode="concise", provider="openai_codex", model="gpt-5.4",
    )
    _open_codex(page, external_codex_server, "dialog-help")
    _run_prompt(page, "help0001", re.compile(r"24[ ,]?000|24k", re.I))
    expect(page.locator("#cell-help0001 .ai-preview")).to_contain_text(re.compile(r"\b100\b"))


def test_real_codex_follows_changed_cell_order(external_codex_page, external_codex_server):
    """A rerun must reflect only the markers still above the Prompt."""
    from .support.project_factory import CellSpec
    from .support.assertions import add_cell_at, delete_cell, edit_note, move_cell

    page = external_codex_page
    external_codex_server["project"].write_notebook("codex-order", [
        CellSpec("note", "Marker: ORCHID", "orchid01"),
        CellSpec("prompt", "List only the Marker values from the preceding notes, in order, "
                 "separated by single spaces. No other words.", "askorder"),
        CellSpec("note", "Marker: COPPER", "copper01"),
    ], mode="concise", provider="openai_codex", model="gpt-5.4")
    _open_codex(page, external_codex_server, "codex-order")

    def check(expected):
        _run_prompt(page, "askorder", expected)
        expect(page.locator("#cell-askorder .ai-preview")).to_have_text(expected)

    check("ORCHID")
    new = add_cell_at(page, 1, "Note")
    edit_note(page, new, "Marker: FROST")
    check("ORCHID FROST")
    move_cell(page, new, "up")
    check("FROST ORCHID")
    move_cell(page, "copper01", "up")
    check("FROST ORCHID COPPER")
    delete_cell(page, "orchid01")
    check("FROST COPPER")


def test_real_codex_super_edit_and_prefill(external_codex_page, external_codex_server):
    """The next Prompt sees the accepted replacement and keeps its opening."""
    page = external_codex_page
    _open_codex(page, external_codex_server, "codex-context")
    page.locator("#header-cdxnote1 .cell-tools-button").click()
    page.get_by_role("button", name="Super Edit").click()
    page.get_by_label("Describe the change").fill("Replace Jane Doe with Nora Green.")
    page.get_by_role("button", name="Preview edit").click()
    expect(page.get_by_label("Replacement")).to_have_value(
        re.compile("Nora Green"), timeout=120_000
    )
    expect(page.locator("#source-cdxnote1")).to_have_value("My name is Jane Doe.")
    page.get_by_role("button", name="Apply edit").click()
    expect(page.locator("#source-cdxnote1")).to_have_value(re.compile("Nora Green"))

    page.locator("#header-cdxprm01 .cell-tools-button").click()
    page.get_by_role("button", name="Prefill response").click()
    page.get_by_label("Opening text").fill("Name: ")
    with page.expect_response(
        lambda r: r.url.endswith("/cell/cdxprm01/run"), timeout=120_000
    ) as completed:
        page.get_by_role("button", name="Run with prefill").click()
    assert completed.value.ok
    expect(page.locator("#output-cdxprm01")).to_have_value(
        re.compile(r"^Name: .*Nora Green"), timeout=10_000
    )
