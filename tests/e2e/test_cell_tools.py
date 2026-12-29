"""Cell tools on disposable dialogs with deterministic AI responses."""

import re
import zipfile

import pytest
from playwright.sync_api import expect

from dialeng.document.notebook import Notebook
from .support.assertions import attach_local_kernel, edit_note, open_notebook
from .support.project_factory import CellSpec

pytestmark = pytest.mark.e2e


def start(page, server, kernel=False):
    path = server["project"].write_notebook(
        "features",
        [
            CellSpec("note", "# Analysis", "head0001"),
            CellSpec("note", "First paragraph", "note0001"),
            CellSpec("note", "## Nested", "head0002"),
            CellSpec("note", "More context", "note0002"),
            CellSpec("note", "# Results", "head0003"),
            CellSpec("prompt", "Summarize", "ask00001", "Old answer"),
            CellSpec("prompt", "", "fresh001"),
        ],
        mode="concise",
    )
    open_notebook(page, server["base_url"], "features", close_kernel_modal=not kernel)
    if kernel:
        attach_local_kernel(page)
    page.wait_for_function("isWebSocketHealthy()")
    return path


def tool(page, cid, name):
    page.locator(f"#header-{cid} .cell-tools-button").click()
    page.get_by_role("button", name=name, exact=True).click()


def save(page):
    with page.expect_response(lambda r: r.url.endswith("/features/save")) as saved:
        page.locator("#save-btn").click()
    assert saved.value.ok


def test_folding_history_and_export(page, e2e_server):
    path = start(page, e2e_server)
    badge = page.locator("#header-note0001 .cell-token-count")
    expect(badge).to_contain_text("~4 tok")
    edit_note(page, "note0001", "New paragraph")
    expect(page.locator("#preview-note0001")).to_contain_text("New paragraph")
    tool(page, "note0001", "Undo edit")
    expect(page.locator("#source-note0001")).to_have_value("First paragraph")
    tool(page, "note0001", "Redo edit")
    expect(page.locator("#source-note0001")).to_have_value("New paragraph")
    page.locator("#header-head0002 .section-fold").click()
    expect(page.locator("#cell-note0002")).to_be_hidden()
    page.locator("#header-head0001 .section-fold").click()
    expect(page.locator("#cell-head0002")).to_be_hidden()
    expect(page.locator("#cell-head0003")).to_be_visible()
    save(page)
    assert Notebook.load(path).get_cell("head0001").heading_collapsed
    open_notebook(page, e2e_server["base_url"], "features")
    expect(page.locator("#cell-note0001")).to_be_hidden()
    page.locator("#header-head0001 .section-fold").click()
    expect(page.locator("#cell-note0001")).to_be_visible()
    expect(page.locator("#cell-note0002")).to_be_hidden()
    tool(page, "ask00001", "Anki cards")
    with page.expect_download() as download:
        page.get_by_role("button", name="Download .apkg").click()
    with zipfile.ZipFile(download.value.path()) as deck:
        assert "collection.anki2" in deck.namelist()


def test_ai_edit_prefill_and_quick_continue(page, e2e_server):
    start(page, e2e_server, kernel=True)
    tool(page, "note0001", "Super Edit")
    page.get_by_label("Describe the change").fill("Shorten")
    page.get_by_role("button", name="Preview edit").click()
    expect(page.get_by_label("Replacement")).to_have_value(
        re.compile("E2E response:"), timeout=10000
    )
    page.get_by_label("Replacement").fill("Reviewed")
    page.get_by_role("button", name="Apply edit").click()
    expect(page.locator("#source-note0001")).to_have_value("Reviewed")
    tool(page, "ask00001", "Prefill response")
    page.get_by_label("Opening text").fill("Here goes: ")
    with page.expect_response(lambda r: r.url.endswith("/ask00001/run")) as run:
        page.get_by_role("button", name="Run with prefill").click()
    assert run.value.ok
    expect(page.locator("#output-ask00001")).to_have_value(
        re.compile("^Here goes: E2E response:")
    )
    tool(page, "ask00001", "Undo edit")
    expect(page.locator("#output-ask00001")).to_have_value("Old answer")
    with page.expect_response(lambda r: r.url.endswith("/run")) as continued:
        tool(page, "note0001", "Quick continuation")
    assert continued.value.ok
    inserted = page.locator("#cells > .cell").nth(2)
    expect(inserted).to_have_attribute("data-type", "prompt")
    expect(inserted.locator(".ai-preview")).to_contain_text("E2E response:")


def test_images_research_and_live_view(page, e2e_server):
    path = start(page, e2e_server)
    page.route(
        "**/features/research",
        lambda route: route.fulfill(
            json={
                "results": [
                    {
                        "title": "Example",
                        "url": "https://example.org/reference",
                        "snippet": "Example snippet",
                    }
                ]
            }
        ),
    )
    tool(page, "note0001", "Web research")
    page.get_by_label("Search the web").fill("example")
    page.get_by_role("button", name="Search", exact=True).click()
    page.locator(".cell-tools-dialog input[type=checkbox]").check()
    page.get_by_role("button", name="Insert selected citations").click()
    expect(page.locator("#preview-note0001 a")).to_have_attribute(
        "href", "https://example.org/reference"
    )
    with page.expect_popup() as event:
        tool(page, "note0002", "Live pop-out")
    popup = event.value
    expect(popup.frame_locator("iframe").locator("main")).to_contain_text(
        "More context"
    )
    edit_note(page, "note0002", "Updated context")
    expect(popup.frame_locator("iframe").locator("main")).to_contain_text(
        "Updated context"
    )
    popup.close()
    image = page.locator("#cell-note0002").screenshot()
    with page.expect_file_chooser() as picker:
        tool(page, "note0002", "Attach image")
    picker.value.set_files(
        {"name": "sample.png", "mimeType": "image/png", "buffer": image}
    )
    page.get_by_role("button", name="Attach to cell").click()
    expect(page.locator("#preview-note0002 img")).to_be_visible()
    save(page)
    assert Notebook.load(path).get_cell("note0002").attachments
    open_notebook(page, e2e_server["base_url"], "features")
    page.wait_for_function(
        "document.querySelector('#preview-note0002 img')?.naturalWidth > 0"
    )
    with page.expect_file_chooser() as picker:
        tool(page, "fresh001", "Attach image")
    picker.value.set_files(
        {"name": "sample.png", "mimeType": "image/png", "buffer": image}
    )
    page.get_by_role("button", name="Attach to cell").click()
    expect(page.locator("#cell-fresh001 .prompt-attachments img")).to_be_visible()


def test_paste_screenshot_and_prompt_context(page, e2e_server):
    start(page, e2e_server, kernel=True)
    page.evaluate("""async () => {
        const canvas = document.createElement('canvas');
        canvas.width = 160;
        canvas.height = 80;
        const ctx = canvas.getContext('2d');
        ctx.fillStyle = '#068763';
        ctx.fillRect(0, 0, 160, 80);
        navigator.mediaDevices.getDisplayMedia = async () => {
            window.testStream = canvas.captureStream(10);
            setTimeout(() => ctx.fillRect(0, 0, 120, 80), 50);
            return window.testStream;
        };
        const png = await new Promise(resolve => canvas.toBlob(resolve));
        const data = new DataTransfer();
        data.items.add(new File([png], 'clipboard.png', {type: 'image/png'}));
        document.getElementById('preview-note0001').dispatchEvent(
            new ClipboardEvent('paste', {bubbles: true, clipboardData: data}));
    }""")
    page.get_by_role("button", name="Attach to cell").click()
    expect(page.locator("#preview-note0001 img")).to_be_visible()
    tool(page, "ask00001", "Capture screen")
    expect(page.locator(".cell-tools-dialog canvas")).to_be_visible()
    assert page.evaluate("testStream.getVideoTracks()[0].readyState") == "ended"
    page.get_by_role("button", name="Attach to cell").click()
    expect(page.locator("#cell-ask00001 .prompt-preview img")).to_be_visible()
    page.locator("#header-head0001 .section-fold").click()
    expect(page.locator("#cell-note0001")).to_be_hidden()
    inspection = page.evaluate("""async () =>
        (await fetch(nbApiPath() + '/cell/ask00001/context')).json()""")
    assert inspection["image_count"] == 1
    page.evaluate("scrollToCell('note0002')")
    expect(page.locator("#cell-note0002")).to_be_visible()


def test_keyboard_selection_edit_and_undo(page, e2e_server):
    start(page, e2e_server)
    page.locator("#preview-note0001").dblclick()
    source = page.locator("#source-note0001")
    source.evaluate("el => el.setSelectionRange(0, 5)")
    source.press("Control+Shift+Semicolon")
    expect(page.locator(".cell-tools-dialog pre")).to_have_text("First")
    page.get_by_label("Describe the change").fill("Change to Last")
    page.get_by_role("button", name="Preview edit").click()
    page.get_by_label("Replacement").fill("Last")
    page.get_by_role("button", name="Apply edit").click()
    expect(source).to_have_value("Last paragraph")
    page.locator("#header-note0001 .cell-badge").click()
    page.keyboard.press("Control+z")
    expect(source).to_have_value("First paragraph")
    page.keyboard.press("Control+Shift+z")
    expect(source).to_have_value("Last paragraph")


@pytest.mark.parametrize("trigger", ["menu", "Meta", "Control"])
def test_super_edit_code_selection(page, e2e_server, trigger):
    path = e2e_server["project"].write_notebook(
        "features", [CellSpec("code", "", "snippet1")], mode="concise"
    )
    open_notebook(page, e2e_server["base_url"], "features")
    page.wait_for_function("isWebSocketHealthy()")
    lines = page.locator("#monaco-snippet1 .view-lines")
    lines.click()
    page.keyboard.insert_text("total = price + price")
    for _ in "price":
        page.keyboard.press("Shift+ArrowLeft")
    if trigger == "menu":
        highlight = page.locator("#monaco-snippet1 .selected-text").first
        expect(highlight).to_be_visible()
        box = highlight.bounding_box()
        page.mouse.click(
            box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, button="right"
        )
        # Monaco ignores a mouse release immediately after opening its menu.
        page.get_by_role("menuitem", name="Super Edit").click(delay=250)
    else:
        page.keyboard.press(f"{trigger}+Shift+Semicolon")
    expect(page.locator(".cell-tools-dialog pre")).to_have_text("price")
    page.get_by_label("Describe the change").fill("Replace with tax")
    page.get_by_role("button", name="Preview edit").click()
    draft = page.get_by_label("Replacement")
    expect(draft).to_have_value(re.compile("E2E response:"), timeout=10000)
    draft.fill("tax")
    page.get_by_role("button", name="Apply edit").click()
    expect(page.locator("#source-snippet1")).to_have_value("total = price + tax")
    save(page)
    assert Notebook.load(path).get_cell("snippet1").source == "total = price + tax"
    tool(page, "snippet1", "Undo edit")
    expect(page.locator("#source-snippet1")).to_have_value("total = price + price")


@pytest.mark.parametrize("editing", [False, True])
def test_note_selection_menu(page, e2e_server, editing):
    text = "price and **price**"
    path = e2e_server["project"].write_notebook(
        "features", [CellSpec("note", text, "note0001")], mode="concise"
    )
    open_notebook(page, e2e_server["base_url"], "features")
    page.wait_for_function("isWebSocketHealthy()")
    preview = page.locator("#preview-note0001")
    source = page.locator("#source-note0001")
    if editing:
        preview.dblclick()
        text = "price and price"
        source.fill(text)
        source.evaluate("el => el.setSelectionRange(0, 5)")
        source.click(button="right", position={"x": 24, "y": 18})
        expected = "tax and price"
    else:
        word = preview.locator("strong")
        word.evaluate("el => window.getSelection().selectAllChildren(el)")
        word.click(button="right")
        expected = "price and **tax**"
    page.get_by_role("button", name="Super Edit", exact=True).click()
    expect(page.locator(".cell-tools-dialog pre")).to_have_text("price")
    page.get_by_label("Describe the change").fill("Replace with tax")
    page.get_by_role("button", name="Preview edit").click()
    page.get_by_label("Replacement").fill("tax")
    page.get_by_role("button", name="Apply edit").click()
    expect(source).to_have_value(expected)
    save(page)
    assert Notebook.load(path).get_cell("note0001").source == expected
    tool(page, "note0001", "Undo edit")
    expect(source).to_have_value(text)


def test_note_menu_dismiss_and_ambiguous_markdown(page, e2e_server):
    text = "Visit [price](https://example.org/price)"
    e2e_server["project"].write_notebook(
        "features", [CellSpec("note", text, "note0001")], mode="concise"
    )
    open_notebook(page, e2e_server["base_url"], "features")
    word = page.locator("#preview-note0001 a")
    word.evaluate("el => window.getSelection().selectAllChildren(el)")
    word.click(button="right")
    menu = page.locator(".note-selection-menu")
    expect(menu).to_be_visible()
    page.keyboard.press("Escape")
    expect(menu).to_have_count(0)
    word.click(button="right")
    expect(menu).to_be_visible()
    page.keyboard.press("Enter")
    source = page.locator("#source-note0001")
    expect(source).to_be_focused()
    expect(source).to_have_value(text)
    expect(page.locator(".cell-tools-dialog")).to_have_count(0)
