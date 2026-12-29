"""Provider and file boundary checks for the notebook cell tools."""

import base64
import io
import sqlite3
import zipfile

import pytest
from PIL import Image

from dialeng.core.dispatch import cell_to_llm_messages
from dialeng.document.cell import Cell
from dialeng.document.notebook import Notebook
from dialeng.document.serialization import _cell_to_jupyter
from dialeng.services import cell_tools as tools
from dialeng.services.dialoghelper_service import build_context_messages
from dialeng.services.llm.providers.openai_codex_provider import build_codex_input
from dialeng.services.notebook_mutation_service import notebook_mutation_service


def attachment():
    buf = io.BytesIO()
    Image.new("RGB", (4, 3), "orange").save(buf, format="JPEG")
    return tools.prepare_image(base64.b64encode(buf.getvalue()).decode())


@pytest.mark.parametrize("kind", ["note", "prompt"])
def test_images_follow_source_visibility_and_copy(tmp_path, kind):
    name, bundle = attachment()
    source = f"Description\n![Image](attachment:{name})"
    cell = Cell(cell_type=kind, source=source, attachments={name: bundle})
    ask = Cell(cell_type="prompt", source="Summarize")
    nb = Notebook(id="sample", title="Sample", cells=[cell, ask])
    nb.save(tmp_path / "sample.ipynb")
    loaded = Notebook.load(tmp_path / "sample.ipynb")
    original = loaded.cells[0]
    assert (
        original.attachments
        == cell.attachments
        == _cell_to_jupyter(cell)["attachments"]
    )
    context = build_context_messages(loaded, ask.id)
    blocks = build_codex_input(context, ask.source)[0]["content"]
    assert blocks[0]["type"] == "input_text"
    assert blocks[1]["type"] == "input_image"
    assert blocks[1]["image_url"].endswith(bundle["image/jpeg"])
    original.skipped = True
    assert build_context_messages(loaded, ask.id) == []
    copied = notebook_mutation_service.paste_after(
        loaded,
        ask.id,
        mode="copy",
        items=[{"id": original.id, "type": kind, "source": source}],
    )[0]
    assert tools.image_blocks(copied) == tools.image_blocks(original)
    original.update_source("Just text")
    assert cell_to_llm_messages(original)[0]["content"] == "Just text"
    assert not original.to_jupyter_cell().get("attachments")
    original.update_source(source)
    assert tools.image_blocks(original)


@pytest.mark.parametrize(
    "data",
    ["?", "YWJj", "a" * (tools.MAX_IMAGE + 1)],
    ids=["bad-b64", "text", "oversize"],
)
def test_invalid_image(data):
    with pytest.raises(ValueError):
        tools.prepare_image(data)


def test_deck_updates_and_escapes_text(tmp_path):
    def read_card(answer):
        archive = tools.anki_package("Study", [["<front>", answer]])
        with zipfile.ZipFile(io.BytesIO(archive)) as deck:
            path = tmp_path / "cards.sqlite"
            path.write_bytes(deck.read("collection.anki2"))
        db = sqlite3.connect(path)
        try:
            return db.execute("select guid, flds from notes").fetchone()
        finally:
            db.close()

    guid, fields = read_card("One\nTwo")
    assert fields == "&lt;front&gt;\x1fOne<br>Two"
    assert read_card("Three")[0] == guid
    with pytest.raises(ValueError):
        tools.anki_package("Study", [["same", "a"], ["same", "b"]])


def test_prefill_preserves_spacing_and_avoids_exact_echo():
    assert tools.with_prefix("Intro: ", "answer") == "Intro: answer"
    assert tools.with_prefix("Intro: ", "Intro: answer") == "Intro: answer"
    assert tools.prefill_prompt("original", "") == "original"


def test_search_results_are_bounded_and_only_http(monkeypatch):
    from unittest.mock import Mock

    client = Mock()
    client.return_value.text.return_value = [
        {"href": "javascript:wrong", "title": "Bad"},
        {"href": "https://example.org/a", "title": "Good", "body": "a" * 800},
    ]
    monkeypatch.setattr("ddgs.DDGS", client)
    assert tools.search_web("examples") == [
        {"title": "Good", "url": "https://example.org/a", "snippet": "a" * 700}
    ]
