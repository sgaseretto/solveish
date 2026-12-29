"""Tests for versioned prompt-context block caching and inspection metadata."""

from dialeng.document.cell import Cell
from dialeng.document.notebook import Notebook
from dialeng.services import dialoghelper_service
from dialeng.services.performance_service import performance_monitor


def _notebook() -> Notebook:
    return Notebook(
        id="context-cache",
        cells=[
            Cell(id="note", cell_type="note", source="My name is Joe. $`dynamic_name`"),
            Cell(id="hidden", cell_type="note", source="secret", skipped=True),
            Cell(id="prompt", cell_type="prompt", source="What is my name?"),
        ],
    )


def test_unchanged_context_hits_cache_and_one_edit_invalidates_one_block():
    notebook = _notebook()
    dialoghelper_service.clear_context_cache()
    performance_monitor.reset()

    first = dialoghelper_service.build_context_messages(notebook, "prompt")
    counters_after_first = performance_monitor.snapshot()["counters"]
    second = dialoghelper_service.build_context_messages(notebook, "prompt")
    counters_after_second = performance_monitor.snapshot()["counters"]

    assert first == second
    assert counters_after_first["prompt.context_cell_cache.miss"] == 1
    assert counters_after_second["prompt.context_cell_cache.hit"] > counters_after_first.get(
        "prompt.context_cell_cache.hit", 0
    )

    notebook.get_cell("note").update_source("My name is Jane. $`dynamic_name`")
    third = dialoghelper_service.build_context_messages(notebook, "prompt")
    counters_after_third = performance_monitor.snapshot()["counters"]

    assert "Jane" in str(third)
    assert counters_after_third["prompt.context_cell_cache.miss"] == 2


def test_context_inspection_matches_included_and_skipped_cells():
    notebook = _notebook()
    dialoghelper_service.clear_context_cache()
    messages = dialoghelper_service.build_context_messages(notebook, "prompt")
    report = dialoghelper_service.get_context_inspection(notebook.id, "prompt")

    assert report["included_cells"][0]["cell_id"] == "note"
    assert report["skipped_cells"] == [
        {"cell_id": "hidden", "index": 1, "reason": "skipped"}
    ]
    assert report["truncated_cells"] == []
    assert report["messages"] == [
        {"role": message["role"], "content_chars": len(message["content"])}
        for message in messages
    ]
    assert "$`dynamic_name`" in str(messages)
    assert report["dynamic_injections"] == "evaluated_fresh_during_prompt_execution"


def test_reloaded_and_copied_dialogs_do_not_share_message_blocks():
    dialoghelper_service.clear_context_cache()
    first = _notebook()
    second = _notebook()
    second.id = "copy"
    second.cells[0].source = "Different saved source"
    reloaded = _notebook()
    reloaded.cells[0].source = "Changed on disk"

    for notebook in (first, second, reloaded, first):
        messages = dialoghelper_service.build_context_messages(notebook, "prompt")
        assert notebook.cells[0].source in messages[0]["content"]
        messages[0]["content"] = "provider mutation"


def test_long_dialog_uses_latest_cells_and_all_pins():
    notes = [
        Cell(id=f"n{i}", cell_type="note", source=f"Item {i}", pinned=i < 101)
        for i in range(1010)
    ]
    notebook = Notebook(id="long", cells=[*notes, Cell(id="ask", cell_type="prompt")])
    dialoghelper_service.build_context_messages(notebook, "ask")
    report = dialoghelper_service.get_context_inspection("long", "ask")
    ids = [item["cell_id"] for item in report["included_cells"]]
    assert ids == [cell.id for cell in notes[:101] + notes[-100:]]
    assert len(report["truncated_cells"]) == 809
