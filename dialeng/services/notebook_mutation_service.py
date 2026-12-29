"""Pure structural notebook mutations used by HTTP and compatibility routes."""

from __future__ import annotations

from dataclasses import dataclass

from dialeng.document.cell import Cell
from dialeng.document.notebook import Notebook


@dataclass(frozen=True)
class MergeResult:
    target: Cell
    removed: Cell
    source_changed: bool


class NotebookMutationService:
    """Apply canonical cell-order mutations without transport side effects."""

    def add(self, notebook: Notebook, *, position: int, cell_type: str) -> Cell:
        position = max(0, min(position, len(notebook.cells)))
        cell = Cell(cell_type=cell_type)
        notebook.cells.insert(position, cell)
        notebook.modified = True
        return cell

    def delete(self, notebook: Notebook, cell_id: str) -> Cell | None:
        index = notebook.get_cell_index(cell_id)
        if index < 0:
            return None
        notebook.modified = True
        return notebook.cells.pop(index)

    def move(self, notebook: Notebook, cell_id: str, direction: int) -> bool:
        return notebook.move_cell(cell_id, direction)

    def paste_after(
        self, notebook: Notebook, anchor: str, *, mode: str, items: list,
    ) -> list[Cell]:
        """Validate the entire clipboard before changing the document once."""
        if not isinstance(items, list) or not items:
            raise ValueError("Empty clipboard")
        cells = notebook.cells
        if mode == "cut":
            by_id = {cell.id: cell for cell in cells}
            if not all(isinstance(key, str) and key in by_id for key in items):
                raise ValueError("A cut cell is missing")
            moving = set(items)
            if len(moving) != len(items) or anchor in moving:
                raise ValueError("Choose a destination outside the cut cells")
            pasted = [by_id[key] for key in items]
            cells = [cell for cell in cells if cell.id not in moving]
        elif mode == "copy":
            pasted = []
            for item in items:
                if (
                    not isinstance(item, dict)
                    or not isinstance(item.get("type"), str)
                    or not item["type"].strip()
                    or not isinstance(item.get("source"), str)
                    or not isinstance(item.get("skipped", False), bool)
                ):
                    raise ValueError("Invalid clipboard cell")
                original = notebook.get_cell(item["id"]) if item.get("id") else None
                pasted.append(Cell(
                    attachments=dict(original.attachments) if original else {},
                    cell_type=item["type"], source=item["source"], skipped=item.get("skipped", False),
                ))
        else:
            raise ValueError("Invalid clipboard mode")

        pos = next((i + 1 for i, cell in enumerate(cells) if cell.id == anchor), None)
        if pos is None:
            raise ValueError("Paste destination is missing")
        notebook.cells[:] = cells[:pos] + pasted + cells[pos:]
        notebook.modified = True
        return pasted

    def duplicate(self, notebook: Notebook, cell_id: str) -> Cell | None:
        index = notebook.get_cell_index(cell_id)
        if index < 0:
            return None
        source = notebook.cells[index]
        duplicate = Cell(
            cell_type=source.cell_type,
            source=source.source,
            attachments=dict(source.attachments),
            skipped=source.skipped,
            pinned=source.pinned,
            is_exported=source.is_exported,
        )
        notebook.cells.insert(index + 1, duplicate)
        notebook.modified = True
        return duplicate

    def merge_below(self, notebook: Notebook, cell_id: str) -> MergeResult | None:
        index = notebook.get_cell_index(cell_id)
        if index < 0 or index + 1 >= len(notebook.cells):
            return None
        target = notebook.cells[index]
        removed = notebook.cells[index + 1]
        merged_source = target.source.rstrip("\n") + "\n" + removed.source
        source_changed = target.update_source(merged_source)
        target.attachments.update(removed.attachments)
        del notebook.cells[index + 1]
        notebook.modified = True
        return MergeResult(target=target, removed=removed, source_changed=source_changed)


notebook_mutation_service = NotebookMutationService()
