"""
Notebook serialization to/from .ipynb format.

Uses execnb.nbio for Jupyter notebook I/O, with custom handling
for Solveit-specific features (prompt cells, dialog mode, etc.).
"""
from pathlib import Path
from typing import Optional, List, Dict, Any
import json
import uuid

from execnb.nbio import read_nb, write_nb, new_nb

from .cell import Cell, CellType, CellOutput, CollapseLevel
from .notebook import Notebook
from .prompt_utils import join_prompt_content, split_prompt_content


def _cell_to_jupyter(cell: Cell) -> dict:
    """
    Convert internal Cell to Jupyter cell format.

    - CODE cells -> 'code' cells
    - NOTE cells -> 'markdown' cells
    - PROMPT cells -> 'markdown' cells with solveit_ai metadata
    """
    if cell.cell_type == CellType.CODE:
        return {
            'cell_type': 'code',
            'source': cell.source,
            'metadata': {
                'id': cell.id,
                'skipped': cell.skipped,
                'pinned': cell.pinned,
                'is_exported': cell.is_exported,
                'collapsed': cell.collapsed,
                'input_collapse': cell.input_collapse.value,
                'output_collapse': cell.output_collapse.value,
                'heading_collapsed': cell.heading_collapsed,
                'bookmark': cell.bookmark,
            },
            'outputs': cell._format_outputs_jupyter(),
            'execution_count': cell.execution_count
        }

    elif cell.cell_type == CellType.NOTE:
        return {
            **({"attachments": cell.saved_attachments()} if cell.attachments else {}),
            'cell_type': 'markdown',
            'source': cell.source,
            'metadata': {
                'id': cell.id,
                'solveit_note': True,
                'heading_collapsed': cell.heading_collapsed,
                'skipped': cell.skipped,
                'pinned': cell.pinned,
                'collapsed': cell.collapsed,
            }
        }

    elif cell.cell_type == CellType.PROMPT:
        return {
            **({"attachments": cell.saved_attachments()} if cell.attachments else {}),
            'cell_type': 'markdown',
            'source': join_prompt_content(cell.source, cell.output),
            'metadata': {
                'id': cell.id,
                'solveit_ai': True,
                'skipped': cell.skipped,
                'use_thinking': cell.use_thinking,
                'collapsed': cell.collapsed,
                'pinned': cell.pinned,
                'dialeng_llm_execution': cell.llm_execution,
            }
        }

    elif cell.cell_type == CellType.RAW:
        return {
            'cell_type': 'raw',
            'source': cell.source,
            'metadata': {
                'id': cell.id,
                'collapsed': cell.collapsed,
            }
        }

    # Preserve extension cell data even when its serializer is unavailable.
    if str(cell.cell_type) not in {"code", "note", "prompt", "raw"}:
        metadata = dict(getattr(cell, "raw_metadata", {}) or {})
        metadata.update({"id": cell.id, "dialeng_cell_type": str(cell.cell_type)})
        return {
            "cell_type": getattr(cell, "raw_jupyter_cell_type", "") or "raw",
            "source": cell.source,
            "metadata": metadata,
        }

    # Fallback
    return {
        'cell_type': 'code',
        'source': cell.source,
        'metadata': {'id': cell.id},
        'outputs': [],
        'execution_count': None
    }


def _jupyter_to_cell(jcell: dict, index: int = 0) -> Cell:
    """
    Convert Jupyter cell format to internal Cell.

    Detects cell type from metadata flags (solveit_ai, solveit_note).
    """
    cell_type_str = jcell.get('cell_type', 'code')
    metadata = jcell.get('metadata', {})
    source = jcell.get('source', '')

    # Handle source as list or string
    if isinstance(source, list):
        source = ''.join(source)

    # Determine cell type. Namespaced metadata preserves custom types even when
    # their extension is disabled, so a save cannot silently convert the cell.
    extension_cell_type = metadata.get('dialeng_cell_type')
    if isinstance(extension_cell_type, str) and extension_cell_type:
        cell_type = extension_cell_type
    elif cell_type_str == 'raw':
        cell_type = CellType.RAW
    elif cell_type_str == 'code':
        cell_type = CellType.CODE
    elif metadata.get('solveit_ai'):
        cell_type = CellType.PROMPT
    elif metadata.get('solveit_note'):
        cell_type = CellType.NOTE
    else:
        # Default markdown cells to NOTE
        cell_type = CellType.NOTE if cell_type_str == 'markdown' else CellType.CODE

    # Parse PROMPT cells: split user prompt from AI response
    output = ""
    if cell_type == CellType.PROMPT:
        source, output = split_prompt_content(source)

    # Parse outputs for code cells
    outputs: List[CellOutput] = []
    if cell_type == CellType.CODE:
        for jout in jcell.get('outputs', []):
            out_type = jout.get('output_type', 'stream')

            if out_type == 'stream':
                text = jout.get('text', '')
                if isinstance(text, list):
                    text = ''.join(text)
                outputs.append(CellOutput(
                    output_type='stream',
                    content=text,
                    stream_name=jout.get('name', 'stdout')
                ))

            elif out_type == 'execute_result':
                outputs.append(CellOutput(
                    output_type='execute_result',
                    content=jout.get('data', {}),
                    metadata=jout.get('metadata')
                ))

            elif out_type == 'display_data':
                outputs.append(CellOutput(
                    output_type='display_data',
                    content=jout.get('data', {}),
                    metadata=jout.get('metadata')
                ))

            elif out_type == 'error':
                outputs.append(CellOutput(
                    output_type='error',
                    ename=jout.get('ename', 'Error'),
                    evalue=jout.get('evalue', ''),
                    traceback=jout.get('traceback', [])
                ))

    # Set output for PROMPT cells from parsed response
    if cell_type == CellType.PROMPT and output:
        outputs = [CellOutput(output_type='stream', content=output, stream_name='stdout')]

    # Create cell — check both metadata.id (Dialeng convention) and cell-level id (Jupyter standard)
    cell_id = metadata.get('id') or jcell.get('id') or uuid.uuid4().hex[:8]
    cell = Cell(
        id=cell_id,
        cell_type=cell_type,
        source=source,
        outputs=outputs,
        execution_count=jcell.get('execution_count'),
        skipped=metadata.get('skipped', False),
        pinned=metadata.get('pinned', False),
        use_thinking=metadata.get('use_thinking', False),
        is_exported=metadata.get('is_exported', False) or source.startswith("#| export"),
        collapsed=metadata.get('collapsed', False),
        input_collapse=CollapseLevel(metadata.get('input_collapse', 0)),
        output_collapse=CollapseLevel(metadata.get('output_collapse', 0)),
        heading_collapsed=metadata.get('heading_collapsed', False),
        attachments=dict(jcell.get("attachments") or {}),
        bookmark=metadata.get('bookmark', 0),
        llm_execution=dict(metadata.get('dialeng_llm_execution') or {}),
        raw_metadata=dict(metadata),
        raw_jupyter_cell_type=cell_type_str,
    )

    return cell


def load_notebook(path: Path) -> Notebook:
    """
    Load a .ipynb file into a Notebook object.

    Uses execnb.nbio.read_nb for parsing, then converts cells
    to internal format.
    """
    path = Path(path)

    if not path.exists():
        # Create new notebook
        return Notebook(
            id=path.stem,
            title=path.stem,
            cells=[Cell(cell_type=CellType.CODE)],
            path=path
        )

    # Read using execnb
    nb_data = read_nb(path)

    # Convert cells
    cells = []
    for i, jcell in enumerate(nb_data.cells):
        cells.append(_jupyter_to_cell(jcell, i))

    # Extract metadata
    metadata = nb_data.metadata or {}

    notebook = Notebook(
        id=path.stem,
        title=metadata.get('title', path.stem),
        cells=cells,
        path=path,
        dialog_mode=metadata.get('solveit_dialog_mode', 'learning'),
        model=metadata.get('dialeng_model') or metadata.get('solveit_model'),
        llm_provider=metadata.get('dialeng_provider') or None,
        solveit_ver=metadata.get('solveit_ver', 2),
        safe_mode=metadata.get('dialeng_safe_mode', False),
        kernel_type=metadata.get('dialeng_kernel_type', 'local'),
        colab_runtime_type=metadata.get('dialeng_colab_runtime_type', 'cpu')
    )
    from dialeng.services.persistence_service import file_signature
    notebook.disk_signature = file_signature(path)
    return notebook


def save_notebook(notebook: Notebook, path: Optional[Path] = None):
    """
    Save a Notebook to .ipynb format.

    Uses standard Jupyter notebook format with Solveit extensions
    in cell metadata.
    """
    path = Path(path or notebook.path)

    # Convert cells to Jupyter format
    jupyter_cells = [_cell_to_jupyter(c) for c in notebook.cells]

    # Build notebook structure
    nb_dict = {
        'cells': jupyter_cells,
        'metadata': {
            'title': notebook.title,
            'solveit_dialog_mode': notebook.dialog_mode,
            'dialeng_model': notebook.model,
            'solveit_model': notebook.model,
            'dialeng_provider': notebook.llm_provider,
            'solveit_ver': notebook.solveit_ver,
            'dialeng_safe_mode': notebook.safe_mode,
            'dialeng_kernel_type': notebook.kernel_type,
            'dialeng_colab_runtime_type': notebook.colab_runtime_type,
            'kernelspec': {
                'display_name': 'Python 3',
                'language': 'python',
                'name': 'python3'
            },
            'language_info': {
                'name': 'python',
                'version': '3.13'
            }
        },
        'nbformat': 4,
        'nbformat_minor': 5
    }

    # Write a complete temporary file beside the target, then atomically replace it.
    from dialeng.services.persistence_service import (
        ExternalFileChangedError,
        atomic_write_json,
        file_signature,
    )
    current_signature = file_signature(path)
    if notebook.disk_signature is not None and current_signature != notebook.disk_signature:
        raise ExternalFileChangedError(
            f"{path.name} changed on disk after Dialeng loaded it."
        )
    signature = atomic_write_json(path, nb_dict)

    # Update notebook path and modified flag
    notebook.path = path
    notebook.disk_signature = signature
    notebook.modified = False


def create_new_notebook(path: Path) -> Notebook:
    """Create a new empty notebook."""
    notebook = Notebook(
        id=path.stem,
        title=path.stem,
        cells=[Cell(cell_type=CellType.CODE)],
        path=path
    )
    save_notebook(notebook, path)
    return notebook
