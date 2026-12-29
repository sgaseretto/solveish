## How a dialog works

A Dialeng dialog is an ordered notebook saved as an `.ipynb` file. A **Note**
holds Markdown, a **Code** cell runs Python, and a **Prompt** cell holds both
your question and an editable AI reply. Start with a Note describing your
goal, run `print(6 * 7)` in Code, then add a Prompt underneath asking why the
result is 42. Select a kernel before running Code or Prompt cells. Save when
you want to keep your work.

## Editing and moving cells

Use **+ Code**, **+ Note** or **+ Prompt** in the gap where you want a cell.
Double-click a Markdown preview to edit it. Press Escape and click the cell
header to use keyboard shortcuts outside the editor.

- Move one place with **Move up** or **Move down** or use Alt+↑ or Alt+↓.
- Press `x`, select a destination outside the cut selection, then press `v` to
  move the cells below it with their outputs. Use `c` then `v` to copy inputs.
- Press `q` to duplicate an input, Shift+M to merge with the cell below, or
  `d` twice quickly to delete the selected cell.
- Ctrl+Enter runs and stays. Shift+Enter runs and advances, creating a Code
  cell when needed at the end.

## What the AI sees

Each real Prompt run builds a fresh transcript from eligible cells **above**
that Prompt, in document order. It can include Note text, Code and recorded
output, and earlier questions and edited replies. Rerunning a Prompt replaces
its reply and leaves its old reply out of that request. Move a result above
the Prompt and rerun to ask about it.

Hidden cells are excluded even when pinned. Blank Code, Shell, Note and
Prompt cells with no output use no context slots. Pin a visible Note above the
Prompt to retain it when older context drops out. Collapse only changes the
display. By default Dialeng favors recent content with a target of 24,000
characters and up to 100 unpinned cells. Project CRAFT instructions can also
apply. The AI sees recorded results by default. Print a live variable or use
a dollar sign followed by its name in backticks to inject its current value.

## Python state and execution order

The attached kernel remembers variables in execution order. Editing, moving
or deleting a Code cell leaves its earlier effects in memory. Outputs can
therefore be stale. Rerun changed definitions and dependent cells. To check
reproducibility, restart the kernel and run the required cells from the top.
A restart clears live variables. Displayed Python examples in replies require
you to run them separately. Enabled tools can perform actions during a run.

## Running a Prompt

Select a kernel, choose an authenticated provider and model, then choose
Learning, Standard or Concise mode. Mock mode shows local help or a demo
response. Run the Prompt to stream a reply. Use **Cancel** to stop it.
Double-click the question or reply to edit it. Add another Prompt below to
keep the exchange in the history. During generation, wait or cancel before
editing cells, saving or switching models.

## Saving and collaboration

Click **Save** or press Ctrl+S or Cmd+S and wait for the saved status.
Autosave is optional and off by default. The file keeps cell order, sources,
outputs and metadata. A fresh kernel needs the defining Code cells run again
to restore Python variables. Tabs on the same live dialog share the document
and kernel. Changes arrive over WebSockets. A stale edit can be rejected
when another tab has changed the notebook.

## Implementation map

In a Dialeng checkout, start with `docs/guides/how_to_use_a_dialog.md` and
`docs/how_it_works/00_dialog_overview.md`. Under `dialeng/`, `app.py` handles
runs and broadcasts, `services/notebook_mutation_service.py` changes cell
order, and `services/dialoghelper_service.py` selects context in
`build_context_messages()`. The provider request goes through
`services/llm/llm_service.py`. See `services/kernel/execution_queue.py` for
code scheduling and `document/serialization.py` for the saved format.

## Cell tools

Open **•••** in the cell header. **Super Edit** proposes a replacement for
selected text or the whole input. In a Code cell or Note, select text and
right-click inside the selection to choose **Super Edit** or press
`Cmd+Shift+;` on macOS or `Ctrl+Shift+;` on Windows and Linux. If a Note
preview selection is ambiguous, select it in the Markdown editor. Review the
replacement before applying it. **Quick continuation**
creates and runs a follow-up Prompt. **Prefill response** keeps your opening
for one run. **Undo edit** and **Redo edit** step through committed text and
Prompt replies for this cell in this tab until reload. They cannot undo a
deletion or a kernel side effect.

Start a Note with a Markdown heading to fold its section. Folding preserves
AI visibility. The token badge estimates text size at four characters per
token. Use **Live pop-out** for a read-only view. Paste an image into a Note
or Prompt, or use **Capture screen**, then confirm before attaching. **Web
research** sends your query to search engines and inserts selected excerpts
with citations. **Anki cards** downloads a deck for import.
