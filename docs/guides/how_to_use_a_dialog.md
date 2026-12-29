# How to Use a Dialog

A **dialog** is a Dialeng notebook: an ordered document where you combine
explanations, executable code, results, and conversations with an AI. The words
*dialog* and *notebook* refer to the same thing in Dialeng. A dialog is saved as
an `.ipynb` file.

Use a dialog to work through a question and leave a readable account of what
you tried, what happened, and what you concluded. You can revise earlier cells
as your understanding changes.

## Choose the right cell

| Cell | What you put in it | What happens | When to use it |
|---|---|---|---|
| **Note** | Markdown text | Displays formatted text; there is nothing to execute | State your goal, explain an assumption, add headings, or record a conclusion |
| **Code** | Python | Runs in the dialog's kernel and displays results or errors | Calculate, inspect data, define functions, or check an idea |
| **Prompt** | A question or instruction for the AI | Generates a response using the relevant notebook context | Ask for an explanation, review a result, debug an error, or explore a next step |

A Prompt cell contains both your prompt and the AI's response. Both are
editable. The dialog contains all these cells; it is not another cell type.
Optional **Shell** cells run bash commands when enabled in Settings, and
extensions can provide additional cell types.

```mermaid
flowchart TD
    Goal["Note: describe the question"] --> Explore["Code: try an idea and inspect the result"]
    Explore --> Ask["Prompt: ask about the code and result"]
    Ask --> Check["Code: test the proposed explanation or change"]
    Check --> Decide{"Question answered?"}
    Decide -->|"Keep exploring"| Explore
    Decide -->|"Yes"| Record["Note: record the conclusion, then Save"]
```

## Work through your first dialog

This example uses only Python's built-in functions. For installation and
starting the app, see the [Quick Start](../../README.md#-quick-start).

### 1. Create a dialog and select a kernel

In the Files panel, navigate to the folder where you want to work. Click **+**,
enter a name such as `task_durations`, choose **Dialog**, and click **Create**.
If the folder inherits a `TEMPLATE.ipynb`, the new dialog starts with its cells.

Select **Local Python** in the kernel picker to run this example. Dialeng
requires a selected kernel before running Code or Prompt cells. If you dismiss
the picker, you can still read the dialog; trying to run a cell opens it again.
The kernel status bar lets you select or restart a kernel later.

For real AI responses, choose an authenticated provider and a model in the
toolbar, then select a mode such as **Learning**, **Concise**, or **Standard**.
**Mock** mode lets you try the interface without making an LLM request; its
responses are demonstrations or excerpts from the local Dialeng guide. Provider setup is covered in the
[GUI Overview](gui_overview.md#header--toolbar) and the
[OpenAI Codex setup guide](openai_codex_oauth.md).

### 2. Add a Note with your goal

Use **+ Note** and enter:

```markdown
# Compare task durations

Goal: calculate the average duration of three tasks, in minutes.
Check the result before using it in a report.
```

Notes render as Markdown. Double-click a rendered note to edit it; press
`Escape` or click outside to return to the preview.

### 3. Add and run a Code cell

Place a Code cell below the note:

```python
durations = [10, 20, 30]
average = sum(durations) / len(durations)
print(f"Average duration: {average} minutes")
```

Click **Run**, press `Ctrl+Enter` to run and stay, or press `Shift+Enter` to run
and advance. The output should be:

```text
Average duration: 20.0 minutes
```

The variables `durations` and `average` now exist in this dialog's kernel.
Later Code cells can use them without defining them again.

### 4. Add a Prompt below the result

Use **+ Prompt** after the Code cell and enter:

```text
Explain how the code above calculates the average duration.
Suggest a simple assertion I can use to check this example.
```

Run the Prompt cell. With a real provider selected, the response streams into
the lower part of the same cell. The preceding Note, code, and displayed result
give the AI the context for your question. You do not need to paste them into
the prompt again.

You can stop generation with **Cancel**. Double-click your prompt or the
response to edit either one. Running the same Prompt cell again generates a
replacement response from its current prompt and preceding context; add a new
Prompt cell when you want to keep the earlier exchange as a separate step.

### 5. Check the idea with code

Add a Code cell below the response and run:

```python
assert average == 20.0
print("Check passed")
```

An AI response can suggest code, but a code block in its prose does not run
just because it is displayed. Copy code you want to test into a Code cell and
run it. Separately, enabled AI tools can execute actions during a prompt run;
see [AI context and tools](#ai-context-and-tools) below.

### 6. Record your conclusion and save

Finish with a Note:

```markdown
## Conclusion

The average of 10, 20, and 30 minutes is 20 minutes.
The assertion passed for this example.
```

Click **Save** or press `Ctrl+S` / `Cmd+S`. Saving is explicit by default;
autosave is an optional setting. Wait for the saved status before closing the
app. A saved dialog preserves its cells and results, while live Python
variables belong to the running kernel.

## Ask a Prompt about Dialeng

Choose a kernel and run **How does a Dialeng dialog work?** in a Prompt.
Try **How do I move cells in Dialeng?** or **Can a Prompt cell see a hidden,
pinned Note?** In Mock mode you can read matching sections of the
[bundled guide](../../dialeng/builtin_skills/dialog-help/guide.md) offline.
Use a real provider for a tailored answer or follow-up questions. Include
“Dialeng” in the question to request the guide explicitly.

To check what goes into a request, click **Inspect LLM context** on the
Prompt header. Move a Note above or below the Prompt, then open the inspector
again to see how the included cells changed.

## Move and copy cells

Click a cell header outside its controls. Shift-click another header for a
range. Press `x`, select a destination outside that range, and press `v` to
move the selection immediately below it. The cells keep their IDs, outputs,
Prompt replies and flags. Pressing `x` alone leaves them in place.

Use `c` then `v` for fresh cells with the copied inputs. Hidden inputs stay
hidden. Use **Move up** or **Move down** for a one-place change. Save to keep
the new order on disk.

## Keep document order and execution order straight

The order on the page tells a reader how to follow your work and determines
which cells can become context for a Prompt. Python state follows the order in
which you actually **run** Code cells.

Editing a cell does not execute it. Moving or deleting a Code cell does not
undo its previous effects in the kernel. For example, changing `durations` in
the editor leaves the old Python value in memory until you run that cell again.
Outputs can also describe an earlier version of the code until you rerun it.

After changing an earlier definition, rerun it and the Code cells that depend
on it. When you want to check that your work is reproducible, restart the
kernel and run the required Code cells in order from the top. Restarting clears
live variables; saved text and displayed outputs are not a substitute for
rebuilding them. Project CRAFT setup, if present, runs as part of kernel setup.

## AI context and tools

For a real AI request, Dialeng builds a fresh transcript from the current
eligible cells **above** the Prompt, then adds the current prompt. This includes
notes, code and its recorded output, and earlier prompt/response pairs. Edits
to earlier prompts or AI responses therefore affect later requests.

You can type code and click **Run** on a later Prompt to ask about it without
executing the code. Dialeng saves the source before building the request.
Run the Code cell itself if you also want the AI to see its result.

- Empty Code, Note, Prompt and Shell cells with no output use no space in the
  context window. **Inspect LLM context** lists them as skipped with reason
  `empty`. Filling one makes it eligible again.
- **Hidden** cells are excluded from ordinary notebook context. Hiding a cell
  does not delete it or clear anything it previously created in Python.
- **Pinned** cells above the Prompt are retained when older unpinned cells fall
  outside the context window. Hidden cells are excluded even when pinned.
- Cells **below** the Prompt are outside its ordinary notebook context,
  including pinned ones. Place a new Prompt after the results it needs.
- Collapsing a cell only changes its presentation; use the visibility control
  when you want to exclude it from context.

Keep goals and assumptions in a short Note near the start, pin it if needed,
and hide obsolete experiments that would confuse later questions.

The AI receives recorded notebook content rather than an automatic dump of
every Python variable. Print or display a value in a Code cell when you want to
discuss it. You can also explicitly inject a current kernel value in a Prompt:

```text
The current average is $`average`. Explain what it means in minutes.
```

If you expose a Python function with `&` syntax, the AI can call it as a tool.
Built-in tools may also be available depending on Settings, including tools
that read or change files. Inspect the tool steps shown with a response to see
what ran. See [Tool Calling](../how_it_works/10_tool_calling.md) for variable
references, function tools, and confirmation settings.

Some projects also have `CRAFT.ipynb` files that supply shared instructions and
kernel setup. If a new dialog already has context or helper functions, check
the project's [CRAFT and template setup](../how_it_works/16_craft_template_autorun.md).

## Common situations

| Situation | What to do |
|---|---|
| Python raises `NameError` after reopening or restarting | Run the cells that define the missing names, in dependency order |
| A result still shows an old value | Rerun the edited Code cell and the calculations that depend on it |
| The AI misses a result farther down the page | Put the Prompt after that result |
| The AI misses an older assumption | Check visibility and pin a concise Note above the Prompt |
| A prompt returns a demonstration response | Switch from Mock to a real provider and model |
| An edit or Save is rejected while a prompt is running | Wait for it to finish, or cancel it before retrying |
| You want a later reader to understand the work | Add Notes for the goal, choices, and conclusion; keep the Code checks and relevant results |

For a tour of every control, see the [GUI Overview](gui_overview.md).
For the implementation behind these behaviors, read
[How a Dialog Works](../how_it_works/00_dialog_overview.md).

## Cell tools

Open **•••** in a cell header. The available commands depend on the cell
type. A **~ N tok** badge estimates the length of the input and text output
using about four characters per token. Images, system instructions, provider
tokenization and context filtering can all change the actual usage. The
Prompt inspector explains which earlier cells are eligible.

### Organize a long dialog

Start a Note with a Markdown heading such as `## Training`. Click the arrow
beside the token badge to fold the following cells up to the next heading of
the same or a higher level. Nested headings keep their fold state. A folded
heading shows the number of cells and estimated text tokens underneath it.
**Select section** selects the heading and its contents for copying or moving.

Folding changes the view and is saved with the notebook. It leaves the AI
context intact. Use **Toggle AI visibility** on individual cells to exclude
them from later Prompts.

### Edit with a model

Select text in a Code cell or Note, right-click inside the selection and
choose **Super Edit**. For a keyboard shortcut, press `Cmd+Shift+;` on macOS
or `Ctrl+Shift+;` on Windows and Linux. The shortcut and the **•••** menu
use the whole input when nothing is selected.

Notes support both the rendered preview and Markdown editor. If Dialeng
cannot match the selection to the Markdown source, it opens the editor.
Select the exact source there and try again. Use Shift+right-click for
the browser's usual menu.

Describe the change you want.
Choose **Preview edit**, review the editable replacement and click **Apply
edit**. The configured model receives the cell, selection, instruction and
eligible earlier context. Previewing uses the model. It does not execute the
result. Choose a connected provider and a mode other than Mock.

- **Undo edit** and **Redo edit** step through the last 40 committed changes
  to this cell's source and Prompt replies, including changes received from
  another tab. In command mode use Ctrl/Cmd+Z and Ctrl/Cmd+Shift+Z. While
  typing, the editor handles undo. Reloading clears the tab's history. These
  actions cannot restore deleted cells, kernel state or previous Code outputs.
- **Quick continuation** (Ctrl/Cmd+Shift+.) inserts and runs a follow-up Prompt
  after the selected cell or folded section. It uses the normal Prompt model,
  tools and context. It may consume model credits.
- **Prefill response** on a Prompt asks for a continuation and keeps the
  supplied opening in the saved answer. This is an instruction to the model
  for one run. A provider may still repeat or paraphrase the opening.

### Use images and a second window

Paste an image while editing a Note or Prompt, or choose **Attach image**.
**Capture screen** opens the browser's screen picker and captures one frame.
Review the preview before choosing **Attach to cell**. Cancel closes the
preview without saving. On supported browsers, screen capture requires
localhost or a secure connection.

Images are converted to compressed JPEG, stored in the notebook and shared
with collaborators. They can reach a vision-capable provider through the
current Prompt or earlier visible context. To remove one, delete the entire
`![Image](attachment:...)` reference and save the notebook.

**Live pop-out** displays a read-only mirror of a Note, reply or output.
Leave the original tab open. Interactive scripts do not run in the mirror.

### Search and cite

In a Note or Prompt choose **Web research**. Enter a query and click **Search**.
[DDGS](https://pypi.org/project/ddgs/) can send the query to multiple search
engines. Only the text you entered is used as the query. Search availability
and throttling depend on those engines.

Open the source links to verify them, select relevant results and click
**Insert selected citations**. This appends numbered links and excerpts.
In a Prompt, the inserted text asks the model to cite claims when you run it.
The excerpts are search snippets. The app does not download the full pages
or independently check the generated claims.

### Make flashcards

Choose **Anki cards** on a Prompt, Note or Code cell. For several cards,
select the cells first and open the menu on one of them. Review each front
and back, enter a deck name and click **Download .apkg**. Import the package
into Anki. Cards contain plain text. Keep the deck name and front stable
when updating an answer. This export runs locally without Anki credentials.
