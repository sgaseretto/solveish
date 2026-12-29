"""Product help from a fixed package resource, independent of project skills."""

from functools import cache
from importlib.resources import files
import re


@cache
def _guide() -> str:
    return files("dialeng").joinpath("builtin_skills/dialog-help/guide.md").read_text(encoding="utf-8")


# Avoid adding the manual to ordinary coding requests or UI dialog questions.
_DIALOG = re.compile(
    r"\b(?:cell tools|super edit|quick continuation|prefill response|fold a section)\b|"
    r"\b(?:(?:prompt|note|code) cells?|(?:this|the|a|my|our) dialogs?|"
    r"dialog itself|how (?:does|do) dialogs? work|(?:this|a) notebook works?|"
    r"(?:notebook|dialog) (?:context|kernel|shortcuts?|cells?|internals)|"
    r"(?:sav\w*|reopen\w*|restart\w*) (?:this|the|a|my) (?:notebook|kernel))\b"
    r"|\b(?:move|add|delete|reorder|hide|pin|duplicate|paste|merge|insert) (?:\w+ ){0,3}cells?\b",
    re.I,
)
_UI_DIALOG = re.compile(r"\b(?:popup|modal|alert|html|css|dialog box|file dialog)\b", re.I)


def is_dialog_question(prompt: str) -> bool:
    if re.search(r"\b(?:dialeng|solveish|solveit)\b", prompt, re.I):
        return True
    return bool(_DIALOG.search(prompt) and not _UI_DIALOG.search(prompt))


def with_dialog_help(system_prompt: str, prompt: str) -> str:
    if not is_dialog_question(prompt):
        return system_prompt
    return (
        f"{system_prompt}\n\nUse this Dialeng reference for questions about the app. "
        "Distinguish documented defaults from observed settings. "
        "If the reference does not cover a detail, say so instead of guessing.\n\n"
        + _guide()
    )


# Mock mode can show the relevant documentation without an authenticated model.
_TOPICS = {
    "Cell tools": r"undo|redo|fold\w*|heading\w*|section\w*|anki|prefill\w*|screenshot\w*|capture|images?|research|citations?|super edit|quick continuation|cell tools|pop.out|tokens?",
    "Editing and moving cells": r"add|insert|mov\w*|reorder\w*|delet\w*|edit\w*|shortcut\w*|copy|cut|paste|merge|duplicate",
    "What the AI sees": r"context|see\w*|pin\w*|hidden|hide|visib\w*|above|below|transcript|history",
    "Python state and execution order": r"kernel\w*|python|state|variabl\w*|restart\w*|execution|stale",
    "Running a Prompt": r"prompt\w*|provider\w*|model\w*|mock|cancel\w*|stream\w*",
    "Saving and collaboration": r"sav\w*|persist\w*|ipynb|tabs?|collaborat\w*|reopen\w*",
    "Implementation map": r"implementation|source code|internals|architecture|documentation",
}


def mock_dialog_help(prompt: str) -> str | None:
    if not is_dialog_question(prompt):
        return None
    sections = _guide().split("## ")[1:]
    matches = [
        section for section in sections
        if (pattern := _TOPICS.get(section.partition("\n")[0]))
        and re.search(rf"\b(?:{pattern})\b", prompt, re.I)
    ]
    matches.sort(key=lambda section: not section.startswith("Cell tools\n"))
    return "**Dialeng help**\n\n" + "\n\n".join(
        "## " + section.strip() for section in (matches[:2] or sections[:1])
    )
