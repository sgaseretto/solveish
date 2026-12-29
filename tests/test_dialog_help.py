"""Dialog help at the application, skill and provider boundaries."""

import asyncio
from types import SimpleNamespace

import pytest

from dialeng.services.llm.dialog_help import mock_dialog_help, with_dialog_help
from dialeng.services.llm.llm_service import LLMService
from dialeng.services.llm.providers.openai_codex_provider import OpenAICodexProvider
from dialeng.services.skill_service import SkillService


@pytest.mark.parametrize("question,expected", [
    ("How does dialog itself work?", "ordered notebook"),
    ("How do I reorder cells?", "Alt+↑"),
    ("How do I fold a section in Dialeng?", "Markdown heading"),
    ("Where do I find Anki cards in Dialeng?", "downloads a deck"),
    ("How does a Prompt cell choose context?", "Hidden cells are excluded"),
    ("Does saving the dialog keep Python variables?", "fresh kernel"),
    ("Where is context built in Dialeng's implementation?", "dialoghelper_service.py"),
])
def test_local_help(question, expected):
    assert expected in mock_dialog_help(question)


@pytest.mark.parametrize("prompt", [
    "Write a sorting algorithm", "Build a dialog box in HTML", "Summarize this notebook",
])
def test_ordinary_prompts_skip_reference(prompt):
    assert mock_dialog_help(prompt) is None
    assert with_dialog_help("base", prompt) == "base"


def test_help_skill_and_project_isolation(tmp_path):
    service = SkillService(tmp_path)
    assert 'name="dialog-help"' in service.augment_system_prompt("base")
    assert "guide.md" in service.read_skill("dialog-help")
    assert "build_context_messages" in service.read_skill("dialog-help", "guide.md")
    project = tmp_path / ".agents/skills/dialog-help"
    project.mkdir(parents=True)
    (project / "SKILL.md").write_text("---\nname: dialog-help\ndescription: Local\n---\nLocal")
    (project / "guide.md").write_text("project-only marker")
    assert service.read_skill("dialog-help", "guide.md") == "project-only marker"
    assert "project-only marker" not in with_dialog_help("base", "How does Dialeng work?")


@pytest.mark.parametrize("tools", [False, True])
def test_help_in_actual_codex_request_body(monkeypatch, tools):
    provider = OpenAICodexProvider()
    service = LLMService()
    bodies = []

    async def get_provider(_provider_id):
        return "openai_codex", provider

    async def transport(body, *_args, **_kwargs):
        bodies.append(body)
        yield {"type": "response.output_text.delta", "delta": "ok"}

    monkeypatch.setattr(provider, "_request_events", transport)
    monkeypatch.setattr(service, "_get_provider", get_provider)
    monkeypatch.setattr(service, "_resolve_model_and_prompt",
                        lambda *args: ("base", "gpt-5.4", SimpleNamespace()))
    question = "How is prompt context selected in a Dialeng dialog?"
    context = [{"role": "user", "content": "Existing note"}]

    async def run():
        stream = service.stream_response_with_tools if tools else service.stream_response
        return [event async for event in stream(question, context, "standard")]

    assert {"type": "chunk", "content": "ok"} in asyncio.run(run())
    body, = bodies
    assert bool(body.get("tools")) is tools
    assert "24,000" in body["instructions"]
    assert "Hidden cells are excluded" in body["instructions"]
    assert [item["content"][0]["text"] for item in body["input"]] == ["Existing note", question]
