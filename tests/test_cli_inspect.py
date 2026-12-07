"""`python -m memdream inspect`: what MemDream holds about a user, and why."""

from __future__ import annotations

import json

import pytest

from memdream import AsyncMemDream
from memdream.__main__ import collect, main, render


def _mem(**overrides) -> AsyncMemDream:
    return AsyncMemDream(
        user_id="alice", llm="fake", embeddings="fake", vector="memory",
        database="memory", instructions="travel assistant", auto_dream=False, **overrides,
    )


@pytest.mark.asyncio
async def test_collect_shows_active_replaced_and_why():
    mem = _mem()
    try:
        await mem.add("I live in Paris.")
        await mem.add("I moved to Berlin last month.")
        report = await collect(mem)
    finally:
        await mem.close()

    assert [m["content"] for m in report["active"]] == ["User moved to Berlin last month."]

    (old,) = report["replaced"]
    assert old["status"] == "superseded"
    assert "Paris" in old["content"]
    assert old["replaced_by_content"] == "User moved to Berlin last month."

    actions = [d["action"] for d in report["decisions"]]
    assert "SUPERSEDE" in actions
    assert all(d["reason"] for d in report["decisions"])

    text = render(report, "alice")
    assert "Active (1)" in text and "Replaced (1)" in text
    assert "-> User moved to Berlin last month." in text
    assert "why:" in text


@pytest.mark.asyncio
async def test_noops_are_shown_too():
    """A NOOP is the answer to "why wasn't this remembered?"."""
    mem = _mem()
    try:
        await mem.add("I prefer window seats.")
        await mem.add("I prefer window seats.")
        report = await collect(mem)
    finally:
        await mem.close()

    assert "NOOP" in [d["action"] for d in report["decisions"]]


@pytest.fixture
def offline_settings(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("DREAM_INSTRUCTIONS", raising=False)
    for key, value in {
        "DREAM_LLM_PROVIDER": "fake",
        "DREAM_EMBEDDING_PROVIDER": "fake",
        "DREAM_VECTOR_PROVIDER": "memory",
    }.items():
        monkeypatch.setenv(key, value)


def test_cli_runs_read_only_without_instructions(offline_settings, capsys):
    """Inspecting never calls the model, so it must not demand instructions."""
    assert main(["inspect", "--user", "nobody", "--database", "memory"]) == 0

    out = capsys.readouterr().out
    assert "user 'nobody'" in out
    assert "Active (0)" in out


def test_cli_json_output(offline_settings, capsys):
    assert main(["inspect", "--user", "nobody", "--database", "memory", "--json"]) == 0

    data = json.loads(capsys.readouterr().out)
    assert data["user"] == "nobody"
    assert data["active"] == [] and data["replaced"] == [] and data["decisions"] == []


def test_user_is_required(capsys):
    with pytest.raises(SystemExit):
        main(["inspect"])
