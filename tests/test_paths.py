import os
import pytest
from pathlib import Path
from pipeline.paths import resolve_path, AppPaths, startup_check


def test_resolve_path_expands_home():
    result = resolve_path("~/foo/bar")
    assert str(result).startswith("/")
    assert "~" not in str(result)


def test_resolve_path_substitutes_case_base_dir(monkeypatch):
    monkeypatch.setenv("CASE_BASE_DIR", "/custom/case")
    result = resolve_path("${CASE_BASE_DIR}/Family/Health")
    assert str(result) == "/custom/case/Family/Health"


def test_resolve_path_requires_explicit_destination(monkeypatch):
    monkeypatch.delenv("CASE_BASE_DIR", raising=False)
    with pytest.raises(ValueError, match="CASE_BASE_DIR"):
        resolve_path("${CASE_BASE_DIR}/Family/Health")


@pytest.mark.parametrize("template", ["relative/path", "/tmp/${UNSET}", "/tmp/../elsewhere"])
def test_resolve_path_rejects_ambiguous_destination(template):
    with pytest.raises(ValueError):
        resolve_path(template)


def test_startup_rejects_all_symlinks_before_any_write(tmp_path):
    target = tmp_path / "unverified"
    target.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(target, target_is_directory=True)
    paths = AppPaths(tmp_path / "corpus", alias / "skill")
    with pytest.raises(ValueError, match="Symlink"):
        startup_check(paths)
    assert not paths.knowledge_store.exists()
    assert list(target.iterdir()) == []


def test_startup_check_creates_missing_dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("CASE_BASE_DIR", str(tmp_path / "case"))
    knowledge_store = tmp_path / "case/Family/Health/Longevity/Health-Panel"
    skill_output = knowledge_store / ".claude/skills/health-panel"
    paths = AppPaths(
        knowledge_store=knowledge_store,
        skill_output=skill_output,
    )
    assert not knowledge_store.exists()
    startup_check(paths)
    assert (knowledge_store / "Transcripts").exists()
    assert (knowledge_store / "Claims").exists()
    assert (knowledge_store / "Index").exists()
    assert skill_output.exists()


@pytest.mark.parametrize("case_base", [None, "relative", "/tmp/../unverified"])
def test_startup_rejects_missing_or_ambiguous_root_before_mkdir(tmp_path, monkeypatch, case_base):
    monkeypatch.delenv("CASE_BASE_DIR", raising=False)
    if case_base is not None:
        monkeypatch.setenv("CASE_BASE_DIR", case_base)
    root = tmp_path / "unverified"
    with pytest.raises(ValueError):
        startup_check(AppPaths(root, root / ".claude/skills/health-panel"))
    assert not root.exists()


def test_startup_rejects_unbound_regular_destination(tmp_path, monkeypatch):
    monkeypatch.setenv("CASE_BASE_DIR", str(tmp_path / "case"))
    root = tmp_path / "unverified"
    with pytest.raises(ValueError, match="Unverified destination"):
        startup_check(AppPaths(root, root / ".claude/skills/health-panel"))
    assert not root.exists()


def test_app_paths_transcript_dir(tmp_path):
    paths = AppPaths(knowledge_store=tmp_path / "Longevity", skill_output=tmp_path / "skill")
    assert paths.transcripts_dir("brian-johnson") == tmp_path / "Longevity" / "Transcripts" / "brian-johnson"
