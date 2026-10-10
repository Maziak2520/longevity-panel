import subprocess
import pytest
from pipeline.build.git_publisher import APPROVED_REMOTE, git_publish


def test_git_publish_commits_changes(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path)
    status = git_publish(tmp_path, "2026-07-02", target_ref="refs/heads/main")
    assert "committed and pushed" in status
    assert ["git", "commit", "-m", "build: update skill files 2026-07-02"] in calls
    assert ["git", "push", APPROVED_REMOTE, "HEAD:refs/heads/main"] in calls


def test_git_publish_no_changes(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path, diff_code=0)
    assert "nothing to commit" in git_publish(tmp_path, "2026-07-02", target_ref="refs/heads/main")
    assert not any(argv[1] in ("commit", "push") for argv in calls)


def test_git_publish_not_a_repo(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path, repo_code=1)
    assert "not inside a git repo" in git_publish(tmp_path, "2026-07-02")
    assert not any(argv[1] in ("add", "commit", "push") for argv in calls)


def test_git_publish_push_failure_raises(monkeypatch, tmp_path):
    _offline_transport(monkeypatch, tmp_path, push_code=1)
    with pytest.raises(RuntimeError, match="git push failed"):
        git_publish(tmp_path, "2026-07-02", target_ref="refs/heads/main")


def _offline_transport(monkeypatch, repo, staged="", diff_code=1, push_code=0, repo_code=0, ref_code=0):
    calls = []
    def run(argv, **kwargs):
        calls.append(argv)
        command = argv[1]
        code = {"diff": diff_code, "push": push_code, "rev-parse": repo_code,
                "check-ref-format": ref_code}.get(command, 0)
        stdout = str(repo) if command == "rev-parse" else staged if command == "status" else ""
        return subprocess.CompletedProcess(argv, code, stdout, "PRIVATE_SYNTHETIC_SENTINEL")
    monkeypatch.setattr("pipeline.build.git_publisher.subprocess.run", run)
    return calls


def test_offline_publication_scopes_generated_markdown(monkeypatch, tmp_path):
    skill = tmp_path / ".claude/skills/health-panel"
    refs = skill / "references"
    refs.mkdir(parents=True)
    (skill / "SKILL.md").write_text("synthetic skill")
    (refs / "synthetic.md").write_text("synthetic reference")
    (skill / ".env").write_text("NONFUNCTIONAL_SYNTHETIC_VALUE")
    (tmp_path / "unrelated.md").write_text("private synthetic document")
    calls = _offline_transport(monkeypatch, tmp_path)
    assert "committed and pushed" in git_publish(skill, "2026-10-10", target_ref="refs/heads/main")
    adds = [argv for argv in calls if argv[1] == "add"]
    assert adds == [["git", "add", "--",
                     ":(top,literal).claude/skills/health-panel/SKILL.md",
                     ":(top,literal).claude/skills/health-panel/references/synthetic.md"]]


@pytest.mark.parametrize("candidate", ["SKILL.md", "references/private.md"])
def test_offline_publication_rejects_markdown_directories(monkeypatch, tmp_path, candidate):
    skill = tmp_path / ".claude/skills/health-panel"
    skill.mkdir(parents=True)
    if candidate != "SKILL.md":
        (skill / "SKILL.md").write_text("synthetic skill")
    directory = skill / candidate
    directory.mkdir(parents=True)
    (directory / ".env").write_text("NONFUNCTIONAL_SYNTHETIC_VALUE")
    calls = _offline_transport(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="non-regular"):
        git_publish(skill, "2026-10-10")
    assert not any(argv[1] in ("add", "commit", "push") for argv in calls)


def test_offline_publication_rejects_preexisting_index(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path, staged="M  unrelated.md\0")
    with pytest.raises(RuntimeError, match="index must be empty"):
        git_publish(tmp_path, "2026-10-10")
    assert not any(argv[1] in ("add", "commit", "push") for argv in calls)


def test_offline_publication_diff_error_blocks_commit(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path, diff_code=2)
    with pytest.raises(RuntimeError, match="Cannot inspect"):
        git_publish(tmp_path, "2026-10-10", target_ref="refs/heads/main")
    assert not any(argv[1] in ("commit", "push") for argv in calls)


def test_offline_publication_failure_hides_payload(monkeypatch, tmp_path):
    _offline_transport(monkeypatch, tmp_path, push_code=1)
    with pytest.raises(RuntimeError, match="git push failed") as error:
        git_publish(tmp_path, "2026-10-10", target_ref="refs/heads/main")
    assert "PRIVATE_SYNTHETIC_SENTINEL" not in str(error.value)


def test_missing_ref_only_previews_scoped_paths(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path)
    assert "publication blocked" in git_publish(tmp_path, "2026-10-10")
    adds = [argv for argv in calls if argv[1] == "add"]
    assert adds and all("--dry-run" in argv for argv in adds)
    assert not any(argv[1] in ("commit", "push") for argv in calls)


@pytest.mark.parametrize("target", ["main", "HEAD", "https://invalid.example", "refs/tags/v1"])
def test_non_branch_target_rejected_before_git(monkeypatch, tmp_path, target):
    calls = _offline_transport(monkeypatch, tmp_path)
    with pytest.raises(RuntimeError, match="explicit refs/heads/"):
        git_publish(tmp_path, "2026-10-10", target_ref=target)
    assert calls == []


def test_invalid_branch_ref_rejected_before_staging(monkeypatch, tmp_path):
    calls = _offline_transport(monkeypatch, tmp_path, ref_code=1)
    with pytest.raises(RuntimeError, match="Invalid publication target"):
        git_publish(tmp_path, "2026-10-10", target_ref="refs/heads/bad..ref")
    assert calls == [["git", "check-ref-format", "refs/heads/bad..ref"]]
