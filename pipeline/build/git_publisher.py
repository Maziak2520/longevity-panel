from __future__ import annotations
import subprocess
from pathlib import Path


APPROVED_REMOTE = "https://github.com/Maziak2520/health-panel"


def git_publish(skill_output: Path, today: str, *, target_ref: str | None = None) -> str:
    """Publish generated Markdown to an explicit branch, never an implicit upstream.

    No ref means dry-run only. Production authority and corpus transactions remain
    external gates; the build CLI never calls this helper.
    """
    if target_ref is not None:
        if not target_ref.startswith("refs/heads/"):
            raise RuntimeError("Publication requires an explicit refs/heads/ target")
        valid = subprocess.run(
            ["git", "check-ref-format", target_ref], capture_output=True,
        )
        if valid.returncode != 0:
            raise RuntimeError("Invalid publication target ref")
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=skill_output, capture_output=True, text=True,
    )
    if result.returncode != 0:
        return "skipped — output is not inside a git repo"

    repo_root = Path(result.stdout.strip()).resolve()
    if any(p.is_symlink() for p in (skill_output, *skill_output.parents)):
        raise RuntimeError("Git publication refuses symlink output")
    try:
        relative = skill_output.resolve().relative_to(repo_root)
    except ValueError:
        raise RuntimeError("Git output is outside repository") from None

    status = subprocess.run(
        ["git", "status", "--porcelain=v1", "-z", "--untracked-files=no"],
        cwd=repo_root, capture_output=True, text=True,
    )
    if status.returncode != 0:
        raise RuntimeError("Cannot verify Git index")
    if any(entry and entry[0] != " " for entry in status.stdout.split("\0")):
        raise RuntimeError("Git index must be empty before publication")

    files = [relative / "SKILL.md"]
    references = skill_output / "references"
    if references.is_symlink():
        raise RuntimeError("Git publication refuses symlink references")
    files.extend(relative / "references" / p.name for p in sorted(references.glob("*.md")))
    if any((repo_root / p).is_symlink() for p in files):
        raise RuntimeError("Git publication refuses symlink files")
    if any((repo_root / p).exists() and not (repo_root / p).is_file() for p in files):
        raise RuntimeError("Git publication refuses non-regular files")
    pathspecs = [f":(top,literal){p.as_posix()}" for p in files]
    if target_ref is None:
        preview = subprocess.run(
            ["git", "add", "--dry-run", "--", *pathspecs],
            cwd=repo_root, capture_output=True,
        )
        if preview.returncode != 0:
            raise RuntimeError("Cannot preview Git publication")
        return "publication blocked — explicit target ref and production authority required"
    try:
        subprocess.run(
            ["git", "add", "--", *pathspecs],
            cwd=repo_root, check=True, capture_output=True,
        )
        diff = subprocess.run(
            ["git", "diff", "--staged", "--quiet"],
            cwd=repo_root, capture_output=True,
        )
        if diff.returncode == 0:
            return "nothing to commit — skill files unchanged"
        if diff.returncode != 1:
            raise RuntimeError("Cannot inspect staged Git changes")
        subprocess.run(
            ["git", "commit", "-m", f"build: update skill files {today}"],
            cwd=repo_root, check=True, capture_output=True,
        )
    except subprocess.CalledProcessError:
        raise RuntimeError("Git staging or commit failed") from None

    push = subprocess.run(
        ["git", "push", APPROVED_REMOTE, f"HEAD:{target_ref}"],
        cwd=repo_root, capture_output=True, text=True,
    )
    if push.returncode != 0:
        raise RuntimeError("git push failed")
    return f"committed and pushed (build: update skill files {today})"
