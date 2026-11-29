"""A branch already checked out in another worktree is not a card failure.

``git worktree add`` fails with ``already used by worktree`` while some other
live worktree holds the branch. That is a host condition the card cannot
clear, so it must not spend ``failure_limit`` (default 2) the way an ordinary
``spawn_failed`` does. The run is ``workspace_held``, the respawn guard spaces
retries with ``infrastructure_cooldown``, and a later tick spawns once the
holder is gone.

Regression for #161487.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME with an empty kanban DB."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        [
            "git", "-C", str(cwd),
            "-c", "user.name=Test User",
            "-c", "user.email=test@example.com",
            "-c", "commit.gpgsign=false",
            *args,
        ],
        check=True, capture_output=True, text=True,
    )


def _make_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    repo.mkdir()
    subprocess.run(
        ["git", "init", "-b", "main", str(repo)],
        check=True, capture_output=True, text=True,
    )
    (repo / "README.md").write_text("base\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(repo, "commit", "-m", "init")
    return repo


def _runs(conn, task_id: str):
    return conn.execute(
        "SELECT outcome, metadata FROM task_runs WHERE task_id = ? ORDER BY id",
        (task_id,),
    ).fetchall()


def _task(conn, task_id: str):
    return conn.execute(
        "SELECT status, consecutive_failures, last_failure_error FROM tasks WHERE id = ?",
        (task_id,),
    ).fetchone()


def test_held_worktree_does_not_spend_failure_limit(
    kanban_home, tmp_path, monkeypatch, all_assignees_spawnable,
):
    """Three held-branch spawns stay under a limit of 2, then a free branch spawns.

    The holder path from git's message is kept on the run. While the cooldown
    is open the dispatcher does not try again. After it elapses and the other
    worktree is gone, the same card spawns with the counter still at zero.
    """
    repo = _make_repo(tmp_path)
    holder = repo / ".worktrees" / "holder"
    _git(repo, "worktree", "add", str(holder), "-b", "feature", "HEAD")
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")

    def spawn_ok(task, workspace, board=None):
        return 4242

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="needs the held branch", assignee="a",
            workspace_kind="worktree", workspace_path=str(repo),
            branch_name="feature",
        )
        for _ in range(3):
            res = kbd.dispatch_once(conn, spawn_fn=spawn_ok, failure_limit=2)
            assert res.auto_blocked == []
            assert res.spawned == []

        row = _task(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("ready", 0)
        assert "already used by worktree" in row["last_failure_error"]
        runs = _runs(conn, tid)
        assert [r["outcome"] for r in runs] == ["workspace_held"] * 3
        kinds = [
            r["kind"] for r in conn.execute(
                "SELECT kind FROM task_events WHERE task_id = ? "
                "AND kind IN ('workspace_held', 'spawn_failed', 'gave_up') ORDER BY id",
                (tid,),
            )
        ]
        assert kinds == ["workspace_held"] * 3
        for run in runs:
            meta = json.loads(run["metadata"])
            assert meta["infrastructure"] is True
            assert Path(meta["holder"]).resolve() == holder.resolve()

        monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "300")
        assert kbd.check_respawn_guard(conn, tid) == "infrastructure_cooldown"
        held = kbd.dispatch_once(conn, spawn_fn=spawn_ok, failure_limit=2)
        assert held.respawn_guarded == [(tid, "infrastructure_cooldown")]
        assert len(_runs(conn, tid)) == 3
        assert _task(conn, tid)["consecutive_failures"] == 0

        monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
        _git(repo, "worktree", "remove", "--force", str(holder))
        freed = kbd.dispatch_once(conn, spawn_fn=spawn_ok, failure_limit=2)
        assert freed.auto_blocked == []
        assert freed.spawned and freed.spawned[0][0] == tid
        row = _task(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("running", 0)


def test_ordinary_workspace_spawn_error_still_counts(
    kanban_home, tmp_path, monkeypatch, all_assignees_spawnable,
):
    """A workspace error that is not a held branch still spends the budget.

    Two failures at ``failure_limit=2`` park the card. The held-branch path
    must not have swallowed every resolution error.
    """
    monkeypatch.setenv("HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS", "0")
    missing = tmp_path / "not-a-repo"

    def spawn_ok(task, workspace, board=None):
        raise AssertionError("workspace resolution should fail before spawn")

    with kbc.connect() as conn:
        tid = kb.create_task(
            conn, title="bad workspace", assignee="a",
            workspace_kind="worktree", workspace_path=str(missing),
            branch_name="feature",
        )
        first = kbd.dispatch_once(conn, spawn_fn=spawn_ok, failure_limit=2)
        assert first.auto_blocked == []
        row = _task(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("ready", 1)
        runs = _runs(conn, tid)
        assert [r["outcome"] for r in runs] == ["spawn_failed"]
        assert json.loads(runs[0]["metadata"]).get("infrastructure") is not True

        second = kbd.dispatch_once(conn, spawn_fn=spawn_ok, failure_limit=2)
        assert second.auto_blocked == [tid]
        row = _task(conn, tid)
        assert (row["status"], row["consecutive_failures"]) == ("blocked", 2)
        assert [r["outcome"] for r in _runs(conn, tid)] == ["spawn_failed", "gave_up"]
