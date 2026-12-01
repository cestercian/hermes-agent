"""Tests for the ``hermes hooks`` CLI subcommand."""

from __future__ import annotations

import io
import json
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from agent import shell_hooks
from hermes_cli import hooks as hooks_cli


@pytest.fixture(autouse=True)
def _isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("HERMES_ACCEPT_HOOKS", raising=False)
    shell_hooks.reset_for_tests()
    yield
    shell_hooks.reset_for_tests()


def _hook_script(tmp_path: Path, body: str, name: str = "hook.sh") -> Path:
    p = tmp_path / name
    p.write_text(body)
    p.chmod(0o755)
    return p


def _run(sub_args: SimpleNamespace) -> str:
    """Capture stdout for a hooks_command invocation."""
    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli.hooks_command(sub_args)
    return buf.getvalue()


# ── list ──────────────────────────────────────────────────────────────────


class TestHooksList:

    def test_shows_configured_and_consent_status(self, tmp_path):
        script = _hook_script(
            tmp_path, "#!/usr/bin/env bash\nprintf '{}\\n'\n",
        )
        cfg = {
            "hooks": {
                "pre_tool_call": [
                    {"matcher": "terminal", "command": str(script), "timeout": 30},
                ],
                "on_session_start": [
                    {"command": str(script)},
                ],
            }
        }

        # Approve one of the two so we can see both states in the output
        shell_hooks._record_approval("pre_tool_call", str(script))

        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="list"))

        assert "[pre_tool_call]" in out
        assert "[on_session_start]" in out
        assert "✓ allowed" in out
        assert "✗ not allowlisted" in out
        assert str(script) in out


# ── test ──────────────────────────────────────────────────────────────────


@pytest.mark.platforms("linux")
class TestHooksTest:
    def test_synthetic_payload_matches_production_shape(self, tmp_path):
        """`hermes hooks test` must feed the script stdin in the same
        shape invoke_hook() would at runtime.  Prior to this fix,
        run_once bypassed _serialize_payload and the two paths diverged —
        scripts tested with `hermes hooks test` saw different top-level
        keys than at runtime, silently breaking in production."""
        capture = tmp_path / "captured.json"
        script = _hook_script(
            tmp_path,
            f"#!/usr/bin/env bash\ncat - > {capture}\nprintf '{{}}\\n'\n",
        )
        cfg = {"hooks": {"subagent_stop": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            _run(SimpleNamespace(
                hooks_action="test", event="subagent_stop",
                for_tool=None, payload_file=None,
            ))

        seen = json.loads(capture.read_text())
        # Same top-level keys _serialize_payload produces at runtime
        assert set(seen.keys()) == {
            "hook_event_name", "tool_name", "tool_input",
            "session_id", "cwd", "extra", "profile",
        }
        # parent_session_id was routed to top-level session_id (matches runtime)
        assert seen["session_id"] == "parent-sess"
        assert "parent_session_id" not in seen["extra"]
        # subagent_stop has no tool, so tool_name / tool_input are null
        assert seen["tool_name"] is None
        assert seen["tool_input"] is None

    def test_fires_real_subprocess_and_parses_block(self, tmp_path):
        block_script = _hook_script(
            tmp_path,
            "#!/usr/bin/env bash\n"
            'printf \'{"decision": "block", "reason": "nope"}\\n\'\n',
            name="block.sh",
        )
        cfg = {
            "hooks": {
                "pre_tool_call": [
                    {"matcher": "terminal", "command": str(block_script)},
                ],
            },
        }
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(
                hooks_action="test", event="pre_tool_call",
                for_tool="terminal", payload_file=None,
            ))

        # Parsed block appears in output
        assert '"action": "block"' in out
        assert '"message": "nope"' in out


# ── revoke ────────────────────────────────────────────────────────────────


class TestHooksRevoke:
    def test_revoke_removes_entry(self, tmp_path):
        script = _hook_script(tmp_path, "#!/usr/bin/env bash\n")
        shell_hooks._record_approval("on_session_start", str(script))

        out = _run(SimpleNamespace(hooks_action="revoke", command=str(script)))
        assert "Removed 1" in out
        assert shell_hooks.allowlist_entry_for(
            "on_session_start", str(script),
        ) is None


# ── doctor ────────────────────────────────────────────────────────────────


class TestHooksDoctor:


    def test_flags_mtime_drift(self, tmp_path, monkeypatch):
        """Allowlist with older mtime than current -> drift warning."""
        script = _hook_script(tmp_path, "#!/usr/bin/env bash\nprintf '{}\\n'\n")

        # Manually stash an allowlist entry with an old mtime
        from agent.shell_hooks import allowlist_path
        allowlist_path().parent.mkdir(parents=True, exist_ok=True)
        allowlist_path().write_text(json.dumps({
            "approvals": [
                {
                    "event": "on_session_start",
                    "command": str(script),
                    "approved_at": "2000-01-01T00:00:00Z",
                    "script_mtime_at_approval": "2000-01-01T00:00:00Z",
                }
            ]
        }))

        cfg = {"hooks": {"on_session_start": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="doctor"))
        assert "modified since approval" in out


    def test_unallowlisted_script_is_not_executed(self, tmp_path):
        """Regression for M4: `hermes hooks doctor` used to run every
        listed script against a synthetic payload as part of its JSON
        smoke test, which contradicted the documented workflow of
        "spot newly-added hooks *before they register*".  An un-allowlisted
        script must not be executed during `doctor`."""
        sentinel = tmp_path / "executed"
        # Script would touch the sentinel if executed; we assert it wasn't.
        script = _hook_script(
            tmp_path,
            f"#!/usr/bin/env bash\ntouch {sentinel}\nprintf '{{}}\\n'\n",
        )
        cfg = {"hooks": {"on_session_start": [{"command": str(script)}]}}
        with patch("hermes_cli.config.load_config", return_value=cfg):
            out = _run(SimpleNamespace(hooks_action="doctor"))

        assert not sentinel.exists(), (
            "doctor executed an un-allowlisted script — "
            "M4 gate regressed"
        )
        assert "not allowlisted" in out.lower()
        assert "skipped JSON smoke test" in out

    def test_doctor_smoke_test_fails_nonzero_exit(self, tmp_path):
        """A crashing allowlisted hook is a doctor problem, not "ran clean".

        Runtime logs ``shell hook exited N`` and contributes nothing when the
        script exits non-zero with empty stdout. Doctor must count that the
        same way it counts a bad JSON payload: a failure line carrying the
        exit code and a short stderr tail, then ``N issue(s) found``.
        """
        script = _hook_script(
            tmp_path,
            "#!/usr/bin/env bash\n"
            "echo 'ModuleNotFoundError: No module named yaml' >&2\n"
            "exit 1\n",
            name="fail-hook.sh",
        )
        shell_hooks._record_approval("pre_llm_call", str(script))
        out = _doctor({
            "hooks": {"pre_llm_call": [{"command": str(script), "timeout": 5}]},
        })

        assert "✗ hook exited with code 1" in out
        assert "ModuleNotFoundError: No module named yaml" in out
        assert "1 issue(s) found" in out
        assert "All shell hooks look healthy" not in out
        assert "ran clean" not in out

    def test_doctor_smoke_exit_follows_runtime_block_rule(self, tmp_path):
        """Exit 2 is healthy only as a blocking-event directive.

        ``pre_tool_call`` exit 2 is the block signal runtime honors, so
        doctor must not flag it. The same exit on any other event is an
        ordinary failure, and valid JSON must not hide a non-zero exit.
        Exit 0 with empty stdout stays the observer-only success.
        """
        observer = _hook_script(
            tmp_path, "#!/usr/bin/env bash\nexit 0\n", name="observer.sh",
        )
        blocker = _hook_script(
            tmp_path,
            "#!/usr/bin/env bash\n"
            "printf '%s\\n' '{\"decision\": \"block\", \"reason\": \"nope\"}'\n"
            "exit 2\n",
            name="blocker.sh",
        )
        wrong_event = _hook_script(
            tmp_path, "#!/usr/bin/env bash\nexit 2\n", name="exit2-llm.sh",
        )
        json_crash = _hook_script(
            tmp_path,
            "#!/usr/bin/env bash\nprintf '%s\\n' '{}'\nexit 1\n",
            name="json-crash.sh",
        )
        shell_hooks._record_approval("on_session_start", str(observer))
        shell_hooks._record_approval("pre_tool_call", str(blocker))
        shell_hooks._record_approval("pre_llm_call", str(wrong_event))
        shell_hooks._record_approval("post_llm_call", str(json_crash))
        out = _doctor({
            "hooks": {
                "on_session_start": [{"command": str(observer)}],
                "pre_tool_call": [{"command": str(blocker)}],
                "pre_llm_call": [{"command": str(wrong_event)}],
                "post_llm_call": [{"command": str(json_crash)}],
            },
        })

        observer_out = _hook_section(out, str(observer))
        blocker_out = _hook_section(out, str(blocker))
        wrong_out = _hook_section(out, str(wrong_event))
        crash_out = _hook_section(out, str(json_crash))

        assert "ran clean with empty stdout" in observer_out
        assert "exit=0" in observer_out
        assert "✗" not in observer_out

        assert "produced valid JSON" in blocker_out
        assert "✗ hook exited" not in blocker_out

        assert "✗ hook exited with code 2" in wrong_out
        assert "✗ hook exited with code 1" in crash_out
        assert "produced valid JSON" not in crash_out

        assert "2 issue(s) found" in out
        assert "All shell hooks look healthy" not in out


def _doctor(cfg: dict) -> str:
    with patch("hermes_cli.config.load_config", return_value=cfg):
        return _run(SimpleNamespace(hooks_action="doctor"))


def _hook_section(out: str, command: str) -> str:
    """The doctor block for one hook, from its header through the next hook."""
    marker = f"] {command}"
    start = out.index(marker) + len(marker)
    rest = out[start:]
    nxt = rest.find("\n  [")
    return rest if nxt < 0 else rest[:nxt]


def test_print_run_result_shows_decision_for_error_and_timeout():
    """A failing hook's decision must be printed, not hidden by early returns (#115968).

    run_once always sets ``parsed`` (agent/shell_hooks.py::_evaluate_result), so `hooks test` must show
    it even when the hook errored or timed out. Before this fix the ``return`` on error/timeout skipped
    the parsed tail, so a fail-closed blocker rendered identically to a fail-open pass-through.
    """
    parsed = {"action": "block", "message": "hook failed closed: command not found"}

    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result(
            {"error": "command not found", "parsed": parsed}
        )
    out = buf.getvalue()
    assert "✗ error: command not found" in out
    assert '"action": "block"' in out
    assert '"message": "hook failed closed: command not found"' in out

    buf = io.StringIO()
    with redirect_stdout(buf):
        hooks_cli._print_run_result(
            {"timed_out": True, "elapsed_seconds": 2.33, "parsed": parsed}
        )
    out = buf.getvalue()
    assert "✗ timed out after 2.33s" in out
    assert '"action": "block"' in out


def test_hooks_test_distinguishes_fail_closed_from_fail_open(tmp_path):
    """`hermes hooks test` on a missing command shows the dispatcher's decision (#115968).

    Drives the real CLI subcommand: a fail_closed hook whose command does not exist
    must print the block decision, while the fail-open twin prints the "contributed
    nothing" line — the two must not render identically.
    """
    cfg = {
        "hooks": {
            "pre_tool_call": [
                {"matcher": "terminal", "command": "/nonexistent/hook-closed.sh",
                 "fail_closed": True},
                {"matcher": "terminal", "command": "/nonexistent/hook-open.sh"},
            ],
        },
        "hooks_auto_accept": True,
    }
    with patch("hermes_cli.config.load_config", return_value=cfg):
        out = _run(SimpleNamespace(
            hooks_action="test", event="pre_tool_call",
            for_tool="terminal", payload_file=None,
        ))

    closed, open_ = out.split("/nonexistent/hook-open.sh", 1)
    assert "✗ error:" in closed and "✗ error:" in open_
    assert '"action": "block"' in closed
    assert "failed closed" in closed
    assert '"action": "block"' not in open_
    assert "contributed nothing" in open_
