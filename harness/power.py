"""Verified nvpmodel transitions; restore the original mode after every exit."""

import re
import subprocess
from contextlib import contextmanager
from pathlib import Path


class PowerModeError(RuntimeError):
    """A requested mode could not be applied or the original mode restored."""


def profiles(path: Path = Path("/etc/nvpmodel.conf")) -> dict[str, int]:
    found = re.findall(r"<\s*POWER_MODEL\s+ID\s*=\s*(\d+)\s+NAME\s*=\s*([^>]+)>", path.read_text())
    result = {}
    for ident, name in found:
        name = name.strip()
        if name in result:
            raise PowerModeError(f"ambiguous power-mode name: {name}")
        result[name] = int(ident)
    if not result:
        raise PowerModeError(f"no power profiles found in {path}")
    return result


def read_state() -> dict:
    answer = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=10)
    if answer.returncode:
        raise PowerModeError(f"cannot query power mode: {answer.stderr.strip()}")
    name = re.search(r"^NV Power Mode:\s*(.+)$", answer.stdout, re.MULTILINE)
    ident = re.search(r"^\s*(\d+)\s*$", answer.stdout, re.MULTILINE)
    if not name or not ident:
        raise PowerModeError(f"unrecognized nvpmodel query: {answer.stdout!r}")
    return {"id": int(ident.group(1)), "name": name.group(1).strip(), "raw": answer.stdout}


def set_mode(ident: int) -> dict:
    if isinstance(ident, bool) or not isinstance(ident, int) or ident < 0:
        raise PowerModeError("power-mode ID must be a non-negative integer")
    command = ["sudo", "-n", "nvpmodel", "-m", str(ident)]
    answer = subprocess.run(command, input="n\n", capture_output=True, text=True, timeout=30)
    result = {
        "command": command,
        "returncode": answer.returncode,
        "stdout": answer.stdout,
        "stderr": answer.stderr,
    }
    if answer.returncode or "reboot" in (answer.stdout + answer.stderr).lower():
        error = PowerModeError(f"power-mode change failed or requires a reboot: {result}")
        error.result = result
        raise error
    return result


@contextmanager
def transition(requested: str, record: dict, *, query=None, apply=None, available=None):
    """An attempted change is restored even if applying it fails partway through."""
    query = query or read_state
    apply = apply or set_mode
    available = profiles() if available is None else available
    before = query()
    record.update(requested=requested, before=before, attempted=False, restored=False)
    if requested not in available:
        raise PowerModeError(f"unknown power mode {requested!r}; available: {sorted(available)}")
    target = available[requested]
    original_error = None
    try:
        if target != before["id"]:
            record["attempted"] = True
            record["set"] = apply(target)
        during = query()
        record["during"] = during
        if during["id"] != target or during["name"] != requested:
            raise PowerModeError(f"requested {requested}, but active mode is {during}")
        yield record
    except BaseException as exc:
        original_error = exc
        record["error"] = repr(exc)
        if hasattr(exc, "result"):
            record["failed_command"] = exc.result
        raise
    finally:
        try:
            if record["attempted"]:
                record["restore"] = apply(before["id"])
            after = query()
            record["after"] = after
            record["restored"] = after["id"] == before["id"] and after["name"] == before["name"]
            if not record["restored"]:
                raise PowerModeError(f"original power mode was not restored: {after}")
        except Exception as exc:
            record["restore_error"] = repr(exc)
            if original_error is None:
                raise
            original_error.add_note(f"Power restoration also failed: {exc!r}")
