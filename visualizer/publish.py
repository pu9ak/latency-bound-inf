"""Publish Frameglass runs to the repo's GitHub Pages (#43 step 8, #17 "Publication").

    uv run python -m visualizer.publish RUN_ID=DIR [RUN_ID=DIR ...] [--no-push] [--verify]

Each DIR (a results folder's static report, a period page, ...) is copied to
gh-pages:frameglass/runs/<RUN_ID>/ with every file's size and SHA-256 in
gh-pages:frameglass/manifest.json; gh-pages:frameglass/index.html lists the runs. Only the
frameglass/ folder is written: the project site on gh-pages is left as it is.

- Append-only: a run already published with the same files is skipped; a run ID published with
  different files is refused (publish it under a new ID). Earlier runs are never changed.
- Safe to repeat: the commit is built in a temporary worktree of origin/gh-pages; if the push is
  rejected (another publish got there first) it fetches, rebuilds and tries again. An interrupted
  publish is completed by running the same command again.
- --verify: wait for Pages, then download every file of the runs published now and compare its
  SHA-256 with the manifest, and check that every earlier run's index page still resolves.
"""

import argparse
import hashlib
import html
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.request
from datetime import datetime
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SITE = "https://pu9ak.github.io/latency-bound-inf/frameglass"
ROOT = "frameglass"


def git(*args: str, cwd: Path = REPO, check: bool = True) -> str:
    env = os.environ | {"GIT_TERMINAL_PROMPT": "0"}
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, env=env)
    if check and r.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)}: {r.stderr.strip()}")
    return r.stdout


def files_of(d: Path) -> dict[str, dict]:
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file():
            data = p.read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            out[p.relative_to(d).as_posix()] = {"bytes": len(data), "sha256": digest}
    return out


def entry_page(run_dir: Path) -> str:
    for name in ("index.html", "report/index.html", "page/index.html", "README.md"):
        if (run_dir / name).exists():
            return name
    return ""


def library(manifest: dict) -> str:
    rows = []
    for run in manifest["runs"]:
        link = f"runs/{run['id']}/{run['entry']}" if run["entry"] else f"runs/{run['id']}/"
        rows.append(f"<tr><td><a href=\"{html.escape(link)}\">{html.escape(run['id'])}</a></td>"
                    f"<td>{html.escape(run['published'])}</td><td>{len(run['files'])}</td>"
                    f"<td>{sum(f['bytes'] for f in run['files'].values()) / 1e6:.1f} MB</td>"
                    f"<td><code>{html.escape(run['source_commit'])}</code></td>"
                    f"<td><a href=\"runs/{html.escape(run['id'])}/SHA256SUMS\">SHA256SUMS</a>"
                    "</td></tr>")  # fmt: skip
    return ("<!DOCTYPE html><html><head><meta charset=\"utf-8\"><title>Frameglass runs</title>"
            "<style>body{font:14px system-ui;margin:24px;max-width:1100px}td,th{padding:4px 10px;"
            "border-bottom:1px solid #ddd;text-align:left}th{color:#666;font-weight:500}</style>"
            "</head><body><h2>Frameglass runs</h2><p>Kernel-level frame profiles from the Thor "
            "(latency-bound inference). Each run opens offline from its folder; every file's "
            "SHA-256 is in <a href=\"manifest.json\">manifest.json</a> and the run's SHA256SUMS. "
            "Runs are never changed after publication; a new version gets a new ID.</p>"
            "<table><tr><th>run</th><th>published</th><th>files</th><th>size</th>"
            "<th>source commit</th><th>checksums</th></tr>" + "".join(rows)
            + "</table></body></html>")  # fmt: skip


def build(work: Path, runs: list[tuple[str, Path]], commit: str) -> list[str]:
    """Add the runs to the worktree; returns the IDs actually added (append-only)."""
    root = work / ROOT
    root.mkdir(exist_ok=True)
    path = root / "manifest.json"
    manifest = json.loads(path.read_text()) if path.exists() else {"runs": []}
    known = {r["id"]: r for r in manifest["runs"]}
    added = []
    for run_id, src in runs:
        files = files_of(src)
        if run_id in known:
            if known[run_id]["files"] == files:
                continue  # already published with the same files: nothing to do
            raise SystemExit(f"run {run_id} is published with other files: publish under a new ID")
        dest = root / "runs" / run_id
        shutil.copytree(src, dest)
        (dest / "SHA256SUMS").write_text("".join(f"{f['sha256']}  {name}\n"
                                                 for name, f in files.items()))  # fmt: skip
        manifest["runs"].append({
            "id": run_id, "entry": entry_page(src),
            "published": datetime.now().astimezone().isoformat(timespec="seconds"),
            "source_commit": commit,
            "source": str(src.relative_to(REPO)) if src.is_relative_to(REPO) else str(src),
            "files": files,
        })  # fmt: skip
        added.append(run_id)
    path.write_text(json.dumps(manifest, indent=1) + "\n")
    (root / "index.html").write_text(library(manifest))
    (work / ".nojekyll").touch()
    return added


def publish(runs: list[tuple[str, Path]], push: bool, attempts: int = 4) -> list[str]:
    commit = git("rev-parse", "--short", "HEAD").strip()
    for attempt in range(1, attempts + 1):
        git("fetch", "-q", "origin", "gh-pages")
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp) / "site"
            git("worktree", "add", "-q", "--detach", str(work), "origin/gh-pages")
            try:
                added = build(work, runs, commit)
                if not added:
                    print("nothing new to publish")
                    return []
                git("add", "-A", ROOT, ".nojekyll", cwd=work)
                git("commit", "-q", "-m", f"Frameglass: publish {', '.join(added)}", cwd=work)
                if not push:
                    print(f"committed in a worktree, not pushed (--no-push): {added}")
                    return added
                r = subprocess.run(["git", "push", "-q", "origin", "HEAD:gh-pages"], cwd=work,
                                   capture_output=True, text=True)  # fmt: skip
                if r.returncode == 0:
                    print(f"published {added} (attempt {attempt})")
                    return added
                print(f"push rejected (attempt {attempt}): {r.stderr.strip()[:120]}; retrying")
            finally:
                git("worktree", "remove", "--force", str(work), check=False)
        time.sleep(3 * attempt)
    raise SystemExit("could not publish after retries")


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"Cache-Control": "no-cache"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def verify(run_ids: list[str], wait_s: int = 600) -> bool:
    deadline = time.time() + wait_s
    while True:
        try:
            manifest = json.loads(fetch(f"{SITE}/manifest.json?t={int(time.time())}"))
            if all(any(r["id"] == i for r in manifest["runs"]) for i in run_ids):
                break
        except Exception:  # noqa: BLE001 - Pages not built yet
            pass
        if time.time() > deadline:
            print("Pages did not show the new runs in time")
            return False
        time.sleep(15)
    ok = True
    for run in manifest["runs"]:
        if run["id"] in run_ids:
            base = f"{SITE}/runs/{run['id']}"
            bad = [n for n, f in run["files"].items()
                   if hashlib.sha256(fetch(f"{base}/{n}")).hexdigest() != f["sha256"]]  # fmt: skip
            total = len(run["files"])
            print(f"{run['id']}: {total - len(bad)} of {total} files match their SHA-256")
            ok &= not bad
        else:
            entry = f"{SITE}/runs/{run['id']}/{run['entry']}"
            try:
                fetch(entry)
                print(f"{run['id']} (earlier): {entry} resolves")
            except Exception as exc:  # noqa: BLE001
                print(f"{run['id']} (earlier): {entry} FAILS: {exc}")
                ok = False
    return ok


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", nargs="*", help="RUN_ID=DIR")
    parser.add_argument("--no-push", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument(
        "--verify-only", action="store_true", help="verify the run IDs; publish nothing"
    )
    args = parser.parse_args()
    runs = []
    for item in args.runs:
        run_id, _, d = item.partition("=")
        runs.append((run_id, Path(d).resolve()))
    if args.verify_only:
        raise SystemExit(0 if verify([r for r, _ in runs]) else 1)
    added = publish(runs, push=not args.no_push) if runs else []
    if args.verify:
        ids = added or [r for r, _ in runs]
        raise SystemExit(0 if verify(ids) else 1)


if __name__ == "__main__":
    main()
