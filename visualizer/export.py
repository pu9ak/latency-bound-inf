"""Write a static copy of the viewer with some bundles, to open without a server.

    uv run python -m visualizer.export --out DIR <bundle dir> [<bundle dir> ...]

DIR/index.html opens straight from the file system, or from any static web host.
The bundles, their library entries and every ordered comparison (visualizer.compare)
are in DIR/data.js, so the page needs no server and no network. Notes are read-only
there. DIR/sources.json gives the SHA-256 of each bundle's files (and of raw files
kept elsewhere, from the bundle's raw-files.sha256), so a reader can check a copy
of the raw trace against the one the report was made from.

Deep links work the same as in the served viewer:
    index.html#<bundle id>&frame=<i>
    index.html#compare=<id A>,<id B>&kernel=<name|blocks|threads>&frame=<i>
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

from visualizer import compare
from visualizer.serve import VIEWER_DIR, summarize

HASHED = ["bundle.json", "frames.jsonl", "meta.json", "profile.sqlite", "profile.nsys-rep"]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def export(bundle_dirs: list[Path], out: Path) -> Path:
    bundle_dirs = [Path(d) for d in bundle_dirs]
    out.mkdir(parents=True, exist_ok=True)
    bundles = {d.name: compare.load(d) for d in bundle_dirs}
    data = {
        "library": [summarize(d) for d in sorted(bundle_dirs, key=lambda d: d.name, reverse=True)],
        "bundles": bundles,
        "compares": {
            f"{a}|{b}": compare.compare(bundles[a], bundles[b])
            for a in bundles
            for b in bundles
            if a != b
        },
    }
    sources = {}
    for d in bundle_dirs:
        hashes = {name: sha256(d / name) for name in HASHED if (d / name).exists()}
        # raw files kept elsewhere (too large for git) list their checksums here
        listed = d / "raw-files.sha256"
        if listed.exists():
            for line in listed.read_text().splitlines():
                digest, name = line.split(maxsplit=1)
                hashes.setdefault(name.strip(), digest)
        sources[d.name] = hashes
    for name in ("app.js", "style.css"):
        shutil.copyfile(VIEWER_DIR / name, out / name)
    page = (VIEWER_DIR / "index.html").read_text()
    script = '<script src="app.js"></script>'
    assert page.count(script) == 1, "index.html must load app.js once"
    (out / "index.html").write_text(
        page.replace(script, '<script src="data.js"></script>\n  ' + script)
    )
    (out / "data.js").write_text(
        "window.FRAMEGLASS_DATA = " + json.dumps(data, separators=(",", ":")) + ";\n"
    )
    (out / "sources.json").write_text(json.dumps(sources, indent=2) + "\n")
    return out / "index.html"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundles", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    print(f"report: {export(args.bundles, args.out)}")


if __name__ == "__main__":
    main()
