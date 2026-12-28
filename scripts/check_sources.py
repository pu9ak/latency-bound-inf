"""Check that every quote in a source list is really in the document it cites.

    python scripts/check_sources.py control-folder/notes/design-decisions-sources.csv

Downloads each URL once, turns PDFs (pdftotext) and web pages into text, and looks for the quote.
Only letters and digits are compared, so line breaks, hyphenation and markup do not matter.
Exits with 1 if a quote is missing.
"""

import csv
import html
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path


def text_of(url: str) -> str:
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "source"
        fetch = ["curl", "-sSfL", "--max-time", "60", "-A", "Mozilla/5.0", "-o", str(path), url]
        subprocess.run(fetch, check=True, capture_output=True)
        if path.read_bytes()[:4] == b"%PDF":
            done = subprocess.run(["pdftotext", str(path), "-"], capture_output=True, check=True)
            return done.stdout.decode(errors="ignore")
        page = path.read_text(errors="ignore")
    if "<html" in page[:2000].lower():
        page = re.sub(r"(?s)<(script|style).*?</\1>", " ", page)
        page = html.unescape(re.sub(r"<[^>]+>", " ", page))
    return page


def key(text: str) -> str:
    return re.sub(r"[\W_]+", "", text.lower())


def main() -> None:
    with open(sys.argv[1], newline="") as f:
        rows = list(csv.DictReader(f))
    urls = sorted({r["url"] for r in rows})

    def fetch(url: str) -> tuple[str, str | None]:
        try:
            return url, key(text_of(url))
        except subprocess.CalledProcessError:
            return url, None

    with ThreadPoolExecutor(6) as pool:
        texts = dict(pool.map(fetch, urls))
    bad = 0
    for r in rows:
        text = texts[r["url"]]
        state = "unreachable" if text is None else "found" if key(r["quote"]) in text else "MISSING"
        bad += state != "found"
        print(f"{state:12} {r['id']:22} {r['url']}")
    print(f"{len(rows) - bad} of {len(rows)} quotes found")
    sys.exit(bad > 0)


if __name__ == "__main__":
    main()
