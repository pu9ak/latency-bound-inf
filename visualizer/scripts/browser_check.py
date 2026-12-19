"""Open a static Frameglass report in a headless browser and check what it shows.

    uv run --with playwright python visualizer/scripts/browser_check.py REPORT_DIR A B \
        [--kernel NAME|BLOCKS|THREADS] [--out DIR]

(Once: `uv run --with playwright python -m playwright install chromium`.)

Opens REPORT_DIR/index.html#compare=A,B&kernel=..., as a reader would from a link,
and checks the page against the report's own data (visualizer.compare, through
data.js): both captures' frame times and miss counts, the kernel group row, the
selected kernel's memory row, and both timelines drawn. Then it changes D and
checks that the miss counts follow, reloads the link, and checks the selection
survives. Writes screenshots and a check log to --out; exits 1 on any failure
or console error.
"""

import argparse
import json
import sys
from pathlib import Path

from playwright.sync_api import sync_playwright


def number(text: str) -> float:
    return float(text.split()[0].replace(",", ""))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--kernel")
    parser.add_argument("--frame", type=int, help="frame to open in both timelines")
    parser.add_argument("--out", type=Path, default=Path("browser-check"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    raw = (args.report / "data.js").read_text()
    data = json.loads(raw.removeprefix("window.FRAMEGLASS_DATA = ").rstrip().rstrip(";"))
    oracle = data["compares"][f"{args.a}|{args.b}"]
    kernel = args.kernel or oracle["kernels"][0]["key"]
    page_uri = (args.report / "index.html").resolve().as_uri()
    url = f"{page_uri}#compare={args.a},{args.b}&kernel={kernel}"
    if args.frame is not None:
        url += f"&frame={args.frame}"

    checks, errors = [], []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(("PASS " if ok else "FAIL ") + name + (f": {detail}" if detail else ""))

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1000})
        page.on("console", lambda m: m.type == "error" and errors.append(m.text))
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(url)
        page.wait_for_selector("#compare:not([hidden])")
        page.wait_for_timeout(500)

        tiles = page.locator("#cmp-deadline-tiles .tile")
        for i, side in enumerate(("a", "b")):
            shown = number(tiles.nth(i).locator(".value").inner_text())
            expected = oracle[side]["values"]["frame_ms"]
            check(
                f"{side.upper()} frame time shown",
                round(shown) == round(expected),
                f"page {shown} ms, data {expected:.1f} ms",
            )
            line = tiles.nth(i).locator(".line").inner_text()
            if oracle[side]["deadline"]:
                misses = oracle[side]["misses"]
                check(f"{side.upper()} misses shown", line.startswith(f"{misses} of "), line)

        row = page.locator("#cmp-kernels tbody tr.selected")
        check("selected kernel group is listed", row.count() == 1, kernel)
        if row.count():
            cells = row.locator("td").all_inner_texts()
            want = next(r for r in oracle["kernels"] if r["key"] == kernel)
            if want["a"] and want["b"]:
                check(
                    "kernel group A and B ms/frame",
                    abs(number(cells[3]) - want["a"]["ms_per_frame"]) < 0.01
                    and abs(number(cells[4]) - want["b"]["ms_per_frame"]) < 0.01,
                    f"{cells[3]} / {cells[4]}",
                )
        memory = page.locator("#cmp-kernel-table tbody tr").all_inner_texts()
        check(
            "memory rows name their source or why they are unknown",
            any("L2" in r for r in memory) and all("0.0%" not in r or "hit" in r for r in memory),
            " | ".join(r.replace("\t", " ")[:140] for r in memory if "L2" in r or "DRAM" in r),
        )
        # #43 "Evidence": a launch with no counter of its own reads unknown, even when the
        # group has an L2 rate from a separate Nsight Compute repeat
        group_l2 = next((r for r in memory if r.startswith("L2 (Nsight Compute)")), "")
        launch_l2 = next((r for r in memory if r.startswith("L2 hit of the evidence launch")), "")
        check(
            "an evidence launch without its own L2 counter reads unknown",
            launch_l2 != "" and "%" not in launch_l2 and "unknown" in launch_l2,
            f"group: {group_l2.replace(chr(9), ' ')[:90]} | "
            f"launch: {launch_l2.replace(chr(9), ' ')[:90]}",
        )
        for side in ("a", "b"):
            width = page.eval_on_selector(f"#cmp-{side}-timeline", "c => c.width")
            check(f"{side.upper()} timeline drawn", width > 0, f"{width} px")
        page.screenshot(path=str(args.out / "compare.png"), full_page=True)

        # D changed: miss counts follow the stored answers at the new D
        new_d = 1.0e9
        page.fill("#cmp-deadline", str(new_d))
        page.dispatch_event("#cmp-deadline", "input")
        line = page.locator("#cmp-deadline-tiles .tile .line").first.inner_text()
        unanswered = sum(x is None for x in oracle["a"]["latencies_ms"])
        check("misses follow a new D", line.startswith(f"{unanswered} of "), line)

        page.reload()
        page.wait_for_selector("#compare:not([hidden])")
        page.wait_for_timeout(300)
        check(
            "selection survives reload", page.locator("#cmp-kernels tbody tr.selected").count() == 1
        )

        page.goto(f"{page_uri}#{args.a}&frame=1")
        page.wait_for_selector("#bundle:not([hidden])")
        page.wait_for_timeout(300)
        page.screenshot(path=str(args.out / "single.png"), full_page=True)
        check("single capture opens from its link", page.locator("#title").inner_text() != "")
        browser.close()

    check("no console errors", not errors, "; ".join(errors)[:500])
    (args.out / "checks.json").write_text(
        json.dumps({"url": url, "checks": checks, "console_errors": errors}, indent=1)
    )
    sys.exit(0 if all(c["ok"] for c in checks) else 1)


if __name__ == "__main__":
    main()
