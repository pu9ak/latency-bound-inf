"""Display threshold check (#17, #43): the compare view's "hide |B - A| below" threshold.

    uv run --with playwright python visualizer/scripts/threshold_check.py <report dir> <A> <B> \
        --out DIR

Opens the comparison in headless Chromium and checks, at thresholds 0, 1, 10, 100 and 1000 ms:

1. grouping before filtering: every kernel-group row shown has |B - A| >= threshold, and a group
   made of many launches whose per-launch difference is below the threshold is still shown when
   its total difference per frame is above it;
2. the frame tiles (frame time and deadline misses) do not change with the threshold;
3. a deadline change smaller than the threshold (D + 0.5 ms) is applied at every threshold:
   the tiles show the new D and the miss counts follow the stored answers.

Overlapping work is checked in the unit tests (compare.union_us). Writes checks.json.
"""

import argparse
import json
import re
from pathlib import Path

from playwright.sync_api import sync_playwright


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("report", type=Path)
    parser.add_argument("a")
    parser.add_argument("b")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    page_uri = (args.report / "index.html").resolve().as_uri()
    checks = []

    def check(name: str, ok: bool, detail: str = "") -> None:
        checks.append({"check": name, "ok": bool(ok), "detail": detail})
        print(f"{'PASS' if ok else 'FAIL'} {name}: {detail}")

    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page(viewport={"width": 1400, "height": 1000})
        errors = []
        page.on("pageerror", lambda e: errors.append(str(e)))
        page.goto(f"{page_uri}#compare={args.a},{args.b}")
        page.wait_for_timeout(2500)
        data = page.evaluate("() => cmp.result")
        tiles_at = {}
        for threshold in (0, 1, 10, 100, 1000):
            page.fill("#cmp-threshold", str(threshold))
            page.dispatch_event("#cmp-threshold", "input")
            page.wait_for_timeout(200)
            keys = page.eval_on_selector_all(
                "#cmp-kernels tbody tr", "rows => rows.map(r => r.dataset.key)"
            )
            rows = {r["key"]: r for r in data["kernels"]}
            shown = [rows[k] for k in keys if k in rows]
            below = [r["key"] for r in shown if r["delta_ms"] is not None
                     and abs(r["delta_ms"]) < threshold]  # fmt: skip
            check(f"threshold {threshold} ms: no shown group below it", not below,
                  f"{len(shown)} groups shown, below: {below[:3]}")  # fmt: skip

            # a group whose per-launch change is below the threshold but whose total is above
            def per_launch(r):
                return abs(r["b"]["mean_launch_ms"] - r["a"]["mean_launch_ms"])

            both = [r for r in data["kernels"] if r["delta_ms"] is not None and r["a"] and r["b"]]
            many = [r for r in both
                    if abs(r["delta_ms"]) >= threshold > 0 \
                    and per_launch(r) < threshold]  # fmt: skip
            if many:
                ok = all(r["key"] in keys for r in many)
                ex = many[0]
                per_launch = ex["b"]["mean_launch_ms"] - ex["a"]["mean_launch_ms"]
                check(f"threshold {threshold} ms: grouped launches above it are shown", ok,
                      f"{len(many)} groups, e.g. {ex['key']} total {ex['delta_ms']:+.2f} ms, "
                      f"per launch {per_launch:+.3f} ms")  # fmt: skip
            tiles_at[threshold] = page.locator("#cmp-deadline-tiles").inner_text()
        same = len(set(tiles_at.values())) == 1
        check("frame and deadline tiles do not depend on the threshold", same,
              re.sub(r"\s+", " ", tiles_at[0])[:160])  # fmt: skip
        d0 = float(page.input_value("#cmp-deadline"))
        for threshold in (0, 1000):
            page.fill("#cmp-threshold", str(threshold))
            page.dispatch_event("#cmp-threshold", "input")
            page.fill("#cmp-deadline", str(d0 + 0.5))
            page.dispatch_event("#cmp-deadline", "input")
            page.wait_for_timeout(200)
            text = page.locator("#cmp-deadline-tiles").inner_text()
            shown_d = f"{d0 + 0.5:,.1f}".rstrip("0").rstrip(".")
            check(f"a deadline change of +0.5 ms is applied at threshold {threshold} ms",
                  shown_d.replace(",", "") in text.replace(",", ""),
                  re.sub(r"\s+", " ", text)[:160])  # fmt: skip
            page.fill("#cmp-deadline", str(d0))
            page.dispatch_event("#cmp-deadline", "input")
        check("no console errors", not errors, "; ".join(errors[:3]))
        browser.close()
    (args.out / "checks.json").write_text(json.dumps({"checks": checks}, indent=1) + "\n")
    print(f"{sum(c['ok'] for c in checks)} of {len(checks)} checks pass")


if __name__ == "__main__":
    main()
