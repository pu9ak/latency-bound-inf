"""#19 check: L2 bytes from Nsight Compute against bytes estimated from the kernels' shapes.

    uv run python visualizer/scripts/ncu_bytes_check.py <ncu_memory.py CSV>

Uses the "cold" repeats (caches flushed: every byte the kernel touches crosses L2 once).
Shapes come from the GGUF files (gguf-py, 2026-12-19): language model hidden 2560, FFN 10240,
weights Q4_0 (18 bytes per 32 weights); vision encoder 4096 patches (896 / 14 squared), width
1152, FFN 4304, activations f32.

On 2026-12-19 four groups matched within 0.1-0.6%. mul_mat_vec_q moved 5% more through L2
than its weight matrix, but its L2 misses (DRAM side) were 14.82 MB against 14.75 MB: the
extra L2 traffic is hits, most likely blocks re-reading the shared input vector.
"""

import csv
import sys
from collections import defaultdict

Q4_0 = 18 / 32  # bytes per weight
F32 = 4
ESTIMATES = {  # group: (what it moves, bytes)
    "mul_mat_vec_q|5120|128": ("reads one Q4_0 FFN weight matrix 10240 x 2560 (one token)",
                               10240 * 2560 * Q4_0),
    "norm_f32|4096|1024": ("reads and writes 4096 x 1152 f32", 2 * 4096 * 1152 * F32),
    "k_bin_bcast|20480|128": ("reads and writes 4096 x 1152 f32 (plus a 1152 vector)",
                              2 * 4096 * 1152 * F32),
    "unary_op_kernel|68864|256": ("reads and writes 4096 x 4304 f32 (GELU)", 2 * 4096 * 4304 * F32),
    "k_bin_bcast|69632|128": ("reads and writes 4096 x 4304 f32 (plus a 4304 vector)",
                              2 * 4096 * 4304 * F32),
}  # fmt: skip


def miss_formula(rows: list[dict]) -> None:
    """Where both are recorded: L2-miss counter against sectors x (1 - hit rate), the
    estimate used for repeats without the counter (visualizer/ncu.py)."""
    print("\nL2 misses: counter against sectors x (1 - hit rate)")
    print(f"{'repeat':34} {'group':28} {'counter':>10} {'estimate':>10} {'diff':>7}")
    for r in rows:
        if not (r["l2_miss_sectors"] and r["l2_sectors"] and r["l2_hit_pct"]):
            continue
        counter = float(r["l2_miss_sectors"])
        est = float(r["l2_sectors"]) * (1 - float(r["l2_hit_pct"]) / 100)
        print(f"{r['repeat'][:34]:34} {r['group'][:28]:28} {counter:10.0f} {est:10.0f} "
              f"{100 * (est - counter) / counter:+6.2f}%")  # fmt: skip


def main() -> None:
    every = list(csv.DictReader(open(sys.argv[1])))
    rows = [r for r in every if r["mode"] == "cold"]
    got = defaultdict(list)
    for r in rows:
        if r["group"] in ESTIMATES and r["l2_sectors"]:
            got[r["group"]].append(float(r["l2_sectors"]) * 32)
    print(f"{'group':28} {'estimate MB':>11} {'ncu L2 MB':>18} {'diff':>7}  what")
    for group, (what, est) in ESTIMATES.items():
        vals = got.get(group, [])
        if not vals:
            print(f"{group:28} {est / 1e6:11.2f} {'no cold repeat':>18}")
            continue
        shown = ", ".join(f"{v / 1e6:.2f}" for v in vals)
        diff = 100 * (sum(vals) / len(vals) - est) / est
        print(f"{group:28} {est / 1e6:11.2f} {shown:>18} {diff:+6.1f}%  {what}")
    miss_formula(every)


if __name__ == "__main__":
    main()
