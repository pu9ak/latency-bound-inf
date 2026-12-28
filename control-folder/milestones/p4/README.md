# P4: Main Results & Ablations (DRAFT)

COMS 6998, due December 7, 2026, 11:59 PM ET. Built from the P3 template (IEEEtran, 10 pt, two columns).
The course page gives P4 no template or page limit of its own. Its general rule says P1–P4 are
two-page reports, excluding references. This draft runs to about 3 pages before the references.

## Build

```sh
uv run python control-folder/milestones/p4/make_tables.py \
    --s2-compare results/2026-12-05-s2-period/command-output/compare.txt   # writes generated/*.tex
cd control-folder/milestones/p4 && latexmk -pdf main.tex
```

Without `--s2-compare`, the measured S2 columns become placeholders.

## Where every number comes from

| Output | Source |
|---|---|
| `generated/macros.tex`, `tab_s4.tex`, `tab_admit.tex` | `results/2026-12-05-s4-partition-size/command-output/partition.txt` (`harness.partition`) |
| CP intervals in `macros.tex` | `command-output/cp_bounds.txt` (`harness/bounds.py` at `ce224a1`, local branch `claude/report-bounds-7cf089`; the command is in the file header) |
| `tab_s2.tex`, predicted columns | `command-output/s2-prediction.md`, a byte-for-byte copy of `control-folder/notes/directions/s2-prediction.md` (main checkout, uncommitted). `make_tables.py` checks its sha256 `481e7942…df3d4` against the hash in the overnight log. |
| `generated/tab_s1.tex`, `tab_s1_model.tex`, S1 macros, `command-output/s1_model.txt` | `results/2026-12-05-s1-neighbour-load/{command-output/partition.txt, requests.csv}` and the S4 fit (post-hoc model comparison) |
| `figures/*.pdf` | copied from `results/2026-12-05-s4-partition-size/figures/` |
| Pilot numbers (4.43 vs 4.54 s, 20 SMs) | P3 Table I (`results/2026-11-19-space-multitenancy-initial`) |

## Markers

- `\todo{…}` (red): a placeholder. The comment beside it gives the command that fills it.
- `\decide{…}` (blue): a narrative choice that a human must make.
