# COMS 6998 final paper (due 2026-12-20, 11:59 PM ET; moved from Dec 18 on CourseWorks)

Course template: IEEEtran conference, 10 pt, two columns, US Letter. 8 to 10 pages excluding
references and the Artifact Appendix (at most 2 pages). Written as a study: what sets the median
(the SM share), what slows a fixed share (memory traffic, clocks), what did not, and why that
points to memory isolation in the OS. Structure and figure style follow the Fence submission.

## Build

```bash
P=/home/pulak/Desktop/latency-bound-inf/control-folder/milestones/final; cd $P
nice -n 19 python3 -I figures/e4_split.py     # E4 traces -> generated/e4_*.csv (rerun when more rounds finish)
/home/pulak/Desktop/latency-bound-inf/.venv/bin/python -I figures/make_figures.py > generated/make_figures.log
/home/pulak/Desktop/latency-bound-inf/.venv/bin/python -I figures/fig1_options.py   # Fig. 1
tectonic final.tex                             # or upload the folder to Overleaf
```

## Where each figure comes from

| Figure | Function in `figures/make_figures.py` | Data |
|---|---|---|
| 1 takeaway | `figures/fig1_options.py` (`CHOICE` = 1, 2 or 3) | schematic, no data |
| 2 ledger | `fig_ledger` | matched runs `data/matched_runs_requests.csv` and SmolVLA sharing runs `data/smolvla_sharing_requests.csv` (both frozen 2026-12-20); single runs `results/2026-12-19-memory-e5-e6-overhead/command-output/`; idle-gap `request-metrics.csv` |
| 3 harness | `fig_method` | diagram |
| 4 capacity | `fig_capacity` | `results/2026-12-05-s4-partition-size`, `results/2026-12-10-build-ab-20sm` |
| 5 GPU ownership | `fig_frameglass` | Frameglass bundles in `2026-12-17-frameglass-gpu-sharing/captures` |
| 6 breakdown | `fig_breakdown` | bundle `20261219-002803-fg-6sm-idle-pinned`, frame 2 |
| 7 CPU traffic | `fig_cpumem` | matched runs, `generated/e4_kernels.csv` (three traced rounds), `e6-slowdown-vs-stalls.txt` |
| 8 pilot | `fig_pilot` | `cpu-check/pilot/episodes.csv` |
| 9 build, clocks, L2 | `fig_ablations` | build A/B, idle gap, lab trial `result.json` |

Numbers from a result README name their folder in a `%` comment in `final.tex`.

The rebuild is not standalone. It needs this repository's `results/` and, for `e4_split.py`, the original traces in
`~/Desktop/Desktop Archive/Thor/thor-four-experiments-campaign/`. Matched-run effects use the planned estimate: the ratio per input,
the median within a start, then the median over starts. `REVIEW.md` is the review these numbers follow.

## Before submitting

- `% CHECK` in the artifact checklist: tile count, setup and run times.
- Submission names: `<TeamID>_report.pdf`, `<TeamID>_code.zip`, `<TeamID>_website.zip`.
