# Issue15: feeder decision review

**Recommendation: retain the current feeder for the measured workload.** The preserved monitor pilot shows timing variation, but no observed starvation or deadline miss that warrants a feeder rewrite. This is an engineering recommendation, not a hard real-time guarantee.

![Arrival and dispatch lateness](lateness.png)

## Independent checks

The archived16-block pilot contains960 measured predictions, of which912 have deadlines and48 are robot priming predictions without deadlines. All912 scored predictions meet their nominal deadlines. All13200 robot dispatch ticks are independently reconstructed from response availability, source tick, action horizon and nominal cutoff. Source-selection mismatches:0. Empty ticks:0. No failed attempt was added to this audit.

All24 workload/load/monitor groups remain in summary.json. The chart only shows optional monitors off, to keep arrival lateness distinct from action-dispatch lateness. Each plotted condition has four model starts. Satellite arrival p99 is1.079ms without added load and1.081ms with compute load. Robot arrival p99 is1.044ms and0.942ms. Robot dispatch p99 is1.885ms and4.434ms, respectively; maxima are4.449ms and8.465ms.

Moving all scored cutoffs2ms earlier or later changes no outcome in this pilot. That sensitivity check does not change the actual deadlines. The2ms timing target remains soft. A4.434ms observed dispatch p99 is visible evidence of wake-up variation even though no refill deadline was missed.

## Scope and remaining uncertainty

Satellite pilot timing uses the existing diagnostic period and deadline of5seconds. This does not replace the representative20second satellite cadence. Robot replay consumes at30Hz, predicts50-action chunks and refills at25 remaining. Priming stays separate. The independent reconstruction tests nominal dispatch availability, not physical robot actuation or task quality.

No-added-load is not proof that the whole host was idle. Comparisons remain limited to their recorded monitor settings, compute load, host conditions and sample counts. These observations do not isolate a causal effect of a particular monitor, establish population p99 precision or guarantee behavior near an unseen deadline. The absence of misses prevents attributing any observed miss to the feeder because none occurred. Causes of wake-up variation remain unresolved.

No feeder implementation changed, so a before/after comparison is not applicable. The current sampler results remain for Pulak's decision; no sampler experiment is restarted. The earlier8250-tick background-observational audit remains a separate dataset rather than being pooled with this pilot.

## Reproduce

From the repository root:

```bash
.venv/bin/python results/2026-12-22-feeder-review/audit_pilot.py
.venv/bin/python results/2026-12-22-feeder-review/plot.py
```

The audit reads the already committed original manifests and records under results/2026-12-22-source-controls-pilot/. It requires no GPU and does not modify that archive. summary.json gives every condition, worst arrivals, counts and cutoff sensitivity. No issue is closed.
