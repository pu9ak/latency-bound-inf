# Interim source-control engineering pilot

Sixteen complete matched blocks cover both stacks with and without a compute co-runner. Each block tests six monitor settings. This gives four independent starts and40 measured predictions per setting/workload/load,960 measured predictions total, and13200 robot dispatch ticks. Robot predictions include four priming predictions and36 scored refills per setting/load. Failed and interrupted blocks remain outside this summary and are preserved on Thor.

![CPU pilot](cpu-pilot.png)

| Satellite condition | Optional monitors off: CPU p99 | Device10ms: CPU p99 | Difference of observed p99 values |
| --- | ---: | ---: | ---: |
| No added GPU load | 4.576ms | 36.943ms | +32.366ms |
| Compute co-runner | 5.509ms | 74.628ms | +69.119ms |

Device sampling increases charged Python process CPU in every one of the four starts in both satellite conditions. Sampling continues while inference runs; the longer loaded request accumulates more sampling CPU. These are not equivalent additions to elapsed request latency. Robot process CPU includes policy execution. External helper costs must be measured separately. No significance, equivalence, population-p99 bound or universal sampler approval is claimed. The original twenty-comparison confirmatory tests remain unmade.

## Decision and queued follow-up

The user approved replacing the uncollected remainder with focused engineering validation: device sampling off,10ms and100ms. Six new independent starts per workload/load use all six possible arm orders once. That is24 matched blocks and72 cells, rather than the old40-block,240-cell matrix. Models, inputs, deadlines, warmups, co-runner settings and fixed references remain unchanged. This is a new engineering experiment informed by the pilot, not retrospective confirmation of its findings.

The queue is `/home/pulak/Desktop/issue8-source-controls-20261220/focused-sampler/queue.json`. The protocol and all72 configurations are archived here and parse successfully. It is queued, not already measured. Collection needs a fresh guarded GPU window. The original six-source analyser must not be used unchanged for the three-arm study.

Report CPU by process, request latency, release-to-usable latency, feeder delays, complete outcomes and robot ticks. Assess sample gaps, missing fields and measurement-window coverage. Clock freshness can be checked against the existing100ms reference. This cannot establish sub100ms transient fidelity. Energy consistency across runs is not energy calibration. Preserve every independent start and do not stop because an observed effect looks favorable.

## Data and reproduction

`summary.json` gives every setting and the range of per-start CPU p99 differences. `requests.csv` contains960 request-level measurements. `raw/` contains the16 complete source-worker reports, including CPU counters and policy calls. `cells/` retains the original manifests and request records. `archive-index.json` records source paths and report hashes. High-rate device streams and full reference logs remain at the original Thor paths in those manifests; this compact pilot archive does not duplicate them.

`reproduce_and_prepare.py` records the exact extraction and one-time queue preparation. Its creation step deliberately refuses to overwrite an existing queue. `plot.py` rebuilds the figure from summary.json without a GPU. The focused protocol is in focused-protocol.json. No issue is closed; more results will be added after the focused experiment.
