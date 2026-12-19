# Issue review todo

The user makes each closure decision. Review one issue at a time. Keep the current acceptance criteria. Record evidence and the smallest remaining check before requesting a decision.

| Issue | User decision | Remaining work | Evidence |
| --- | --- | --- | --- |
| [#4 — Latency attribution port](https://github.com/pu9ak/latency-bound-inf/issues/4) | Keep open until the SmolVLA idle-gap slowdown is investigated | Compare periodic and back-to-back SmolVLA inference with matched inputs and settings. Capture GPU clocks at submission and during service. Record whether clocks explain the difference or whether another cause remains. | [Port verification](results/2026-12-18-attribution-verification/README.md). Historical SmolVLA records lack clock measurements. |
| [#7 — Time outside the inference engine](https://github.com/pu9ak/latency-bound-inf/issues/7) | Keep open. User confirmed the remaining checks | Reconcile client, transport, server parsing, image processing and response costs. Verify vision-encoder accounting. Repeat with accepted isolated conditions and preserve the unexplained remainder. Reconcile any proposed primary-metric boundary with the current request path. | Existing issue comments contain diagnostic profiles and format comparisons. Shared-host results do not establish isolated performance. |

| [#8 — Logging and measurement overhead](https://github.com/pu9ak/latency-bound-inf/issues/8) | Awaiting user review | Run paired source-off/source-on checks for each sampler and profiler under isolated and controlled-load conditions. Compare feeder delay, frame time, misses and repeat variation. Record approved rates and source settings in DESIGN.md. | Logging is buffered and process polling no longer blocks the consumer. Regression tests verify the dependency change. Isolated overhead remains unverified. |

After the user decides #8, review #9 and #15, then the remaining implementation and experiment issues. Do not close a roadmap merely because one milestone is complete.
