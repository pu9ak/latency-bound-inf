# Phase 4 functional validation on Thor

Real GPU inference completed through both current workload adapters. The robot baseline and the fault-injection run both agree with an independent offline command-delivery oracle. These are functional results only. Exclusive GPU and CPU conditions were not established, so the runs are excluded from performance estimates.

| Check | Observation | Evidence |
| --- | --- | --- |
| Current timing and replay regression subset | 59 tests passed | [Test output](regression.txt) |
| Real SmolVLA baseline | Five valid chunks of 50 actions. All 150 control ticks have commands. No request errors | [Manifest](robot/smolvla-so100-0-20261219-035436/manifest.json), [requests](robot/smolvla-so100-0-20261219-035436/records.jsonl) |
| Delayed and invalid real-policy replies | The delayed first refill expired. The next refill contained non-finite actions. Both were rejected. Later valid chunks restored command delivery. The consumer recorded 52 empty ticks | [Injection script](inject_robot.py), [manifest](robot-injected/smolvla-so100-0-20261219-035626/manifest.json), [requests](robot-injected/smolvla-so100-0-20261219-035626/records.jsonl) |
| Independent reconstruction | Every one of 300 robot dispatch ticks matches the usable prediction horizon and recorded installation time | [Audit code](audit.py), [results](audit.json) |
| Real satellite path | Four requests returned valid keep/drop labels through the current HTTP adapter | [Manifest](satellite/satellite-functional-20261219-035528/manifest.json), [requests](satellite/satellite-functional-20261219-035528/records.jsonl) |

![Command availability during real-policy functional checks](action-delivery.png)

The diagram shows action availability by scheduled tick. It does not establish an isolated inference latency or stall rate. The injection requested a 1.8 s asynchronous wait after the first refill response, then replaced the next real response's actions with NaNs. That wait is a requested delay, without a calibrated accuracy claim. No invalid or expired prediction supplied a command in the reconstructed history.

The tested source was clean commit e2a37d4e3b7a13e130a6e0c80e200b44a5937475. The current controller's functional mode marks every run performance_eligible=false and preserves configuration, device snapshot, process samples, raw request records and dispatch history. The controller uses the approved 150-tick SO-100 prefix and three warmup requests. Satellite smoke settings use four frames at a two-second period, a twenty-second cutoff and three warmups, with a dedicated server on port 18294. These settings test functionality and are not the long research campaign.

At the first GPU check another user's Python process was present. A 28-second utilization sample ranged from 0% to 98%. That process later disappeared. No extra GPU memory holders were sampled within the completed controller runs. At the final check a new GPU process was present, and CPU sampling measured another user's Python process executing for 2.99 CPU seconds in a 3.01-second observation window. The initial and final observations do not prove interference with each individual request. They also do not establish a reserved isolated host interval.

[Metadata](metadata.json), [CPU activity](cpu-activity.json), and [final GPU process list](gpu-processes-final.csv) retain the environment evidence. Per-run logs retain functional details. The current run supersedes the earlier attempts that timed out for the purpose of demonstrating real-model integration. It does not resolve the cause of those timeouts.

Phase 4 still needs calibrated empirical delay recovery, isolated logging and telemetry comparisons, repeated identical and representative inputs, tail-request attribution, and controlled contention. The planned 1,000 requests per condition still require a dependence-aware precision assessment. The shared-host functional data cannot satisfy those performance checks.

Reproduce from the repository root with the documented dataset dependencies on PYTHONPATH and a fresh runs directory.

```bash
/data/projects/pulak/envs/lerobot/bin/python -m harness.controller configs/stack_b_replay.toml --functional --runs-dir /tmp/robot-functional-new
.venv/bin/python -m harness.controller /home/pulak/Desktop/phase4-20261219/satellite.toml --functional --runs-dir /tmp/satellite-functional-new
/data/projects/pulak/envs/lerobot/bin/python /home/pulak/Desktop/phase4-20261219/inject_robot.py
python3 /home/pulak/Desktop/phase4-20261219/audit.py
```

The injection script uses a fixed output directory beside itself. Choose a fresh directory before repeating it. The audit checks the saved completed runs. Raw paths and settings are retained in the manifests.
