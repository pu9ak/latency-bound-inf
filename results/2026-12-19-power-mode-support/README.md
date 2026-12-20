# Power transitions and workload energy: software milestone

The harness now supports named nvpmodel profiles. This is software validation,
not a measured two-mode performance result. The GPU was not used by these tests.

The controller verifies the requested name and ID before starting the engine.
It records the original mode, active mode, command outputs and restoration state.
It attempts restoration after success, model failure, interruption and partial
application failure. A restoration failure remains visible and does not hide
the original interruption. The command declines reboot requests. It never
changes sudo policy or starts a reboot.

The current-mode path makes no privileged change. Named profiles require an
existing noninteractive permission for the exact nvpmodel command. That
permission is unavailable in this session. No physical mode change was made.
The active mode is [120W, ID 1](active-mode.txt). The repository's DESIGN.md
also reserves selection of the lower profile for a human. The available lower
profiles change CPU availability and GPU power gating as well as frequency;
they cannot be treated as a change to the power limit alone.

Whole-workload energy now uses the first scheduled release through measurement
return. It includes idle gaps and failed work, and excludes setup and warmup.
The report gives emitted input count, answer count, elapsed time, mean power,
total energy, and energy per answer for each available rail. Trapezoidal
integration uses measured timestamps and interpolates window boundaries.
Missing coverage and invalid samples produce an explicit unavailable result.
Zero answers produce unavailable energy per answer, rather than zero energy.
The GPU and board rails are reported separately and must not be added together.

## Verification

[Full harness output](harness-tests.txt): **359 tests passed in 49.13 seconds**.
Tests cover successful restoration, failed application, incorrect active mode,
model failure, interruption, failed restoration, controller manifest persistence,
irregular sample spacing, missing coverage and zero answers. Hardware state
changes are simulated in these tests; physical restoration is not established.

```bash
.venv/bin/python -m pytest harness/tests -q
.venv/bin/ruff check harness/power.py harness/tests/test_power.py harness/config.py harness/controller.py harness/analysis.py harness/tests/test_config.py
```

## Remaining evidence for issue 10

The physical comparison requires an approved lower profile and existing
noninteractive permission for its application and restoration to ID 1. It must
also establish that the selected transition does not require a reboot. Record
the actual frequency limits, online CPU cores and GPU topology before and after
each transition. Compare matched inputs at two modes across independent starts.
Report power, energy, latency, misses and all input/answer counts together.
Verify physical restoration after success, failure and interruption.
