# Four-experiment campaign

The active collection uses background-observational-20261220-v1. Pulak
explicitly authorized running with unrelated GPU activity present. Read
/home/pulak/Desktop/thor-four-experiments-campaign/BACKGROUND_PROTOCOL.md
for admission rules, sampling, provenance and interpretation limits.

The original isolation protocol and incomplete attempts are archived; see
background-cutover.json. The 94-row schedule and workload settings remain.
A0/P0/B0 now mean no extra campaign peer, with background clients allowed.
Original isolation primary tests are withheld. All observational tables retain
their evidence scope. Memory allocation is not proof of active GPU computation.

The campaign root is /home/pulak/Desktop/thor-four-experiments-campaign.
queue.json contains outcomes, service.json identifies current execution, and
takeover.json tracks persistent supervision. The supervisor restarts transient
failures; infrastructure failures retain their evidence and other executable
rows continue. Functional smoke attempts never enter measured timing tables.
Creating campaign-root STOP requests graceful stop and clock restoration.

The root-owned lbi-campaign-nsys helper permits fixed E4 collector operations.
Nsight runs as root and launches model workers with --run-as=pulak. Prepend
campaign-root profiler-bin to PATH when starting the service. The shim elevates
launch/start/stop and leaves offline export unprivileged. No global driver
restriction was changed. privileged-protocol.json records permission provenance.

E4 background-contexts.json and trace-audit.json report observed background GPU
context residency and overlap where the event stream exists. Device counters
have device-wide scope. Missing context events are gaps, not zero interference.
INTERFERENCE.md records the first verified background-execution example.

Use the existing LeRobot interpreter and PYTHONPATH set to the checkout root:
/data/projects/pulak/envs/lerobot/bin/python -u scripts/campaign_service.py
The service has a six-hour limit and independent cleanup recovery. The takeover
supervisor has an eight-hour supervision limit. Single-service locks prevent
concurrent execution against one queue.

Run scripts/campaign_analyse.py --root CAMPAIGN_ROOT after collection to rebuild
requests, dispatches, tail summaries, descriptive contrasts and figures.
scripts/campaign_background_report.py --root CAMPAIGN_ROOT refreshes background
presence summaries independently. Timing and profiling remain separate.

The active source hashes and full source archive are in implementation.json
and source-background-v1/. Do not edit frozen measurement code during a run.
