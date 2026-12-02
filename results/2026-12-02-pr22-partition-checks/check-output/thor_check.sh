#!/bin/bash
# PR 22 checks on the Thor, at the commit in ./COMMIT. Writes everything under $R.
cd "$(dirname "$0")" || exit 1
export PATH=$HOME/.local/bin:$PATH
R=/data/projects/rohan/runs/pr22-checks-$(cat COMMIT)
O=$R/check-output
mkdir -p "$O"
C=results/2026-11-30-preflight-and-partition-checks/check-configs/pr-checks.toml

{
  date -Is
  echo "boot: $(uptime -s)"
  nvpmodel -q | head -1
  echo "gpu_pg_mask: $(cat /sys/module/nv_gpu_static_pg/parameters/gpu_pg_mask_param)"
  grep -o "gpu_pg_mask_param=[0-9]*" /opt/nvidia/l4t-gpusetup/gpu_pg_mask | sed "s/^/next boot: /"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv
  echo "gpu load: $(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader)"
  echo "code: $(cat COMMIT)"
} > "$O/device-state.txt" 2>&1

run() {
  name=$1; shift
  { echo "\$ uv run python -m harness.controller $*"; uv run python -m harness.controller "$@" 2>&1; echo "exit=$?"; } > "$O/$name.txt"
}
run check-all-cells configs/space_multitenancy.toml --check
run check-7sm-config-error "$C" --cells chk-bad-7sm s4-n1-6sm --check
run check-20sm-too-big "$C" --cells s4-n1-20sm --check
run check-s4-fit "$C" --cells s4-n1-10sm s4-n1-6sm s4-n1-4sm --check

uv run python - > "$O/partition-6sm.txt" 2>&1 <<'EOF'
import json, tempfile
from pathlib import Path
from harness.mps import Mps, mps_processes
print("mps processes before:", repr(mps_processes()))
d = Path(tempfile.mkdtemp(prefix="p22-", dir="/tmp"))
with Mps("mps-partitioned", 1, d, (6,)) as m:
    desc = m.describe()
    print("mps processes during:", repr(mps_processes()))
print("mps processes after quit:", repr(mps_processes()))
print(json.dumps({k: v for k, v in desc.items() if k != "lspart"}, indent=1))
print(desc["lspart"])
EOF

# A real run of a cell that does not fit: a skipped manifest, no GPU work.
sed "s#^runs_dir = .*#runs_dir = \"$R\"#" configs/space_multitenancy.toml > "$O/run-config.toml"
run run-20sm-skipped "$O/run-config.toml" --cells s4-n1-20sm

for f in "$O"/*.txt; do echo "== $(basename "$f"): $(tail -1 "$f")"; done
ls -d "$R"/s4-*
