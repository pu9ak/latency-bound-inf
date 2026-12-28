#!/bin/bash
set -euo pipefail
if [ "$(id -u)" -ne 0 ]; then
    echo 'Run this installer with sudo in a local terminal.' >&2
    exit 1
fi
source_dir=$(cd -- "$(dirname -- "$0")" && pwd)
policy_file=$(mktemp /tmp/lbi-profiler-sudoers.XXXXXX)
trap 'rm -f -- "$policy_file"' EXIT
printf '%s\n' 'pulak ALL=(root) NOPASSWD: /usr/local/sbin/lbi-campaign-nsys *' > "$policy_file"
/usr/sbin/visudo -cf "$policy_file"
install -o root -g root -m 0755 "$source_dir/campaign_nsys_root.py" /usr/local/sbin/lbi-campaign-nsys
install -o root -g root -m 0440 "$policy_file" /etc/sudoers.d/lbi-campaign-profiler
echo 'Installed the campaign-only Nsight helper. No driver setting was changed.'
