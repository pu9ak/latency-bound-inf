#!/usr/bin/env bash
# Apply equal priority and CPU placement to the launched process and its children.
set -eu
case "${1:-}" in
    harness) cores=0-1 ;;
    model) cores=2-3 ;;
    cpu) cores=4-11 ;;
    *) echo "usage: $0 {harness|model|cpu} command [args...]" >&2; exit 2 ;;
esac
shift
exec taskset -c "$cores" chrt --other 0 "$@"
