#!/bin/bash
# Sourced by the launch_*.sh scripts: sets the environment (env/env.sh) and defines run_jobs.
#
# run_jobs N   runs the jobs read from stdin, N at a time, in the current folder. One job per line:
#                  <log name> | <shell command>
#              Output goes to logs/<log name>.log; empty lines and lines starting with # are skipped.
# DRY_RUN=1    only prints the jobs.
# MEMORY_MAX   if set (e.g. MEMORY_MAX=30G), every job runs under systemd-run with this memory cap.
SIM="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$SIM/../env/env.sh"
export MEMORY_MAX
[ -n "$DRY_RUN" ] || mkdir -p logs
run_jobs() {
    if [ -n "$DRY_RUN" ]; then grep -v '^\s*\(#\|$\)'; return; fi
    xargs -P "${1:-4}" -d '\n' -I{} bash -c '
        line="$1"; [ -z "${line// }" ] && exit 0; case "$line" in \#*) exit 0;; esac
        name="${line%% | *}"; cmd="${line#* | }"
        if [ -n "$MEMORY_MAX" ]; then
            systemd-run --user --scope -q -p MemoryMax="$MEMORY_MAX" -p MemorySwapMax=0 bash -c "$cmd" > "logs/$name.log" 2>&1
        else
            bash -c "$cmd" > "logs/$name.log" 2>&1
        fi
        rc=$?; echo "$(date +%T) exit=$rc $name"' _ {}
}
