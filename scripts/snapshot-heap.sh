#!/usr/bin/env bash
# Takes an hourly heap snapshot of a running rsi-train process via its
# net/http/pprof endpoint, so memory growth can be tracked over days
# without needing Claude Code (or anything else) running to trigger it.
# Meant to be driven by cron, not by hand:
#
#   crontab -l   # confirm the installed line
#   0 * * * * /home/reallyoldfogie/src/github.com/reallyoldfogie/mc-rsi-trainer/scripts/snapshot-heap.sh
#
# If rsi-train isn't up (port closed), this exits 0 quietly rather than
# spamming cron's mail/log with failures every hour.
#
#   HEAP_SNAPSHOT_PORT     pprof port (default 9401)
#   HEAP_SNAPSHOT_DIR      where snapshots+summary.csv land
#                          (default <repo>/runs/heap-snapshots)
#   HEAP_SNAPSHOT_KEEP_DAYS how long to keep .pb.gz snapshots (default 14)

set -u

PORT="${HEAP_SNAPSHOT_PORT:-9401}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${HEAP_SNAPSHOT_DIR:-$REPO_DIR/runs/heap-snapshots}"
KEEP_DAYS="${HEAP_SNAPSHOT_KEEP_DAYS:-14}"
SUMMARY_CSV="$OUT_DIR/summary.csv"
LOG_FILE="$OUT_DIR/snapshot.log"

mkdir -p "$OUT_DIR"

ts_file="$(date -u +%Y%m%dT%H%M%SZ)"
ts_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

log() { echo "[$ts_iso] $*" >>"$LOG_FILE"; }

debug_out="$(curl -s --max-time 10 "http://127.0.0.1:${PORT}/debug/pprof/heap?debug=1")"
if [ -z "$debug_out" ]; then
    log "skip: nothing listening on :${PORT} (trainer not running?)"
    exit 0
fi

snapshot_path="$OUT_DIR/heap-${ts_file}.pb.gz"
if ! curl -s --max-time 30 -o "$snapshot_path" "http://127.0.0.1:${PORT}/debug/pprof/heap"; then
    log "error: failed to fetch binary heap profile"
    rm -f "$snapshot_path"
    exit 1
fi

field() {
    printf '%s\n' "$debug_out" | grep -m1 "^# $1 = " | sed -E "s/^# $1 = //"
}

heap_alloc="$(field HeapAlloc)"
heap_inuse="$(field HeapInuse)"
heap_sys="$(field HeapSys)"
heap_released="$(field HeapReleased)"
max_rss="$(field MaxRSS)"
num_gc="$(field NumGC)"

# PID of whatever process is actually holding the port right now, so a
# restart between snapshots (new pid, stats reset) is distinguishable from
# ordinary growth of the same long-lived process.
pid="$(ss -ltnp 2>/dev/null | grep ":${PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)"
[ -z "$pid" ] && pid="$(pgrep -f 'bin/rsi-train' | head -1)"
[ -z "$pid" ] && pid="unknown"

if [ ! -f "$SUMMARY_CSV" ]; then
    echo "timestamp,pid,heap_alloc_bytes,heap_inuse_bytes,heap_sys_bytes,heap_released_bytes,max_rss_bytes,num_gc,snapshot_file" >"$SUMMARY_CSV"
fi

prev_pid="$(tail -n1 "$SUMMARY_CSV" | cut -d, -f2)"
if [ -n "$prev_pid" ] && [ "$prev_pid" != "pid" ] && [ "$prev_pid" != "$pid" ]; then
    log "restart detected: pid changed ${prev_pid} -> ${pid}"
fi

echo "${ts_iso},${pid},${heap_alloc},${heap_inuse},${heap_sys},${heap_released},${max_rss},${num_gc},$(basename "$snapshot_path")" >>"$SUMMARY_CSV"

log "ok: pid=${pid} alloc=${heap_alloc} inuse=${heap_inuse} sys=${heap_sys} max_rss=${max_rss} -> $(basename "$snapshot_path")"

# Prune old binary snapshots so disk doesn't grow forever; summary.csv (one
# line per hour, kept indefinitely) is what the long-term trend comes from.
find "$OUT_DIR" -maxdepth 1 -name 'heap-*.pb.gz' -mtime "+${KEEP_DAYS}" -delete
