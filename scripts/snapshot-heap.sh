#!/usr/bin/env bash
# Takes a periodic heap snapshot of a running rsi-train process via its
# net/http/pprof endpoint, so memory growth can be tracked over days
# without needing Claude Code (or anything else) running to trigger it.
# Meant to be driven by cron, not by hand:
#
#   crontab -l   # confirm the installed line
#   */10 * * * * /home/reallyoldfogie/src/github.com/reallyoldfogie/mc-rsi-trainer/scripts/snapshot-heap.sh
#
# If rsi-train isn't up (port closed), this exits 0 quietly rather than
# spamming cron's mail/log with failures every run.
#
# Deliberately makes exactly one HTTP request per snapshot (the binary
# /debug/pprof/heap profile, not the legacy ?debug=1 text dump): fetching
# scalar stats and the profile as two separate requests let them drift
# apart during fast-moving spikes, since each is its own point-in-time
# snapshot. Everything in summary.csv below is instead derived either from
# that one fetched file (via `go tool pprof`, run locally against the
# already-downloaded bytes — free of network timing) or from /proc for the
# pid found holding the port (also a local, essentially-instantaneous read).
#
#   HEAP_SNAPSHOT_PORT      pprof port (default 9401)
#   HEAP_SNAPSHOT_DIR       where snapshots+summary.csv land
#                           (default <repo>/runs/heap-snapshots)
#   HEAP_SNAPSHOT_KEEP_DAYS how long to keep .pb.gz snapshots (default 2)

set -u

# cron runs with a minimal PATH that won't include this host's Go
# toolchain, which `go tool pprof` below needs. Add known install
# locations (newest sdk wins) before anything tries to invoke `go`.
for go_bin_dir in $(ls -d "$HOME"/sdk/go*/bin 2>/dev/null | sort -V) "$HOME/go/bin" /usr/local/go/bin; do
    [ -x "$go_bin_dir/go" ] && PATH="$go_bin_dir:$PATH"
done
export PATH

PORT="${HEAP_SNAPSHOT_PORT:-9401}"
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${HEAP_SNAPSHOT_DIR:-$REPO_DIR/runs/heap-snapshots}"
KEEP_DAYS="${HEAP_SNAPSHOT_KEEP_DAYS:-2}"
SUMMARY_CSV="$OUT_DIR/summary.csv"
LOG_FILE="$OUT_DIR/snapshot.log"
TOP_N=10

mkdir -p "$OUT_DIR"

ts_file="$(date -u +%Y%m%dT%H%M%SZ)"
ts_iso="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

log() { echo "[$ts_iso] $*" >>"$LOG_FILE"; }

# pid of whatever's actually holding the port, so a restart (new pid, stats
# reset) is distinguishable from growth of the same long-lived process.
pid="$(ss -ltnp 2>/dev/null | grep ":${PORT} " | grep -oP 'pid=\K[0-9]+' | head -1)"
[ -z "$pid" ] && pid="$(pgrep -x rsi-train | head -1)"

if [ -z "$pid" ]; then
    log "skip: nothing listening on :${PORT} (trainer not running?)"
    exit 0
fi

snapshot_path="$OUT_DIR/heap-${ts_file}.pb.gz"
if ! curl -s --max-time 30 -o "$snapshot_path" "http://127.0.0.1:${PORT}/debug/pprof/heap"; then
    log "error: failed to fetch heap profile"
    rm -f "$snapshot_path"
    exit 1
fi
if [ ! -s "$snapshot_path" ]; then
    log "error: heap profile fetch returned empty body"
    rm -f "$snapshot_path"
    exit 1
fi

# Peak/current RSS for this pid, read locally (no network round trip, so no
# skew against the profile fetch above beyond normal process scheduling
# jitter).
rss_bytes=""
peak_rss_bytes=""
if [ -r "/proc/${pid}/status" ]; then
    rss_kb="$(grep -m1 '^VmRSS:' "/proc/${pid}/status" | grep -oP '[0-9]+')"
    hwm_kb="$(grep -m1 '^VmHWM:' "/proc/${pid}/status" | grep -oP '[0-9]+')"
    [ -n "$rss_kb" ] && rss_bytes=$((rss_kb * 1024))
    [ -n "$hwm_kb" ] && peak_rss_bytes=$((hwm_kb * 1024))
fi

heap_inuse_bytes=""
heap_inuse_objects=""
top_n=""
if ! command -v go >/dev/null 2>&1; then
    log "error: 'go' not found on PATH (${PATH}) — heap_inuse/top${TOP_N} columns left blank for this row"
else
    space_err="$(mktemp)"
    objects_err="$(mktemp)"
    space_out="$(go tool pprof -top -inuse_space -unit=B -nodecount="$TOP_N" "$snapshot_path" 2>"$space_err")"
    objects_out="$(go tool pprof -top -inuse_objects -nodecount=0 "$snapshot_path" 2>"$objects_err")"
    if [ -s "$space_err" ]; then
        log "pprof stderr (inuse_space): $(tr '\n' ' ' <"$space_err")"
    fi
    if [ -s "$objects_err" ]; then
        log "pprof stderr (inuse_objects): $(tr '\n' ' ' <"$objects_err")"
    fi
    rm -f "$space_err" "$objects_err"

    heap_inuse_bytes="$(printf '%s\n' "$space_out" | grep -oP 'of \K[0-9]+(?=B total)' | head -1)"
    heap_inuse_objects="$(printf '%s\n' "$objects_out" | grep -oP 'of \K[0-9]+(?= total)' | head -1)"

    # Top-N flat inuse_space call sites, packed into one CSV field as
    # "func1=bytes1||func2=bytes2||...", most-to-least (pprof -top is
    # already sorted that way). Function names can embed ';' or '='
    # (observed in this codebase's generic instantiations), so those are
    # scrubbed first to keep the field unambiguous to split later.
    top_n="$(printf '%s\n' "$space_out" \
        | sed -n '/^ *flat *flat% *sum% *cum *cum%/,$p' | tail -n +2 \
        | awk '{
            flat = $1; sub(/B$/, "", flat);
            name = "";
            for (i = 6; i <= NF; i++) { name = name (name == "" ? "" : " ") $i }
            gsub(/;/, " ", name); gsub(/=/, ":", name);
            printf "%s=%s||", name, flat
        }')"
    top_n="${top_n%||}"
    if [ -z "$heap_inuse_bytes" ]; then
        log "error: couldn't parse heap_inuse total from pprof output (go=$(command -v go))"
    fi
fi

if [ ! -f "$SUMMARY_CSV" ]; then
    echo "timestamp,pid,rss_bytes,peak_rss_bytes,heap_inuse_bytes,heap_inuse_objects,top${TOP_N}_inuse_space,snapshot_file" >"$SUMMARY_CSV"
fi

prev_pid="$(tail -n1 "$SUMMARY_CSV" | cut -d, -f2)"
if [ -n "$prev_pid" ] && [ "$prev_pid" != "pid" ] && [ "$prev_pid" != "$pid" ]; then
    log "restart detected: pid changed ${prev_pid} -> ${pid}"
fi

echo "${ts_iso},${pid},${rss_bytes},${peak_rss_bytes},${heap_inuse_bytes},${heap_inuse_objects},${top_n},$(basename "$snapshot_path")" >>"$SUMMARY_CSV"

log "ok: pid=${pid} rss=${rss_bytes} peak_rss=${peak_rss_bytes} heap_inuse=${heap_inuse_bytes} -> $(basename "$snapshot_path")"

# Prune old binary snapshots so disk doesn't grow forever; summary.csv (one
# row per run, kept indefinitely) is what the long-term trend comes from.
find "$OUT_DIR" -maxdepth 1 -name 'heap-*.pb.gz' -mtime "+${KEEP_DAYS}" -delete
