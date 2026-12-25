#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# scanout-retest.sh - one display gate for the nvidia_rs clean-room driver.
#
# What it answers: on this tree, with the driver that is loaded right now, does
# an atomic modeset plus a run of page flips complete on a real connector? The
# oracle and validate_all tests cover RM/UVM controls; they cannot tell whether
# KMS puts pixels out, so this gate is the missing per-tree evidence.
#
# The gate never loads, unloads or rebinds a module, stops no service, kills no
# process and writes no host configuration. It takes over scanout on the chosen
# card for the duration of the flip stage, so run it after whatever owned the
# display was stopped, and expect a blank screen until that owner repaints.
# That stage therefore needs an explicit --modeset; --probe-only never sets a mode.
#
# Before each helper opens the card the gate checks for a kernel oops and for an
# nvidia task stuck in D state, and each helper runs under its own timeout. A
# failed check or a timeout ends the run: nothing is retried (AGENTS.md).
#
# The verdict is deliberately narrow. Flips are confirmed by the driver's
# page-flip events, not by reading the display engine back, so a pass means
# "the driver completed the flips". A connector the driver fabricated because
# no physical output was found is reported as pass-virtual-only: it exercises
# the KMS path but never reaches a display engine. A connector with no EDID and
# no VIRTUAL type is not provably physical either and is reported as
# pass-connector-unknown, which exits nonzero. A commit the driver rejects while
# still delivering the event, which the shipped driver only logs as a
# rate-limited warning, is invisible here; that is a driver bug, not a gate
# result, and this script never claims more than it saw.
#
# Exit codes:
#   0  probe passed with a known connector class, or the flip stage passed
#      with a complete kernel log window
#   1  a verdict failed, the log window could not back a pass, or the connector
#      class was unknown
#   2  usage or host tooling problem
#   3  no card owned by the expected driver
#   4  probe failed (no connected connector with modes)
#   5  the helpers could not be built
#   6  the health check failed or a helper timed out; the card is not opened again

set -uo pipefail
umask 077

PROG=${0##*/}
REPO_DIR=$(cd -P -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
TOOLS_DIR=$REPO_DIR/tools

CARD=""
EXPECT_DRIVER=nvidia_rs
CONNECTOR=""
FRAMES=120
HOLD_MS=5000
PROBE_ONLY=0
MODESET=0
PROBE_TIMEOUT=15
FORCE=0
WORK=""
WORK_DISPLAY=""
WORK_FD=""
WORK_NORMALIZED=""
WORK_EXPLICIT=0
CC=${CC:-cc}

usage() {
  cat <<EOF
usage: $PROG --modeset|--probe-only [options]

  --modeset            take over the display: set a mode, show a test pattern and
                       flip pages; the screen stays blank until its owner repaints
  --card PATH          DRM node to test (default: the card owned by --expect-driver)
  --expect-driver NAME driver the card must belong to (default: $EXPECT_DRIVER)
  --connector NAME     connector to drive, e.g. DP-1 (default: first connected one)
  --frames N           page flips to issue, N > 0 (default: $FRAMES)
  --hold-ms N          keep the test pattern up after the flips (default: $HOLD_MS)
  --probe-only         read-only connector and connector-ID probe, no modeset
  --work DIR           absolute, empty or missing directory for the helpers and
                       logs; must be private and exec-capable, no symlink
                       components, and no group/other-writable ancestor
                       (default: \${XDG_CACHE_HOME:-\$HOME/.cache}/nvdriver/scanout-gate/run.<random>)
  --force              run even when other processes hold the card open
  -h, --help           this text

Verdict lines go to stdout and to <work>/verdict.txt; the helpers, the raw
stage output and the kernel log window stay in <work>. A late signal can leave
an earlier verdict line on stdout, so the exit status and <work>/verdict.txt
are authoritative when the channels disagree.
EOF
}

die() {
  local code=$1
  shift
  printf '%s: %s\n' "$PROG" "$*" >&2
  exit "$code"
}

while [ $# -gt 0 ]; do
  case $1 in
    --card) [ $# -ge 2 ] || die 2 "--card needs a value"; CARD=$2; shift 2 ;;
    --expect-driver) [ $# -ge 2 ] || die 2 "--expect-driver needs a value"; EXPECT_DRIVER=$2; shift 2 ;;
    --connector) [ $# -ge 2 ] || die 2 "--connector needs a value"; CONNECTOR=$2; shift 2 ;;
    --frames) [ $# -ge 2 ] || die 2 "--frames needs a value"; FRAMES=$2; shift 2 ;;
    --hold-ms) [ $# -ge 2 ] || die 2 "--hold-ms needs a value"; HOLD_MS=$2; shift 2 ;;
    --work) [ $# -ge 2 ] || die 2 "--work needs a value"; WORK=$2; WORK_EXPLICIT=1; shift 2 ;;
    --probe-only) PROBE_ONLY=1; shift ;;
    --modeset) MODESET=1; shift ;;
    --force) FORCE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) usage >&2; die 2 "unknown argument: $1" ;;
  esac
done

case $FRAMES in ''|*[!0-9]*) die 2 "--frames must be a number" ;; esac
[ "$FRAMES" -gt 0 ] || die 2 "--frames must be greater than zero"
case $HOLD_MS in ''|*[!0-9]*) die 2 "--hold-ms must be a number" ;; esac
[ $((MODESET + PROBE_ONLY)) -eq 1 ] ||
  die 2 "pass --modeset to take over the display, or --probe-only to only read connectors"

# --- work directory -------------------------------------------------------
#
# The helpers are executed from here, so the directory must be canonical (no
# symlink in the path we exec through), owned by us, not writable by anybody
# else, and on a filesystem that allows execution. tmpfs mounted noexec is a
# real configuration, and a silent failure there looks like a broken build.
#
# The final directory is opened once and every later path goes through that
# descriptor: a parent renamed after validation can no longer redirect a root
# write or a helper execution to another inode.
check_work_path() {
  local dir=$1 create_missing=${2:-0} prefix= comp rest owner mode
  local -a parts=()
  local i last

  case $dir in
    /*) ;;
    *) die 2 "--work must be an absolute path: $dir" ;;
  esac

  # Normalize lexically before choosing the leaf: split on '/', dropping empty
  # and "." components. Reject ".." instead of collapsing it. Without this,
  # --work /tmp/work/. or /tmp/work// makes a sticky writable leaf look like
  # an ancestor and skips the leaf restriction.
  rest=${dir#/}
  while [ -n "$rest" ]; do
    comp=${rest%%/*}
    case $rest in
      */*) rest=${rest#*/} ;;
      *) rest= ;;
    esac
    case $comp in
      ''|.) continue ;;
      ..) die 2 "--work must not contain .. components: $dir" ;;
    esac
    parts+=("$comp")
  done

  last=$(( ${#parts[@]} - 1 ))
  for ((i = 0; i <= last; i++)); do
    comp=${parts[i]}
    prefix=$prefix/$comp
    [ -L "$prefix" ] && die 2 "--work path contains a symlink: $prefix"
    if [ ! -e "$prefix" ]; then
      if [ "$create_missing" -eq 1 ]; then
        mkdir -m 700 -- "$prefix" || die 2 "cannot create $prefix"
      else
        # Only the final component may be missing: creating a deeper path would
        # silently drop the rest and put the verdict in the wrong directory.
        [ "$i" -eq "$last" ] || die 2 "--work parent does not exist: $prefix"
        WORK_NORMALIZED=$prefix
        return 0
      fi
    fi
    [ -d "$prefix" ] || die 2 "$prefix is not a directory"
    # A directory owned by another unprivileged user can be swapped after this
    # check, so only the caller or root may own an ancestor.
    owner=$(stat -c %u -- "$prefix") || die 2 "cannot stat $prefix"
    if [ "$owner" != "$(id -u)" ] && [ "$owner" != 0 ]; then
      die 2 "--work ancestor $prefix is owned by uid $owner, not by $(id -u) or root"
    fi
    mode=$(stat -c %a -- "$prefix") || die 2 "cannot stat $prefix"
    # Sticky world-writable ancestors such as /tmp are allowed: the sticky bit
    # stops other users from renaming entries they do not own. A group/other
    # writable leaf is never allowed: sticky does not stop creation of new
    # entries between the emptiness check and chmod 700.
    if (( (0$mode & 022) != 0 )) &&
       { [ "$i" -eq "$last" ] || (( (0$mode & 01000) == 0 )); }; then
      die 2 "--work ancestor $prefix is writable by group or others (mode $mode)"
    fi
  done
  WORK_NORMALIZED=${prefix:-/}
}

prepare_work_dir() {
  local dir=$1 owner mode base entries

  if [ "$WORK_EXPLICIT" -eq 1 ]; then
    check_work_path "$dir" 0
    dir=$WORK_NORMALIZED
    if [ -e "$dir" ]; then
      [ -d "$dir" ] || die 2 "--work is not a directory: $dir"
      # Owner first: chmod before this check would let a root run change
      # another user's directory even when it then refuses to use it.
      owner=$(stat -c %u -- "$dir") || die 2 "cannot stat $dir"
      [ "$owner" = "$(id -u)" ] ||
        die 2 "$dir is owned by uid $owner, not by $(id -u); refusing to use it"
      entries=$(ls -A -- "$dir") || die 2 "cannot list $dir; refusing to use it"
      [ -z "$entries" ] || die 2 "--work must be empty: $dir"
      chmod 700 -- "$dir" || die 2 "cannot make $dir private"
    else
      mkdir -m 700 -- "$dir" || die 2 "cannot create work directory: $dir"
    fi
  else
    base=${XDG_CACHE_HOME:-$HOME/.cache}/nvdriver/scanout-gate
    # The default cache walks the same ancestor checks as --work, creating
    # missing components one at a time with mode 0700 instead of mkdir -p.
    check_work_path "$base" 1
    dir=$(mktemp -d -- "$base/run.XXXXXX") ||
      die 2 "cannot create a work directory under $base"
  fi

  # Pin the directory first: everything below, including the probe and the
  # helpers, goes through this descriptor and cannot be redirected by renaming
  # the path. Owner and mode are rechecked through the descriptor.
  WORK_DISPLAY=$dir
  exec {WORK_FD}<"$dir" || die 2 "cannot pin work directory: $dir"
  WORK=/proc/self/fd/$WORK_FD
  owner=$(stat -Lc %u -- "$WORK") || die 2 "cannot stat $WORK"
  [ "$owner" = "$(id -u)" ] ||
    die 2 "$WORK_DISPLAY is owned by uid $owner, not by $(id -u); refusing to exec helpers from it"
  mode=$(stat -Lc %a -- "$WORK") || die 2 "cannot stat $WORK"
  if (( 0$mode & 022 )); then
    die 2 "$WORK_DISPLAY is writable by group or others (mode $mode); refusing to exec helpers from it"
  fi
  printf '#!/bin/sh\nexit 0\n' >"$WORK/.exec-probe" || die 2 "cannot write in $WORK_DISPLAY"
  chmod +x -- "$WORK/.exec-probe" || die 2 "cannot chmod in $WORK_DISPLAY"
  "$WORK/.exec-probe" 2>/dev/null || die 2 "$WORK_DISPLAY cannot execute files (noexec mount?)"
  rm -f -- "$WORK/.exec-probe"
  VERDICT_FILE=$WORK/verdict.txt
  : >"$VERDICT_FILE" || die 2 "cannot write $WORK_DISPLAY/verdict.txt"
}

note() {
  printf '%s: %s\n' "$PROG" "$*" >&2
}

VERDICT_PUBLISH_FAILED=0
INTERRUPTED=0

publish_failed() {
  VERDICT_PUBLISH_FAILED=1
  note "cannot append to $VERDICT_FILE"
}

say() {
  printf '%s\n' "$*" | tee -a "$VERDICT_FILE" || publish_failed
}

# Replace the existing terminal VERDICT line in verdict.txt without appending
# another line. The original file is left untouched on failure.
rewrite_terminal_verdict() {
  local replacement=$1 tmp

  tmp=$VERDICT_FILE.tmp.$$
  if awk -v replacement="$replacement" '
    NR > 1 { print prev }
    { prev = $0 }
    END { print replacement }
  ' "$VERDICT_FILE" >"$tmp" 2>/dev/null &&
     mv -f -- "$tmp" "$VERDICT_FILE" 2>/dev/null; then
    return 0
  fi
  rm -f -- "$tmp" 2>/dev/null
  return 1
}

# Publish the single terminal verdict line and exit. If an earlier append
# failed, the terminal line must not claim a pass in an incomplete file: it
# becomes publish-failed (with the failure code when the run would have
# succeeded), while another failure code is preserved. If the file append
# succeeds but the stdout write fails, the existing terminal verdict in
# verdict.txt is replaced with publish-failed instead of leaving a stale pass.
# An interrupt recorded before this point replaces the verdict with interrupted
# and exits 130.
finish() {
  local verdict=$1 code=$2 line written=0

  if [ "$INTERRUPTED" -ne 0 ]; then
    verdict=interrupted
    code=130
  elif [ "$VERDICT_PUBLISH_FAILED" -ne 0 ]; then
    verdict=publish-failed
    [ "$code" -eq 0 ] && code=2
  fi
  line="VERDICT $verdict"
  if printf '%s\n' "$line" >>"$VERDICT_FILE" 2>/dev/null; then
    written=1
  else
    publish_failed
    line="VERDICT publish-failed"
    [ "$code" -eq 0 ] && code=2
  fi
  # A closed stdout reader must make the write fail and reach this branch
  # instead of killing the shell with SIGPIPE before the stored verdict is
  # updated.
  trap '' PIPE
  if ! printf '%s\n' "$line"; then
    note "cannot write the verdict to stdout"
    [ "$code" -eq 0 ] && code=2
    if [ "$written" -eq 1 ] &&
       ! rewrite_terminal_verdict "VERDICT publish-failed"; then
      note "cannot replace the terminal verdict with publish-failed"
    fi
  fi
  exit "$code"
}

# A failed append after the initial create must not leave a zero exit: the
# work-directory verdict.txt is promised to carry the terminal line. A signal
# arriving after that line was written cannot retract stdout, so on a late
# interrupt the terminal verdict in verdict.txt is replaced with interrupted
# and the exit status becomes 130; stdout may still show the earlier line.
# Consumers must treat the exit status and verdict.txt as authoritative when
# the two channels disagree.
finalize_exit() {
  local status=$? last

  if [ "$INTERRUPTED" -ne 0 ] && [ "$status" -ne 130 ]; then
    note "interrupted while publishing the report; treating the run as interrupted"
    if [ -n "${VERDICT_FILE:-}" ] && [ -f "$VERDICT_FILE" ]; then
      last=$(tail -n 1 -- "$VERDICT_FILE" 2>/dev/null)
      case $last in
        VERDICT\ *)
          if ! rewrite_terminal_verdict "VERDICT interrupted"; then
            note "cannot replace the terminal verdict with interrupted"
          fi
          ;;
      esac
    fi
    exit 130
  fi
  if [ "$VERDICT_PUBLISH_FAILED" -ne 0 ] && [ "$status" -eq 0 ]; then
    note "verdict.txt was not written completely; treating the run as failed"
    exit 2
  fi
  exit "$status"
}
trap finalize_exit EXIT

prepare_work_dir "${WORK:-}"

# --- health check ---------------------------------------------------------
#
# AGENTS.md: no open of an NVIDIA node after an oops or while an nvidia task hangs
# in D state. A runtime thread in its idle park is not a hang
# (docs/RUNTIME_KTHREAD_STATES.md).
health_problem() {
  local taint tasks stuck

  taint=$(cat /proc/sys/kernel/tainted 2>/dev/null)
  case $taint in
    ''|*[!0-9]*) echo "cannot read /proc/sys/kernel/tainted"; return 0 ;;
  esac
  if (( (taint & 128) != 0 )); then
    echo "the kernel has oopsed (tainted=$taint)"
    return 0
  fi
  tasks=$(ps -eLo stat,comm,wchan:32 2>/dev/null) && [ -n "$tasks" ] ||
    { echo "cannot list tasks"; return 0; }
  stuck=$(awk '$1 ~ /^D/ && $2 ~ /nv_open_q|nvidia/ &&
    !($2 ~ /^nvidia_rs_rt/ && $3 == "nv_rs_runtime_park_wait") { print $2; exit }' <<<"$tasks") ||
    { echo "cannot check the task states"; return 0; }
  [ -z "$stuck" ] || echo "task $stuck is stuck in D state"
}

require_healthy() {
  local problem

  problem=$(health_problem)
  [ -z "$problem" ] && return 0
  say "HEALTH stop $problem"
  finish "fail-health" 6
}

# --- card selection -------------------------------------------------------

driver_of() {
  local link=/sys/class/drm/${1##*/}/device/driver

  [ -e "$link" ] || return 1
  basename -- "$(readlink -f -- "$link")"
}

resolve_card() {
  local node canonical driver

  # helpers open $CARD, while driver_of() reads /sys/class/drm/<basename>.
  # Canonicalise first: an alias card0 -> card1 would otherwise be checked as
  # card0 and opened as card1, and holders would be matched against the alias.
  if [ -n "$CARD" ]; then
    [ -e "$CARD" ] || die 3 "no such DRM node: $CARD"
    canonical=$(readlink -f -- "$CARD") || die 3 "cannot resolve $CARD"
    [ -e "$canonical" ] || die 3 "no such DRM node: $CARD"
    driver=$(driver_of "$canonical") || die 3 "$canonical is not bound to any driver"
    [ "$driver" = "$EXPECT_DRIVER" ] ||
      die 3 "$canonical is owned by $driver, not by $EXPECT_DRIVER"
    CARD=$canonical
    CARD_DRIVER=$driver
    return 0
  fi
  for node in /dev/dri/card[0-9]*; do
    [ -e "$node" ] || continue
    canonical=$(readlink -f -- "$node") || continue
    [ -e "$canonical" ] || continue
    driver=$(driver_of "$canonical") || continue
    if [ "$driver" = "$EXPECT_DRIVER" ]; then
      CARD=$canonical
      CARD_DRIVER=$driver
      return 0
    fi
  done
  die 3 "no DRM card owned by $EXPECT_DRIVER (module not loaded, or it registered none)"
}

resolve_card

# --- DRM clients ----------------------------------------------------------
#
# Taking the card while a display server holds it means the flips land on a
# CRTC that another client is configuring, and the run says nothing about this
# driver. Any open file descriptor counts, including one kept after the client
# dropped master: DRM hands out master when nobody else has it, so a silent
# fd-holder is enough to make the evidence ambiguous.
drm_clients() {
  local node=$1 ls_rc grep_rc awk_rc sort_rc

  : >"$WORK/proc-fds" || return 2
  : >"$WORK/proc-fds.err" || return 2
  # ls exits non-zero when any /proc/<pid>/fd vanishes or is unreadable. A
  # vanished process is harmless; an unreadable descriptor directory means the
  # scan is incomplete and cannot prove the card is free.
  LC_ALL=C ls -l /proc/[0-9]*/fd >"$WORK/proc-fds" 2>"$WORK/proc-fds.err"
  ls_rc=$?
  grep -Ev 'No such file or directory' "$WORK/proc-fds.err" \
    >"$WORK/proc-fds.err.filtered"
  grep_rc=$?
  if [ "$ls_rc" -ne 0 ] && [ "$ls_rc" -ne 2 ]; then
    return 2
  fi
  if [ "$grep_rc" -gt 1 ] || [ -s "$WORK/proc-fds.err.filtered" ]; then
    return 2
  fi
  awk -v node="$node" '
    /^\/proc\/[0-9]+\/fd:$/ { pid = $0; sub(/^\/proc\//, "", pid); sub(/\/fd:$/, "", pid); next }
    $NF == node { print pid }
  ' "$WORK/proc-fds" >"$WORK/proc-clients.awk"
  awk_rc=$?
  if [ "$awk_rc" -ne 0 ]; then
    return 2
  fi
  sort -u "$WORK/proc-clients.awk" >"$WORK/proc-clients.sorted"
  sort_rc=$?
  if [ "$sort_rc" -ne 0 ]; then
    return 2
  fi
  grep -vx "$$" "$WORK/proc-clients.sorted"
  grep_rc=$?
  if [ "$grep_rc" -gt 1 ]; then
    return 2
  fi
  return 0
}

CLIENT_SCAN=ok
if ! CLIENTS=$(drm_clients "$CARD"); then
  CLIENT_SCAN=incomplete
  if [ "$FORCE" -eq 0 ]; then
    note "cannot inspect every /proc/<pid>/fd: $(head -n 1 "$WORK/proc-fds.err.filtered" 2>/dev/null)"
    die 2 "DRM client scan is incomplete; run as root (or pass --force to accept ambiguous evidence)"
  fi
  note "DRM client scan is incomplete; --force accepts ambiguous evidence"
fi
CLIENT_COUNT=$(printf '%s' "$CLIENTS" | grep -c .)
CLIENT_COUNT_RC=$?
if [ "$CLIENT_COUNT_RC" -gt 1 ]; then
  die 2 "cannot count DRM clients"
fi
if [ "$CLIENT_COUNT" -gt 0 ] && [ "$FORCE" -eq 0 ]; then
  note "these processes hold $CARD open: $(printf '%s ' $CLIENTS)"
  die 2 "the card is in use; stop the owner first, or pass --force to accept ambiguous evidence"
fi

say "CARD $CARD driver=$CARD_DRIVER clients=$CLIENT_COUNT"
say "WORK $WORK_DISPLAY"
[ "$CLIENT_SCAN" = ok ] || say "CLIENTS scan=incomplete forced=1"
[ "$CLIENT_COUNT" -gt 0 ] && say "CLIENTS forced=1 pids=$(printf '%s ' $CLIENTS)"

# Install the signal handler before any helper build or probe, so an interrupt
# during a build, probe or connector-ID ioctl still ends in the common
# reporting path.
CHILD=""
forward_signal() {
  INTERRUPTED=1
  if [ -n "$CHILD" ]; then
    kill -TERM "$CHILD" 2>/dev/null
    # Wait here so the helper's own teardown finishes before the common path
    # prints TEARDOWN/VERDICT. The outer wait may then return 127; the forced
    # STAGE_RC=7 below is the status that matters.
    wait "$CHILD" 2>/dev/null
    CHILD=""
  fi
  note "interrupt received; the helper was asked to remove the test pattern"
}
trap forward_signal INT TERM HUP

# Run a command in the background so forward_signal can terminate and reap it
# before the reporting path runs. `timeout` passes TERM on, so the helper still
# removes its test pattern; it is killed only if it does not react to that.
run_tracked() {
  local logfile=$1 limit=$2 rc pid

  shift 2
  require_healthy
  timeout --kill-after=10 "$limit" "$@" >"$logfile" 2>&1 &
  pid=$!
  CHILD=$pid
  # A signal that arrived between the INTERRUPTED check and CHILD=$pid saw an
  # empty CHILD and could not forward TERM. Do it now, before waiting.
  if [ "$INTERRUPTED" -ne 0 ]; then
    kill -TERM "$pid" 2>/dev/null
  fi
  wait "$pid"
  rc=$?
  CHILD=""
  if [ "$INTERRUPTED" -eq 0 ] && { [ "$rc" -eq 124 ] || [ "$rc" -eq 137 ]; }; then
    say "TIMEOUT after ${limit}s (see ${logfile##*/}); check the kernel log before opening the card again"
    finish "fail-timeout" 6
  fi
  return "$rc"
}

# --- build helpers --------------------------------------------------------

command -v "$CC" >/dev/null || die 2 "no C compiler: $CC"
command -v pkg-config >/dev/null || die 2 "pkg-config not found"
command -v timeout >/dev/null || die 2 "timeout not found"
pkg-config --exists libdrm || die 2 "libdrm development files not found"

: >"$WORK/build.log"
build_helper() {
  local src=$1 out=$2 pid rc

  if [ "$INTERRUPTED" -ne 0 ]; then
    finish "interrupted" 130
  fi
  shift 2
  # Track the compiler like the probes: a foreground build would defer the
  # signal trap until cc exits and leave the compiler uncancelled.
  "$CC" -O2 -Wall -Wextra -o "$out" "$src" "$@" 2>>"$WORK/build.log" &
  pid=$!
  CHILD=$pid
  # A signal that arrived between the INTERRUPTED check and CHILD=$pid saw an
  # empty CHILD and could not forward TERM. Do it now, before waiting.
  if [ "$INTERRUPTED" -ne 0 ]; then
    kill -TERM "$pid" 2>/dev/null
  fi
  wait "$pid"
  rc=$?
  CHILD=""
  if [ "$INTERRUPTED" -ne 0 ]; then
    finish "interrupted" 130
  fi
  if [ "$rc" -ne 0 ]; then
    die 5 "cannot build $src (see $WORK/build.log)"
  fi
}

HELPER=$WORK/kms-scanout
PROBE=$WORK/nv_conn_probe

build_helper "$TOOLS_DIR/kms-scanout.c" "$HELPER" $(pkg-config --cflags --libs libdrm)
build_helper "$TOOLS_DIR/nv_conn_probe.c" "$PROBE" $(pkg-config --cflags libdrm)

# --- kernel log window ----------------------------------------------------
#
# An unanchored window is worthless: a ring-buffer wrap during the flips would
# silently truncate it and a failure logged before the wrap would vanish. The
# last line of the initial read is the anchor; if it is not still present after
# the run, the window is incomplete and no pass is claimed from it.
read_log() {
  dmesg >"$1" 2>/dev/null && [ -s "$1" ]
}

LOG_ANCHOR=""
LOG_FILTER_CONNECTOR=""
if read_log "$WORK/dmesg.before"; then
  LOG_ANCHOR=$(tail -n 1 -- "$WORK/dmesg.before")
fi
[ -n "$LOG_ANCHOR" ] || note "kernel log not readable; the run cannot show a log window"

log_window() {
  local rc counts map=""

  LOG_STATE=unavailable
  LOG_ERRORS=0
  LOG_IGNORED=0
  [ -n "$LOG_ANCHOR" ] || return 0
  read_log "$WORK/dmesg.after" || return 0
  if ! grep -Fxq -- "$LOG_ANCHOR" "$WORK/dmesg.after"; then
    LOG_STATE=incomplete
    return 0
  fi
  # The anchor is the last line of the initial read. tools/dmesg-window.awk
  # takes its FIRST occurrence: a later duplicate must not move the boundary
  # forward past an error, and a missing boundary must not widen the window to
  # the whole log. It reads the anchor through ENVIRON because awk -v decodes
  # backslash escapes in a kernel line.
  if ! LOG_ANCHOR="$LOG_ANCHOR" awk -f "$TOOLS_DIR/dmesg-window.awk" \
    "$WORK/dmesg.after" >"$WORK/dmesg.window"; then
    LOG_STATE=incomplete
    return 0
  fi
  # When a flip-stage connector is selected and nv_conn_probe mapped its dpyId,
  # tools/dmesg-errors.awk ignores DPCD/AUX probe failures on the other DP
  # ports. Probe-only leaves LOG_FILTER_CONNECTOR empty and counts every error.
  if [ -f "$WORK/display.log" ]; then
    map="$WORK/display.log"
  fi
  counts=$(CONNECTOR_MAP="$map" \
    SELECTED_CONNECTOR="$LOG_FILTER_CONNECTOR" \
    awk -f "$TOOLS_DIR/dmesg-errors.awk" "$WORK/dmesg.window")
  rc=$?
  case $rc in
    0)
      read -r LOG_ERRORS LOG_IGNORED <<<"$counts"
      LOG_STATE=complete ;;
    *)
      LOG_STATE=incomplete
      LOG_ERRORS=unavailable
      LOG_IGNORED=unavailable
      return 0 ;;
  esac
}

if [ "$INTERRUPTED" -ne 0 ]; then
  finish "interrupted" 130
fi

# --- probe ----------------------------------------------------------------

if run_tracked "$WORK/probe.log" "$PROBE_TIMEOUT" "$HELPER" --card "$CARD" --list; then
  CONNECTED=$(grep -cE '^CONNECTOR [^ ]+ connected modes=[1-9]' "$WORK/probe.log")
  CONNECTED_RC=$?
  if [ "$CONNECTED_RC" -gt 1 ]; then
    die 2 "cannot read $WORK/probe.log"
  fi
else
  CONNECTED=0
fi
if [ "$INTERRUPTED" -ne 0 ]; then
  finish "interrupted" 130
fi
if [ "${CONNECTED:-0}" -eq 0 ]; then
  cat "$WORK/probe.log" >&2
  say "PROBE fail reason=no-connected-connector"
  finish "fail-probe" 4
fi
if [ -n "$CONNECTOR" ]; then
  PROBE_LINE=$(awk -v name="$CONNECTOR" '
    $1 == "CONNECTOR" && $2 == name && $3 == "connected" && $4 ~ /^modes=[1-9]/ { print; exit }
  ' "$WORK/probe.log")
else
  PROBE_LINE=$(grep -m 1 -E '^CONNECTOR [^ ]+ connected modes=[1-9]' "$WORK/probe.log")
fi
if [ -z "$PROBE_LINE" ]; then
  say "PROBE fail reason=connector-not-usable"
  finish "fail-probe" 4
fi
PROBE_CLASS=unknown
case $PROBE_LINE in
  *' class=physical') PROBE_CLASS=physical ;;
  *' class=virtual') PROBE_CLASS=virtual ;;
esac
say "PROBE ${PROBE_LINE#CONNECTOR }"
say "PROBE_CLASS $PROBE_CLASS"

# The connector-ID mask comes from the driver's own ioctl, so it is meaningful
# only while nvidia_rs owns the card: another driver's ioctl space would answer
# with whatever lives at that number. It enumerates connector IDs, including
# synthetic fallback IDs, and is not a raw hardware NV0073 mask.
if [ "$CARD_DRIVER" != nvidia_rs ]; then
  say "CONNECTOR_IDS not-applicable driver=$CARD_DRIVER"
else
  if run_tracked "$WORK/display.log" "$PROBE_TIMEOUT" "$PROBE" --card "$CARD"; then
    ENUM_MASK=$(grep -m 1 '^CONNECTOR_ID_MASK=' "$WORK/display.log")
    ENUM_MASK_RC=$?
    ENUM_COUNT=$(grep -m 1 '^CONNECTOR_ID_COUNT=' "$WORK/display.log")
    ENUM_COUNT_RC=$?
    if [ "$ENUM_MASK_RC" -gt 1 ] || [ "$ENUM_COUNT_RC" -gt 1 ]; then
      say "CONNECTOR_IDS unavailable"
    else
      say "CONNECTOR_IDS ${ENUM_MASK:-mask=unparsed} ${ENUM_COUNT:-count=unparsed}"
    fi
  elif [ "$INTERRUPTED" -eq 0 ]; then
    say "CONNECTOR_IDS unavailable"
  fi
  if [ "$INTERRUPTED" -ne 0 ]; then
    finish "interrupted" 130
  fi
fi
if [ "$PROBE_ONLY" -eq 1 ]; then
  log_window
  say "LOG $LOG_STATE errors=$LOG_ERRORS ignored=$LOG_IGNORED"
  if [ "$PROBE_CLASS" = unknown ]; then
    finish "probe-connector-unknown" 1
  fi
  finish "probe-ok" 0
fi

# --- flip stage -----------------------------------------------------------
#
# The helper runs in the background so a signal can be forwarded to it: with
# the pattern on the CRTC, the child is the only thing that can take it down,
# and a hold of a few seconds is long enough to be interrupted.
run_helper() {
  # Setup and teardown, the hold, and the helper's own 500 ms limit per flip.
  run_tracked "$WORK/stage1.log" $((30 + 10#$HOLD_MS / 1000 + 10#$FRAMES / 2)) "$@"
}

STAGE_RC=0
CONNECTOR_ARGS=()
[ -n "$CONNECTOR" ] && CONNECTOR_ARGS=(--connector "$CONNECTOR")
if [ "$INTERRUPTED" -eq 0 ]; then
  note "WARNING: taking over scanout on $CARD; the screen shows a test pattern, then stays blank until its owner repaints"
  run_helper "$HELPER" --card "$CARD" ${CONNECTOR_ARGS[@]+"${CONNECTOR_ARGS[@]}"} \
    --frames "$FRAMES" --hold-ms "$HOLD_MS" || STAGE_RC=$?
fi
# The handler no longer exits, so the common path below still prints TEARDOWN
# and VERDICT. Force the interrupted code even if the child died before it
# could report one.
if [ "$INTERRUPTED" -eq 1 ]; then
  STAGE_RC=7
fi
# Keep the handler installed through reporting: a signal during log_window or
# the report still lets the common path publish TEARDOWN and VERDICT.

STAGE1=error
STAGE1_REASON="rc=$STAGE_RC"
case $STAGE_RC in
  0)
    if grep -q '^RESULT pass ' "$WORK/stage1.log"; then
      RESULT_LINE=$(grep -m 1 '^RESULT pass ' "$WORK/stage1.log")
      RESULT_CONNECTOR=$(printf '%s\n' "$RESULT_LINE" |
        sed -n 's/.* connector=\([^ ]*\).*/\1/p')
      RESULT_CLASS=$(printf '%s\n' "$RESULT_LINE" |
        sed -n 's/.* class=\([a-z][a-z]*\).*/\1/p')
      case $RESULT_CLASS in
        physical|virtual) ;;
        *) RESULT_CLASS=unknown ;;
      esac
      if [ -n "$CONNECTOR" ] && [ "$RESULT_CONNECTOR" != "$CONNECTOR" ]; then
        STAGE1=fail
        STAGE1_REASON="helper tested $RESULT_CONNECTOR, not requested $CONNECTOR"
      else
        case $RESULT_CLASS in
          physical) STAGE1=pass ;;
          virtual) STAGE1=pass-virtual-only ;;
          *) STAGE1=pass-connector-unknown ;;
        esac
        STAGE1_REASON=${RESULT_LINE#RESULT pass }
      fi
    else
      STAGE1=fail
      STAGE1_REASON="pass reported without a flip count"
    fi ;;
  2) STAGE1=fail; STAGE1_REASON="no usable connector or mode" ;;
  3) STAGE1=fail; STAGE1_REASON="atomic commit rejected" ;;
  4) STAGE1=fail; STAGE1_REASON="page-flip event timed out" ;;
  5) STAGE1_REASON="helper setup error" ;;
  6) STAGE1=fail; STAGE1_REASON="the test pattern could not be removed from the CRTC" ;;
  7) STAGE1=interrupted; STAGE1_REASON="interrupted by a signal" ;;
esac
# Filter only against the connector the helper actually tested.
if [ -n "${RESULT_CONNECTOR:-}" ]; then
  LOG_FILTER_CONNECTOR=$RESULT_CONNECTOR
fi
log_window
say "STAGE1 $STAGE1 $STAGE1_REASON"
grep -E '^(TEARDOWN|RESULT) ' "$WORK/stage1.log" | sed 's/^/  /' | tee -a "$VERDICT_FILE"
TEARDOWN_PIPE=("${PIPESTATUS[@]}")
if [ "${TEARDOWN_PIPE[0]}" -gt 1 ] ||
   [ "${TEARDOWN_PIPE[1]}" -ne 0 ] ||
   [ "${TEARDOWN_PIPE[2]}" -ne 0 ]; then
  publish_failed
fi
say "LOG $LOG_STATE errors=$LOG_ERRORS ignored=$LOG_IGNORED"

# --- verdict --------------------------------------------------------------
#
# A pass needs a complete log window with no driver errors in it, because the
# helper cannot see a commit the driver rejected and quietly logged.
NON_PHYSICAL=0
if [ "$INTERRUPTED" -eq 1 ]; then
  finish "interrupted" 130
fi
case $STAGE1 in
  pass) ;;
  pass-virtual-only)
    # KMS accepts flips, but the connector is not a physical output: keep the
    # historical zero exit for the headless path, under its own verdict name.
    ;;
  pass-connector-unknown)
    # No EDID and no VIRTUAL type: not scanout evidence, so the named verdict
    # is also a nonzero exit.
    NON_PHYSICAL=1 ;;
  interrupted)
    finish "interrupted" 130 ;;
  *) finish "fail" 1 ;;
esac
case $LOG_STATE in
  complete) ;;
  *) finish "${STAGE1}-with-log-${LOG_STATE}" 1 ;;
esac
if [ -n "$LOG_ERRORS" ] && [ "$LOG_ERRORS" -gt 0 ]; then
  finish "fail-driver-errors" 1
fi
finish "$STAGE1" "$NON_PHYSICAL"
