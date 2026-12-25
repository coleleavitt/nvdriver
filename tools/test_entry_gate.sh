#!/bin/sh
# Host test of the entry gate (kernel-open/nvidia/entry_gate.c), plain and under ThreadSanitizer where it works.
set -eu
TASK_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
cd "$TASK_ROOT"
TASK_OUT="$TASK_ROOT/target/entry-gate"
mkdir -p "$TASK_OUT"
cc -std=gnu11 -O1 -Wall -Wextra -Werror -pthread tests/entry-gate/fixture.c -o "$TASK_OUT/fixture"
"$TASK_OUT/fixture"
# a compiler can accept the option without a runtime to start the program with
printf 'int main(void) { return 0; }\n' > "$TASK_OUT/probe.c"
if cc -pthread -fsanitize=thread "$TASK_OUT/probe.c" -o "$TASK_OUT/probe" 2>/dev/null && "$TASK_OUT/probe" 2>/dev/null; then
    cc -std=gnu11 -O1 -g -pthread -fsanitize=thread tests/entry-gate/fixture.c -o "$TASK_OUT/fixture-tsan"
    "$TASK_OUT/fixture-tsan"
else
    echo "test_entry_gate: ThreadSanitizer does not work here, skipped"
fi
