/* SPDX-License-Identifier: MIT */
#ifndef NV_RS_ENTRY_GATE_H
#define NV_RS_ENTRY_GATE_H

/*
 * One gate for every way into the driver. A closer (system suspend today) stops new entries, waits until nobody is
 * inside, works on the hardware alone and opens again; entries that arrive meanwhile sleep, they do not fail. The
 * counterpart of stock's nv_system_pm_lock and g_uvm_global.pm.lock (readers: the file operations, writer: suspend),
 * with a bounded wait for the writer.
 *
 * Rules:
 * - Only the outermost entry enters. Whoever sleeps here holds no lock that a closer, or anyone inside, needs.
 * - Outermost of all locks: gate -> nv_rs_rm_api_lock -> nv_rs_rmapi_lock -> the rest.
 */

int nv_rs_gate_init(void);
void nv_rs_gate_destroy(void);

/* Enter from a system call, before it reads or changes anything. Sleeps while the gate is closed; -ERESTARTSYS on a
 * signal. */
int nv_rs_gate_enter(void);
/* The same without sleeping, for a caller that holds a lock others need: -EAGAIN while the gate is closed. */
int nv_rs_gate_try_enter(void);
/* Enter from a file's release, which cannot fail: sleeps without looking at signals. */
void nv_rs_gate_enter_release(void);
void nv_rs_gate_exit(void);

/*
 * Closes the gate for `closer` (any pointer that names it, a device) and waits until nobody is inside, at most
 * `timeout_ms` from the call on, the wait for another closer's drain included. -EBUSY: somebody still is; the gate is
 * as before the call (undoing the close can take an RCU grace period on top of the timeout). Several closers may hold
 * it closed; closing twice for one closer counts once.
 */
int nv_rs_gate_close(const void *closer, unsigned int timeout_ms);
/* How many closes timed out so far. A closer that must not go on alone after another one gave up (devices that suspend
 * in parallel) compares it, once it holds the gate, with the count from before the first of them could close. */
unsigned int nv_rs_gate_timeouts(void);
/* `closer` is done; the last one lets the entries continue. Nothing happens when it holds nothing. */
void nv_rs_gate_open(const void *closer);

/* Just above the longest wait known inside: one GSP RPC (RPC_TIMEOUT_MS in ga10x_gsp.rs, 10 s). */
#define NV_RS_GATE_DRAIN_MS 12000u

#endif
