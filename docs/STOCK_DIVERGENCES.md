# Divergences from stock behaviour

Every place where nvdriver knowingly does something other than stock NVIDIA (580.178.04, or 620.73.04 for the 620
ABI) is listed here, with the stock reference, nvdriver's reason, and the symptom that should lead back to it. Stock
often does a thing for a reason nobody wrote down: when a bug looks unexplained, check this list for the area first.

Rules (AGENTS.md §1.4):
- A divergence is any behaviour that differs from stock on purpose: a shortcut, a simplification, a different
  mechanism, a missing step. Unknown or accidental differences are bugs, not entries.
- Each entry has an ID (`SD-<n>`, never reused). The code site says `stock divergence SD-<n>` in its comment, so
  `rg 'SD-<n>\b'` finds both ends.
- When a divergence is removed, mark the entry **Closed** with the commit instead of deleting it.
- "Stock's likely reason" is a guess unless it cites a source; label it so.

Format: **Stock** (with source), **nvdriver**, **Why**, **Stock's likely reason**, **Suspect it when**, **Code**,
**Status**.

Entries arrive with the change that introduces the divergence, filed under a section for its area (Memory and BAR1,
Display, GSP, ...). IDs are handed out once and keep their number even when another change lands first, so the list
may have gaps. SD-1 to SD-25 are taken by changes under review (SD-24 and SD-25 by the memory-ordering change);
a new entry starts at SD-26.

---

## PMU and FBQ

### SD-28 — Stricter `FAN_LOAD` reply validation (full caller copy and clean MSGQ framing)

- **Stock**: 580.178.04 `nv-kernel.o_binary` (`_nv013403rm` `0x5736fc`–`0x573708`, `_nv028644rm` `0x574006`/`0x574015`, `_nv052433rm` `0xa07828`/`0xa07b60`, `_nv052461rm` `0xa06515`/`0xa065ab`, `_nv013281rm` `0x45d7e9`). After a synchronous post, `_nv052461rm` maps caller byte `+5` (`0` -> `OK`, `0x04`/`0x13` -> `0x65`, `0x15` -> `0x2a` -> `0x56`) without requiring a full caller copy (`flags & 2 != 0` copies `0x10` bytes into private scratch and leaves outbound `0` at `+5`) or clean MSGQ framing: `_nv013403rm` logs number/checksum mismatches (rejoining copy and retirement) and checks `length + 4` against element capacity (`0x5736fc`–`0x573708`), while `_nv028644rm` checks `unit >= 0x22` (`0x574006`) and `unit != 0 && bytes > 0x30` (`0x574015`), stopping queue drain without failing an earlier matched reply in the same pass.
- **nvdriver**: Generic `Transport::execute*` preserves stock return statuses (with `Transport::receive` leaving `MSGQ_TAIL` unchanged and returning `Ok(())` on those queue-rejected frames), keeps raw `ReplyCopy` separate, and tracks `irregular_messages` and `rejected_messages` separately (both saturating at `u32::MAX`). `classify_pmu_fan_load_reply` requires a published command on a healthy transport with `ReplyCopy::CallerFull` (`flags & 2 == 0` and full `surface_read` into the caller buffer) and zero newly irregular or queue-rejected MSGQ frames (`ExecuteOutcome::irregular == false`) during the execution call (including pre-publication waits) before returning `PmuFanLoadReply::AckOk` or trusting an explicit firmware rejection (`Rejected`); published short/uncopied replies, newly irregular or queue-rejected frames, timeouts (`0x65`), failed transports, or post-publication errors return `PmuFanLoadReply::Uncertain(0x8000_0000 | status)`.
- **Why**: Fail closed for autonomous PMU fan ownership so an uncopied short reply (leaving outbound zero at `+5`), an irregular MSGQ frame, or a stuck queue-rejected MSGQ frame during a published `FAN_LOAD` cannot falsely confirm active cooling or release PMU fan ownership.
- **Stock's likely reason**: Guess: stock treats `_nv052433rm`'s short-copy flag and `_nv013403rm`/`_nv028644rm`'s framing and rejection diagnostics as non-fatal across all synchronous PMU RPCs and relies on higher-level RM dependency state rather than per-RPC copy/framing gates.
- **Suspect it when**: A `FAN_LOAD` load or unload classifies as `PmuFanLoadReply::Uncertain` even though `Transport::execute*` returned `Ok(NvStatus::OK)` (for example, firmware set `flags & 2`, or an irregular or queue-rejected MSGQ frame occurred during the same execution call).
- **Code**: `src/nvidia/src/gpu/pmu_fbq.rs` (`classify_pmu_fan_load_reply`, comment `stock divergence SD-28`).
- **Status**: Open.

### SD-29 — Session-bound `FAN_LOAD` enforcement and refusal of raw public `FAN_LOAD` dispatch

- **Stock**: 580.178.04 `nv-kernel.o_binary` (`_nv052461rm`, `_nv013281rm`, `_nv027073rm`, `_nv027074rm`, `_nv052443rm`, `_nv052433rm`). `_nv052461rm` dispatches caller-constructed synchronous RPC buffers without refusing `(RM_PMU_UNIT_FAN, RM_PMU_RPC_ID_FAN_LOAD)` or consulting fan ownership state; `_nv013281rm` calls `_nv052461rm` (`0x45d824`) with a `0x14`-byte `RM_PMU_UNIT_FAN` (`0x12`) `RM_PMU_RPC_ID_FAN_LOAD` (`0x01`) packet carrying a one-byte `bLoad` boolean at `+0x10` per GPU without a transport instance ID, monotonic generation rollover gate, or summary-level topology invalidation.
- **nvdriver**: All public `Transport::execute*` routes refuse any `RM_PMU_UNIT_FAN` / `RM_PMU_RPC_ID_FAN_LOAD` (`0x12`/`0x01`) payload (`Err(NOT_SUPPORTED)` after failed-transport and minimum-length checks, clearing `last_execute_published` with zero I/O or buffer mutation). `FAN_LOAD` can be issued only through a `Gv100CoolingSession` bound to a live `(transport_id, PmuFanIdentity)` record kept private to `pmu_fbq`, which atomically validates binding and records `PmuFanOwnership` transitions before returning. `Gv100CoolingSession::new` commits the identity immediately; replacing a bound identity on reused `Transport` storage requires a `Transport::shut_down()` boundary (before `Transport::receive_init()` reactivates the queue) and a strictly higher `generation`; `receive_init()` consumes rollover permission and downgrades any `Loaded` state to `LoadUncertain` before `ready = true`; any change in the represented `VbiosFanTableSummary` invalidates `Loaded` to `LoadUncertain`.
- **Why**: Closes untracked raw `FAN_LOAD` bypasses in both load and unload directions, prevents stale or conflicting providers from erasing newer ownership or clearing teardown debt on a live queue, and prevents stale `FAN_LOAD` acknowledgements from surviving PMU reinitialization or same-class fan cooler/policy retargeting.
- **Stock's likely reason**: Guess: stock relies on monolithic RM internal module boundaries so only `OBJFAN` (`_nv027073rm`/`_nv027074rm`) calls `_nv013281rm` over `_nv052461rm`, rather than enforcing ownership accounting at the shared FBQ transport boundary.
- **Suspect it when**: A caller passing raw `(0x12, 0x01)` bytes to `Transport::execute*` receives `Err(NOT_SUPPORTED)`, `Gv100CoolingSession::new` returns `None` for a conflicting or stale generation without a prior `shut_down()`, or cooling confirmation drops after `receive_init()` or a VBIOS fan summary update.
- **Code**: `src/nvidia/src/gpu/pmu_fbq.rs` (`execute_with_scratch_gated`, `bind_fan_session`, `execute_bound_fan_load`, `receive_init`), `src/nvidia/src/gpu/fan_cooler.rs` (`Gv100CoolingSession`, comment `stock divergence SD-29`).
- **Status**: Open.

### SD-30 — Fail-closed `PmuFanOwnership` state machine with `LoadUncertain` and topology invalidation

- **Stock**: 580.178.04 `nv-kernel.o_binary` (`_nv013281rm`, `_nv027073rm`, `_nv027074rm`, `_nv013279rm`, `_nv013280rm`, `_nv053003rm`, `_nv053004rm`). `FAN_LOAD` sends a `0x14`-byte RPC carrying a one-byte per-GPU `bLoad` boolean at `+0x10`, while dependency counters and setup state (`Fan+0x139`) are separate host bookkeeping with no ACK/uncertainty ownership record; outer `_nv013279rm` clears the unload return status after teardown (`0x45e4f0`) while `_nv027074rm` inspects the direct `FAN_LOAD` status (`0x45dcc3`), and no stock ACK reuse across fan topology changes is established.
- **nvdriver**: Models PMU fan ownership as a pure fail-closed `PmuFanOwnership` value state machine (`NotLoaded`, `Loaded`, `LoadUncertain`) where `Rejected` preserves prior state, any `Uncertain` outcome (including an ambiguous fresh unload from `NotLoaded`) enters held `LoadUncertain`, and `on_topology_change(true)` downgrades `Loaded` to `LoadUncertain` while keeping `is_held()` invariant. From `LoadUncertain`, a fresh acknowledged `FAN_LOAD(true)` (`AckOk`) restores `Loaded` (still held), while only an acknowledged `FAN_LOAD(false)` (`AckOk`) clears the held obligation back to `NotLoaded`.
- **Why**: Prevents an ambiguous load/unload or stale topology acknowledgement from silently releasing PMU fan ownership, permitting conflicting direct BAR0 fan overrides, or certifying autonomous cooling before confirmed release or fresh confirmation.
- **Stock's likely reason**: Guess: stock coordinates fan load/unload through internal `OBJFAN` dependency-callback lifecycles on a single monolithic RM instance, relying on PMU shutdown or manager rebuild to reset bookkeeping rather than tracking uncertain replies across decoupled callers.
- **Suspect it when**: Fan ownership stays held (`LoadUncertain`) after an ambiguous unload from `NotLoaded` or a VBIOS fan topology change — requiring an acknowledged `FAN_LOAD(false)` to release the held obligation (or a fresh acknowledged `FAN_LOAD(true)` to restore `Loaded`) — or refuses to treat a rejected/uncertain reply as cleared ownership.
- **Code**: `src/nvidia/src/gpu/fan_cooler/ownership.rs` (`PmuFanOwnership::transition`, `PmuFanOwnership::on_topology_change`, comment `stock divergence SD-30`).
- **Status**: Open.

### SD-36 — Transport-level `VOLT_RAIL` SET fixed-surface ownership, live `VOLT_SET_VOLTAGE` unretired tracking, and late partial-retirement retention

- **Stock**: 580.178.04 `nv-kernel.o_binary` (SHA256 `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`; `_nv012207rm` `0x941cc4`–`0x941d5d`, `_nv017944rm` `0x94246f`–`0x9424a0`, `_nv060974rm` `0x9c5fbc`–`0x9c5ff0`, `_nv052461rm` `0xa06515`, `_nv052441rm` `0xa07230`–`0xa0729f`, `_nv028625rm` `0x5726f2`, `_nv028653rm` `0x571fc0`–`0x572001`, `_nv013403rm` `0x5735f4`–`0x57363d` / `0x573678`–`0x5736f5` / `0x5737b0`–`0x573818` and length gate `0x5736fc`–`0x573708`, `_nv052433rm` `0xa076fa`–`0xa07709`, `_nv028656rm` `0x571de4` / `0x571dfd` / `0x571e20`–`0x571e41`, `_nv028651rm` `0x571cd0`–`0x571cfa`, `_nv052510rm` `0xa194fc` / `0xa1951d` / `0xa19562`–`0xa19575`, `_nv051847rm` `0x9f6f90`–`0x9f6fa2`). In these observed functions, only a reply-wait timeout (`0x65`) with a lookup hit transitions a sequence to untyped phase 3 via `_nv028625rm` (non-`0x65` wait errors at `_nv052441rm` `0xa07230` leave phase 2), with no `0x1e5770` fixed-surface lock (`_nv017944rm` clears `+0xa8` on return) and no per-RPC-kind unretired query for live `0x0e/0x02` (`_nv060974rm`); `_nv013403rm` logs MSGQ message-number and checksum mismatches (`0x5735f4`–`0x57363d`, `0x573678`–`0x5736f5`, `0x5737b0`–`0x573818`) and stores the wire number plus one at `0x5736e7`–`0x5736f5` before the subsequent length gate (`0x5736fc`–`0x573708`), copy, and reply matching/retirement; on the phase-3 path `_nv052433rm` (`0xa076fa`–`0xa07709`) ignores `_nv028653rm`'s return status and calls `_nv028656rm` unconditionally, where `_nv028656rm` clears the sequence entry (`0x571dfd`) unless its PMU-mode guard (`0x571de4`, `0x571e20`–`0x571e41`, matching `_nv028651rm` lookup at `0x571cd0`–`0x571cfa`) rejects when `PMU+0x56c` is set; and `_nv028653rm` ignores command-heap release status; while `_nv052510rm` tests saved interrupt bits `0x40` (`0xa1951d`) and `0x10` (`0xa19562`–`0xa19575`, conditional `+0x2a0` dispatch) separately and `_nv051847rm` (`0x9f6f90`–`0x9f6fa2`) separately branches on converted INIT status, no stock sticky transport-level Falcon-halt flag is observed on these paths.
- **nvdriver**: `pmu_fbq::Transport` adds `FixedSurface::VoltRailSet` and tracks all cancelled live `0x0e/0x02` sequence IDs via `cancelled_volt_set_mask` (`Transport::has_unretired_voltage_set`, classified from the original outbound request before any wait or copy). Disjointness between `VoltRailSet`, `VoltRailStatus`, and live `0x0e/0x02` relies on the caller-tagging precondition: group `VOLT_RAIL` `CMD_SET` callers must explicitly pass `FixedSurface::VoltRailSet` (an unscoped group timeout leaves the `VoltRailSet` owner unset), and live `0x0e/0x02` callers must remain unscoped (scoping a live `0x0e/0x02` as `VoltRailSet` records both the `VoltRailSet` owner and the `cancelled_volt_set_mask` bit). `Transport::receive()` checks per-element MSGQ framing validity (`message.number == expected && checksum_ok`, independent of the saturating `irregular_messages` counter) before matching or retiring a mutating voltage owner (`VoltRailSet` or live `0x0e/0x02`): an active mutating voltage match refuses with `Err(INVALID_STATE)` before completing `pending`, while a corrupt late frame naming a cancelled mutating voltage owner is never retired or released — inside any `Transport::poll()` waiting pass (memory, queue, reply, or public `wait`, including its post-expiry pass; scope restored on every exit including errors), `receive()` retains the cancelled owner, keeps `ExecuteOutcome::irregular == true` (so `FAN_LOAD`/SD-28 still classifies as `Uncertain`, with no false ACK), and continues draining so clean replies and events (such as unload `DETACHED`) for other waiters complete normally, whereas direct `receive()`, IRQ service, and `try_acquire_*` refuse immediately with `Err(INVALID_STATE)`. Same-object reinit requires expected continuation `next_number` and refuses restarted-at-1 voltage replies. A generic `next_number` reset on `shut_down()` is held independently pending firmware/stock evidence. `Transport` further exposes `Transport::has_unretired_voltage_mutation_or_rail_set` (combined same-session live `0x0e/0x02` or `VoltRailSet` predicate), `Transport::try_acquire_voltage_set` (one bounded service pass shared with `try_acquire_fixed_surface`), `Transport::execute_outcome` (delegating to `execute_with_scratch_outcome`), and sticky `voltage_authority_lost` (`Transport::has_lost_voltage_authority`) latched in `shut_down()` before clearing records when an active or cancelled live `0x0e/0x02` or `VoltRailSet` is abandoned (rejecting voltage and `VoltRailSet` reacquisition with `Err(INVALID_STATE)` on the same `Transport` across `receive_init()` while leaving unrelated traffic and `VoltRailStatus` independent and keeping `has_failed()` unchanged), and `Transport::is_falcon_halted` / `Transport::mark_falcon_halted` (sticky validated PMU Falcon halt evidence separate from generic `has_failed()`, calling `mark_failed()` without clearing voltage debt or lost authority). On clean-framed late reply, `cancelled_mask` clears before `retire()` while fixed voltage surfaces (`VoltRailSet` and `VoltRailStatus`) and live-voltage tracking release only after `retire()` succeeds, so a late partial-retirement failure retains ownership (`VoltRailSet`, `VoltRailStatus`, or live `0x0e/0x02`) and keeps the retained sequence ID reserved in `sequence_in_use()` across 64-sequence wrap. Fan cooler and THERM surfaces release when the cancelled entry is taken, before `retire()`. Empty tracking or `has_lost_voltage_authority() == false` on a freshly constructed `Transport` does not prove retirement across a replaced transport or session boundary, and does not resolve FBQ wire stale-sequence aliases (`+0x14` carries no wire generation/cookie).
  For any MSGQ frame with a bad checksum, advance the previous expected message number by one after `MSGQ_TAIL` advances successfully. A rejected frame that stays queued leaves the expectation available for its next read. A checksum-valid frame still supplies its wire number for resynchronization.
  The runtime `pmu_handle_halted_cpuctl` records a validated CPUCTL halt even when FBQ has already failed. The existing ICD log runs only before FBQ has failed.
- **Why**: Prevent host overwrites of `SS_OFF_VOLT_RAIL_SET` (`0x1e5770`) while a cancelled `VOLT_RAIL` `CMD_SET` remains unretired, prevent a corrupt MSGQ element (whose checksum or sequence number is invalid and whose `+0x14` sequence byte may alias another owner) from falsely completing or retiring a mutating voltage command without aborting unrelated waiting passes (including `execute*` and public `wait`) on that consumed frame, expose exact per-sequence retirement visibility and copy/framing evidence for live `0x0e/0x02` voltage mutations without inferring release from counters, queue movement, or matching GET samples, block same-object voltage reacquisition after a dirty `shut_down()` sweeps away unretired voltage commands, and avoid clearing fixed-surface (`VoltRailSet`/`VoltRailStatus`) or live-voltage ownership on a failed late retirement while preserving generic reply matching, `FAN_LOAD` irregularity evidence, and `VoltRailStatus` reply validation, without setting `Transport::has_failed()`. Separately record validated PMU Falcon-halt evidence via `mark_falcon_halted()` so only explicit halt recording sets both `is_falcon_halted()` and `has_failed()` (without clearing voltage debt or lost authority), while plain `mark_failed()` and non-zero INIT status in `receive_init()` continue to set `has_failed()` alone, and voltage-tracking / dirty-shutdown paths do not set `has_failed()` or alter generic/`FAN_LOAD` behavior or `VoltRailStatus` framing. Counting a checksum-bad frame only after tail advancement lets a subsequent clean voltage reply match even after corrupted unrelated traffic.
- **Stock's likely reason**: Guess: stock relies on upper-layer RM serialization rather than transport-level fixed-surface or per-RPC-kind cancellation tracking, and treats MSGQ framing mismatches, queue-tail retirement errors, and `_nv052443rm` shutdown sweeps as diagnostic or non-latching.
- **Suspect it when**: `try_acquire_voltage_set()` returns `STATE_IN_USE` after a timed-out live `0x0e/0x02` SET or `VoltRailSet`-scoped `VOLT_RAIL` SET, `try_acquire_fixed_surface(VoltRailSet)` or `execute_with_scratch_for_fixed_surface(..., VoltRailSet)` returns `STATE_IN_USE` while a timed-out `VoltRailSet`-scoped owner remains unretired (caller-tagged only: an unscoped live `0x0e/0x02` timeout alone does not block `VoltRailSet`-only acquire/execute, and an unscoped group `VOLT_RAIL` `CMD_SET` timeout does not attach `VoltRailSet` ownership), direct `receive()` / `try_acquire_*` / active mutating voltage `execute*` returns `Err(INVALID_STATE)` on an irregular MSGQ frame matching a mutating voltage owner (live `0x0e/0x02` or `VoltRailSet`-scoped), voltage or `VoltRailSet` reacquisition/execution returns `Err(INVALID_STATE)` after a dirty `shut_down()` on the same `Transport`, a waiting `execute*` or `wait()` pass drains a corrupt late voltage frame with `irregular == true` while the voltage owner stays held, `has_unretired_voltage_set()` remains `true` until a clean-framed late reply retires, or a late retirement with an unreadable queue head or invalid heap offset keeps `VoltRailSet`/`VoltRailStatus`/live-voltage tracking held and its sequence ID reserved while refusing duplicate re-retirement.
- **Code**: `src/nvidia/src/gpu/pmu_fbq.rs` (`FixedSurface::VoltRailSet`, `Pending::is_mutating_voltage_command`, `Pending::is_mutating_voltage`, `Transport::has_unretired_voltage_set`, `Transport::has_unretired_voltage_mutation_or_rail_set`, `Transport::has_lost_voltage_authority`, `Transport::is_cancelled_mutating_voltage_owner`, `Transport::is_falcon_halted`, `Transport::mark_falcon_halted`, `Transport::try_acquire_voltage_set`, `Transport::execute_outcome`, `Transport::shut_down`, `Transport::poll`, `Transport::receive`, `Transport::sequence_in_use`, comments `stock divergence SD-36`).
- **Status**: Open.

### SD-46 — Refuse `runtime_pmu_volt_load` retries before `THERM`/`VOLT_DEVICE` staging while `VOLT_RAIL` `CMD_SET` is unretired

- **Stock**: 580.178.04 `nv-kernel.o_binary` (SHA256 `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`): in the inspected local disassembly of `_nv060700rm` (`0x9d6cc0`–`0x9d6d9e`, `ev_d0d1add0264c6f85c1cddcd696d74843e26b68f330f089fbbc46480bbd61928c`), `VOLT_DEVICE` (`+0x160`), `VOLT_RAIL` (`*+0x158`), and `VOLT_POLICY` (`+0x400`) are dispatched in sequence via `+0xd8` with no local check for an unretired `VOLT_RAIL` super-surface command before `VOLT_DEVICE` or `VOLT_RAIL`; `_nv060968rm` (`0x9caf6b`–`0x9cafa8`, `ev_3f860d8cdf464f501c759ec0c862292de140d9d79e960607b589187b88a3fe59`) binds `VOLT_RAIL` `set` (`0x1e5770`, `0xa20` B) and `getStatus` (`0x1e6da0`, `0xc10` B); `_nv017944rm` (`0x9423d2`–`0x9424a7`, `ev_405bb22a95b89e46befe2d8c96c2dda2b99ead49e13b0d695b8df7830f605269`, sole `bCopyOut = 0` caller of `_nv012207rm` at `0x942489`) sets its local re-entrancy byte `+0xa8 = 1` (`0x9423df`), clears `bSet (+0xa1) = 0` (`0x94246f`), and unconditionally clears `+0xa8 = 0` (`0x9424a0`) on return even after a `0x65` timeout; in `_nv012207rm` (`0x941cc4`–`0x941d62`, `ev_9b57e3316c53d5fd04bddc9fc4efdc456e4014848e38ea2cedd86827530dab00`), the super-surface copy (`0x941d00`–`0x941d36`) and queue-1 synchronous post (`0x941d53`–`0x941d62` -> `_nv052461rm`, `ev_6cda56515abfb553c1715346e378670a0e3df241bb8153f8c3098eaeb72029d6`) perform no local check against unretired published sequences (in `_nv052441rm`, reply-wait `0x65` timeout at `0xa06e66` -> `0xa07258` enters phase 3 via `_nv028625rm` `0x5726f2` on lookup hit, `ev_c50c5e9fcd9f6832affcfaafcf50d781e21ceb47d4c199b2c84e91231550a00e` / `ev_588a6f4ca38704cb02e78202a67ff99044e1d5a0b97e4e84947043cc35261e2d`, whereas non-`0x65` wait errors at `0xa06e73` -> `0xa07230` exit without phase-3 cancellation). Outer RM dependency/callback gating and whether stock ever retries group uploads against the same live PMU session are not established by these local disassemblies.
- **nvdriver**: `runtime_pmu_volt_load` validates `VID0_PWM_0/1` before transport activity. SD-47 replaces the load path's fixed-surface acquisition with `pmu_acquire_voltage_authority`, which calls `Transport::try_acquire_voltage_set` before THERM or voltage staging. A failed transport, pending command, or latched loss of voltage authority returns `INVALID_STATE` without service. An unready transport returns `NOT_READY`. With a held rail or live SET, the acquisition makes at most one nonblocking IRQ check and services pending work once if indicated. It returns `STATE_IN_USE` if a mutation remains held after successful service or if the IRQ check reports no work. Service errors propagate, and successful retirement requires a fresh valid PWM pair before staging. `pmu_finish_rpc_status` preserves the RPC encoding and checks Falcon halt on a nonzero result after releasing the transport borrow. Admission refusal returns `(st, (st & 0xff) << 8)` and issues zero staging writes or LPQ posts. `pmu_exec_unit_grp_rpc` selects `Some(FixedSurface::VoltRailSet)` once for `UNIT_VOLT + CLASS_VOLT_RAIL + !copy_out` (`CMD_SET`) so both initial and update `CLASS_VOLT_RAIL` SET posts acquire `FixedSurface::VoltRailSet` on cancellation while preserving `0x0400_6500` on an actual second-SET timeout and keeping `FixedSurface::VoltRailStatus` independent.
- **Why**: Prevent a startup retry or teardown `!pmu_volt_loaded` restore from overwriting the live `0x1e5770` `VOLT_RAIL` `CMD_SET` staging buffer or issuing upstream `THERM`/`VOLT_DEVICE` staging writes and LPQ posts while an unretired first or second `CLASS_VOLT_RAIL` SET may still be read by the PMU.
- **Stock's likely reason**: Guess: stock may rely on outer dependency/teardown flows rather than local per-surface retry gates inside `_nv060700rm`, `_nv017944rm`, or `_nv012207rm`; outer caller and retry behavior is not established here.
- **Suspect it when**: A `runtime_pmu_volt_load` retry (startup or teardown `!pmu_volt_loaded` restore) returns `(0x63, 0x6300)` (`STATE_IN_USE`), `(0x55, 0x5500)` (`NOT_READY`), `(0xc0, 0xc000)` (`INVALID_STATE`), or `(0xd6, 0xd600)` (`NOT_SUPPORTED`) before `runtime_pmu_therm_load` runs instead of staging `THERM_DEVICE` (`0x0800_xxxx`) or overwriting `0x1e5770`.
- **Code**: `src/nvidia/kernel/pmu_bringup.rs` (`pmu_finish_rpc_status`, `pmu_acquire_fixed_surface`, `pmu_exec_unit_grp_rpc`, `runtime_pmu_volt_load`, comment `stock divergence SD-46`).
- **Status**: Open.

### SD-47 — Combined PMU voltage admission and fresh PWM on load retry

- **Stock**: 580.178.04 `nv-kernel.o_binary` (SHA256 `5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`) submits live `VOLT_SET_VOLTAGE` from `_nv060974rm` (`0x9c5fbc..0x9c5fef`) and the group SET from `_nv012207rm` (`0x941d00..0x941d62`, see SD-46) via synchronous queue-1 RPCs through `_nv052461rm`. The local upload path in `_nv060700rm` (`0x9d6cc0..0x9d6d9e`) dispatches device, rail and policy uploads without a combined outstanding-SET check or post-retirement PWM resample.
- **nvdriver**: `runtime_pmu_volt_load` validates `VID0_PWM_0/1` before transport service. Admission checks unretired live `0x0e/0x02` SETs, unretired `VoltRailSet` commands and sticky same-session loss of voltage authority. A held mutation permits at most one nonblocking service pass. Successful acquisition after a held mutation requires a second valid register pair. The resulting period and floor-clamped boot voltage feed staging. Initial or fresh invalid PWM returns `(0x80, 0x80)`. Admission refusal keeps the first-rail diagnostic and performs no BAR2 staging writes or LPQ posts.
- **Why**: Retiring a prior SET can change the live PWM while a retry is waiting. Early refusal protects both voltage mutation paths and prevents staging from using the earlier PWM sample.
- **Stock's likely reason**: Stock may rely on outer perf/sequencer dependencies and PMU serialization. The cited local routines leave that ordering unresolved.
- **Suspect it when**: A startup or unloaded restore retry returns `(0x63, 0x6300)` while a live SET is outstanding, or returns `(0x80, 0x80)` when a late reply retires the mutation but the fresh pair is invalid.
- **Code**: `src/nvidia/kernel/pmu_bringup.rs` (`pmu_acquire_voltage_authority`, `read_vid0_pwm_pair`, `pmu_read_vid_pwm`, `runtime_pmu_volt_load`, comment `stock divergence SD-47`).
- **Status**: Open. The guard covers the same transport session and the load path. A replacement transport and stale-cache authorization remain open.

### SD-54 — GV100 PMGR encoder admission and host routing state

- **Stock**: The 580.178.04 `nv-kernel.o_binary` builds the I²C host group in `_nv060134rm` and `_nv015177rm` selects eligible slots for PMU upload. The SET callbacks `_nv015175rm` and `_nv015176rm` use configured OBJI2C routing, speed flags and registry overrides. `_nv000252rm` dispatches PWR_DEVICE table layouts v1, v2 and v3. The v2 parser `_nv013043rm` accepts additional row descriptors and sensor classes, including translated I²C types `0x30` and `0x4c`. `_nv051512rm` checks the effective PMU subclass capability. `_nv059375rm` resolves the INA3221 selector through the configured GPIO domains, including event `0x800` and dynamically installed routes.
- **nvdriver**: The optional GV100 upload uses the default CCB 4.1 I²C configuration and primary DCB 4.1 GPIO event routes. It uses the initialized GV100 sensor feature bytes when the PMU transport is ready. The sensor encoder handles v2 descriptors of 13–44 bytes for I²C types `0x4b` and `0x4e` and the internal BA1XHW type `0x09`. Other layouts and classes, malformed tables, and conflicting direct GPIO rows fail the whole-upload preflight before any SET.
- **Why**: The GV100 host and Falcon disassembly and the matched stock captures qualify these layouts and routing inputs. Applying the legacy INA fallback to an unverified format can install a sensor with the wrong I²C binding or shunt encoding.
- **Stock's likely reason**: Guess: Stock reuses peripheral routing and feature state across the RM subsystems that serialize board objects.
- **Suspect it when**: PMU power replay refuses an otherwise valid VBIOS at class `0x2a` or `0x27`, or a board using I²C registry overrides, non-primary GPIO domains or dynamic events has different SET metadata. Three matched default stock sessions cover both complete payloads.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`i2c_pmu_port`, `pwr_sensor_gpio_event`, `pwr_sensor`) and `src/nvidia/kernel/pmu_bringup.rs` (`pmu_upload_groups_sequence`).
- **Status**: Open.

---

### SD-67: the GV100 memory idle counter also counts PCIe activity

- **Stock:** the memory counter has mask `0x80` (FB) in a V100 trace of stock (`0x10a544`).
- **nvdriver:** the mask is `0x20000080`. Bit 29 is PCIe activity.
- **Why:** the same counter must be zero before an HBM PLL write. A PCIe transfer can reach the memory, so the wider
  mask is the safer one until a V100 test shows that `0x80` is sufficient.
- **Stock's likely reason:** guess: stock uses this counter for the memory clock policy only.
- **Suspect it when:** `utilization.memory` is higher than with stock during PCIe transfers.
- **Code:** `src/nvidia/src/gpu/pmu_pmgr.rs` (`IDLE_MASK_FB`).
- **Status:** open.

### SD-74 — GV100 class 0x28 polling membership comes from the ROM

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv051697rm` builds the mask by calling each installed channel's polling callback. For physical channels, `_nv015452rm` delegates to the installed device.
- **nvdriver**: Derives the mask from the ROM channel, sensor and DCB I²C tables, including physical INA3221 channels and the admitted aggregate channels. Without a sensor table, it retains the low-eight-slot topology fallback.
- **Why**: Initial SET encoding runs before live RM device state exists.
- **Stock's likely reason**: Guess: callbacks let each installed device declare how it is sampled.
- **Suspect it when**: Class 0x28's sampling mask differs on a board with different sensor routing.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`pwr_channel_poll_mask`).
- **Status**: Open. The full class 0x28 payload matches all three ROM-matched stock captures.

## GSP-RM events and RC

### SD-32 — A busy error notifier holds the GPU's later RC records

- **Stock**: 580.178.04 / 615.71.09 `_kgspRpcRCTriggered` (`src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c`) handles an `RC_TRIGGERED` when the message arrives: the channel lookup, the error notifier (CPU-RM writes it from 615.71.09, `krcErrorSetNotifier`), the client notifications and `gpuNotifySubDeviceEvent` run in one go, in message order. There is no "busy" outcome: the write goes to memory CPU-RM has mapped.
- **nvdriver**: The CPU-RM half runs in the event pass over a per-GPU queue (`write_rc_notifiers`, oldest first). When a notifier write finds the memory busy (an overlapping DMA unmap, `nv_rs_rmapi_os_kernel_write`), the record stays at the head with its progress, and the pass returns: the later records of the GPU wait, including those of other channels and clients whose backing is ready, and so do their client and subdevice notifications. The Xid lines wait a bounded time (`RcXidHold`), then print.
- **Why**: One order for every record. Letting a later record pass the busy head would deliver subdevice notifications out of fault order and could hand a SINGLE action to the later fault instead of the waiting one; per-channel ordering alone would not prevent that. The wait ends with the unmap that made the memory busy.
- **Stock's likely reason**: Stock has nothing to wait for: its notifier memory is mapped for CPU-RM, so the write cannot be refused.
- **Suspect it when**: A client's RC notification (error notifier, error context DMA event, `NV2080_NOTIFIERS_RC_ERROR` on a subdevice) arrives late, after another client's channel faulted while a DMA unmap of its notifier memory was in progress; when the wait outlasts the Xid hold, the trace shows `RC: error notifier still busy, Xid lines no longer wait for it`.
- **Code**: `src/nvidia/kernel/gsp_route.rs` (`write_rc_notifiers`, comment `stock divergence SD-32`), `src/nvidia/kernel/ga10x_gsp.rs` (`keep_rc_notify`, `RcXidHold`).
- **Status**: Open.

---

## Clocks and P0 Restore

### SD-43 — Final post-Phase-3 `LDIV_0/1` and settled `VID0_PWM_0/1` readback in `restore_gv100_p0`

- **Stock**: 580.178.04 `nv-kernel.o_binary` (`SHA256 5269a23ffba19a17fe16f076463e7ad4151254659441d1711bee6c6221ff6f4b`: `_nv050280rm` `0x894ed0`, `_nv050287rm` `0x8f1d80`, `_nv014808rm` `0x894980`, `_nv059253rm` `0xa8a130`). In the inspected RM change/voltage paths, stock delegates runtime clock and voltage transitions to its P-state sequencer and PMU RPCs and does not perform a post-NAFLL-ramp BAR0 re-read of `LDIV_0`/`LDIV_1` (`0x1371d0`/`0x1371d8`) and settled `VID0_PWM_0`/`VID0_PWM_1` (`0x20340`/`0x20344`, `bDone = (~VID0_PWM_1) >> 31`) to gate release of a retained open-loop teardown baseline (uninspected firmware/teardown paths are not claimed absent).
- **nvdriver**: At the final verdict of `restore_gv100_p0` (after Phase 3 NAFLL confirmation, including no-ramp restores), nvdriver re-reads `LDIV_0`, `LDIV_1`, `VID0_PWM_1`, and `VID0_PWM_0` and requires both saved/live LDIVs to be non-fault and matched, both saved `VID0_PWM_0/1` words to be non-fault, and live `VID0_PWM_0/1` to be non-fault, settled (live `VID_PWM_TRIGGER` clear), and matched against `saved.vid_pwm0/1` on `[11:0]` (preserving `write_vid_pwm`'s low-12 target comparison so a saved trigger bit captured transiently in `snapshot_gv100_p0_baseline` does not permanently veto matching settled live readback) before returning `P0RestoreOutcome::Restored`. This checks sequential BAR0 register state at the verdict point only and does not prove physical VRM settlement or absence of in-flight asynchronous PMU mutations.
- **Why**: Prevents clearing a retained GV100 P0 teardown baseline when `LDIV_0`/`LDIV_1` or `VID0_PWM_0`/`VID0_PWM_1` faults, drifts, or becomes pending (`VID_PWM_TRIGGER`) after Phase 2 or during/after Phase 3 NAFLL ramping.
- **Stock's likely reason**: Guess: stock relies on PMU/PERF state machines rather than open-loop host BAR0 teardown restore with a retained `SavedP0State` baseline.
- **Suspect it when**: `restore_gv100_p0` returns `P0RestoreOutcome::Incomplete` despite Phase 2 writes succeeding and all four NAFLL domains reading back at `saved.orig_ndiv` (for example, `LDIV_0`/`LDIV_1` faulted or drifted after Phase 3, or an asynchronous PMU update moved `VID0_PWM_0`/`VID0_PWM_1` or left live `VID_PWM_TRIGGER` set). In `teardown_gv100_p0` (`pmu_bringup.rs:5614-5633`), a single transient failure retries once after `1 ms` and clears `retained_gv100_p0` with no note if the retry returns `Restored`; a **second** consecutive failure retains `saved_p0`, records `NOTE_P0_RESTORE_INCOMPLETE`, and keeps the recovery slot occupied (`:5596`). On PCI removal (`gpu.rs:2268-2309`), `nv_rs_gpu_retry_gv100_p0_restore` retries the same retained `saved_p0`, returns `-EIO` (`-5`) if still `Incomplete`, and hands off the occupied recovery slot / module pin (`gpu.rs:1791, 2184`).
- **Code**: `src/nvidia/src/gpu/gv100_p0_boost.rs` (`restore_gv100_p0`, comment `stock divergence SD-43`).
- **Status**: Open.

---

## Memory and BAR1

### SD-26: Prepend a 4 KiB guard page to large AMD-Vi translating scatterlists to avoid `NextLevel=7` IOTLB cliffs

- **Stock**: `nv_dma_map_scatterlist()` (`kernel-open/nvidia/nv-dma.c:326-369` in `580.178.04`, `:356-399` in `620.73.04`) builds a scatterlist over `pages[0..count)` directly without a leading guard page and maps it with one `dma_map_sg()` call.
- **nvdriver**: On a device translated by an AMD-Vi v1 page table (`nv_rs_dev_has_amdv1_8k_iommu`: a non-identity `iommu_domain` with 8 KiB in `pgsize_bitmap`, on an IOMMU instance the AMD-Vi driver registered as `ivhd<n>`; another IOMMU advertising 8 KiB pages, such as virtio-iommu, does not qualify, and neither does an untrusted PCI device, whose scatterlist entries the kernel maps one by one), `nv_rs_rmapi_dma_try_pad_amdv1_sgt()` prepends a private zeroed 4 KiB guard page (`SG[0]`, non-adjacent PFN to `pages[0]`) for allocations from 32 MiB up to the DMA segment boundary (4 GiB with the guard page; `iommu_dma_map_sg()` re-aligns the segment that would cross it, which undoes the shift behind it) when unpadded `NextLevel=7` coverage reaches `min(total_bytes / 8, 32 MiB)`, the buffer is not predominantly `>= 512 KiB` / 2 MiB THP-covered (`fast_large <= total_bytes / 2`), and shifting by `+4 KiB` strictly reduces `8 KiB .. 256 KiB` `NextLevel=7` IOMMU PTE coverage. The DMA base (`nv_rs_rmapi_dma_single_sg_base`), the page addresses (`nv_rs_rmapi_dma_load_segments`) and the walk behind the range syncs and the needs-sync check (`struct nv_rs_dma_sg_walk`) offset past `nv_rs_rmapi_dma_sg_lead_bytes(dm)`. `nv_rs_rmapi_dma_load_segments()` judges the DMA segments by the rule of SD-79 with and without a guard page, and does not count the guard page as one of the allocation's pages. A padded table that does not map or is refused is retried once without the guard page. The single-segment lookup (`nv_rs_rmapi_os_dma_single_seg`) returns the address behind the guard page; UVM takes the PTE size from that address, so a buffer whose segment starts on 2 MiB gets 4 KiB PTEs unless its GPU address is offset by the same 4 KiB. A guard page that comes back as a DMA segment of its own makes that lookup decline, and UVM uses the batched one. The guard page is charged to the memory budget with the part of its scatterlist that the map did not already pay for; its temporary peak (two candidate pages and both tables) is admitted first, and when that fails the buffer keeps the unpadded table. Without a guard page (every other IOMMU or domain, and smaller or THP-backed buffers) the scatterlist and the per-page fallback are unchanged. So are the charges and status codes, with one exception that applies on every platform: `sg_pad_page` and `sg_pad_charge` grow the header of `struct nv_rs_rmapi_dma_map` by 16 bytes (216 to 232 on 64-bit), the size of two page addresses, and `nv_rs_rmapi_dma_array_pages()` charges the header with the addresses behind it. A map of `512 * k + 484` or `512 * k + 485` pages (`k >= 0`, 4 KiB pages) therefore costs one budget page more than without the two fields, and with exactly the old price left it is refused with `NO_MEMORY`; every other page count costs the same. The extra page is charged because the larger record does spill into it.
- **Why**: Linux's AMD-Vi `iommu_map_nosync()` emits `NextLevel=7` (`8 KiB .. 256 KiB`) PTEs whenever a contiguous physical run matches IOVA bit 12 without reaching 512 KiB alignment; buffers exceeding Zen 3 / AMD-Vi IOTLB capacity (~32–64 MiB) suffer a -18% to -29% DMA / SM zero-copy throughput cliff. Flipping bit 12 of `(iova ^ phys)` via a 4 KiB leading guard page turns those runs into native 4 KiB IOMMU PTEs without changing any backing physical page. Runs that had the other parity can become `NextLevel=7` in turn, so padding lowers the estimated coverage but does not always remove it. The cliff was measured on one Zen 3 host; other AMD-Vi generations take the same path unmeasured.
- **Stock's likely reason** *(guess)*: Stock leaves scatterlist construction uniform across all IOMMU drivers and relies on host IOMMU policy / passthrough mode (`iommu=pt`) rather than working around AMD-Vi `NextLevel=7` IOTLB thrashing in the driver.
- **Suspect it when**: DMA addresses, single-segment IOVA bases, or non-coherent DMA sync ranges on AMD-Vi translating domains appear shifted by 4 KiB (`PAGE_SIZE`); when a large buffer mapped there holds more pages of the `memory_max` budget than an unpadded one, so that its sync index or a later allocation or map near the limit is refused; when, on any platform, an allocation or lookup of `512 * k + 484` or `512 * k + 485` pages is refused near the `memory_max` limit although what it cost without the two guard-page fields would still fit; or when the GPU maps a large system-memory buffer on an AMD host with 4 KiB PTEs although its pages are 64 KiB or 2 MiB contiguous: the shift takes the alignment those PTE sizes need.
- **Code**: `kernel-open/nvidia/rmapi_node.c` (`nv_rs_dev_has_amdv1_8k_iommu`, `nv_rs_rmapi_dma_try_pad_amdv1_sgt`, `nv_rs_rmapi_dma_sg_lead_bytes`, `struct nv_rs_dma_sg_walk`, `nv_rs_rmapi_dma_load_segments`).
- **Status**: Open.

### SD-31 — GV100 automatic internal VRAM reserve rounds to 2 MiB (`212 MiB + FB / 512`) instead of stock's exact per-heap split

- **Stock**: 580.178.04 `nv-kernel.o_binary` (`_nv043851rm`, `_nv043815rm`, `_nv043944rm`, `_nv043943rm`) [D] and Tesla V100-SXM2-32GB CUDA parity captures (`total_mem = 34,072,559,616` B, reserving `273.875 MiB` below 32 GiB) [O]. Stock computes the usable heap by subtracting dynamic instance/BAR/display reserves plus RM-internal fixed terms (`1 MiB`, `2 MiB`, `0x70000`, `120 MiB`) and a 4 KiB page-table array sized at `FB / 512` (`64 MiB` on 32 GiB, `32 MiB` on 16 GiB), plus optional `RMIncreaseRsvdMemorySizeMB`.
- **nvdriver**: When `v100_internal_vram_mb=0` (default), `default_gv100_internal_reserve_mb` reserves `212 MiB + FB / 512` rounded up to an even MiB and clamped to `192..=1024 MiB` (`276 MiB` on 32 GiB -> `total_mem = 34,070,331,392` B, `2.125 MiB` more reserved than stock; `244 MiB` on 16 GiB). Explicit non-zero `v100_internal_vram_mb` overrides the automatic reserve within `192..=1024 MiB` (even-MiB rounded).
- **Why**: Keeps the GV100 user heap ceiling 2 MiB-aligned for BAR1 2 MiB huge-page identity mapping while matching stock's `FB / 512` scaling within `~2 MiB` (eliminating `236 MiB` of the prior `512 MiB` fixed-reserve gap on 32 GiB V100s) without reproducing every sub-MiB dynamic RM-internal carve-out.
- **Stock's likely reason**: Guess: stock tracks each RM-internal allocation (BAR/instance/display/page-table heap splits) individually and exposes exact 64 KiB-granular heap bounds rather than reserving one 2 MiB-aligned top window.
- **Suspect it when**: `CU_DEVICE_ATTRIBUTE_TOTAL_MEMORY` or `nvidia-smi` `memory.reserved` on a GV100 differs from stock 580.178.04 by `~2.125 MiB` on 32 GiB (`34,070,331,392` vs `34,072,559,616` B) or `~2 MiB` on 16 GiB, or when a heavy context-count workload exhausts the top internal allocator window (recoverable via `v100_internal_vram_mb=512`).
- **Code**: `src/nvidia/src/mmu/vram.rs` (`GV100_INTERNAL_RESERVE_MB_BASE`, `GV100_INTERNAL_RESERVE_MB_DEFAULT`, `default_gv100_internal_reserve_mb`, `gv100_vram_window_with_reserve`, comment `stock divergence SD-31`).
- **Status**: Open.

### SD-50: a CE scrub push is cut into other pieces than stock's
- **Stock:** 580.178.04 `ceutilsMemset_IMPL` (`kernel/gpu/mem_mgr/ce_utils.c:557-681`, `_nv019134rm` in
  `nv-kernel.o_binary`) launches up to `0xffffffff` bytes at a time with 1-byte remap elements. Each launch has
  its own GPFIFO entry, which ends in a host semaphore release (`channelAddHostSema`, `RELEASE_WFI_DIS`) that
  only frees the entry. The finish payload is released once, by the last launch of the memset. On Hopper and
  later, a fast-scrubber channel uses `MEMORY_SCRUB_ENABLE` launches instead (`channelFillPbFastScrub`).
- **nvdriver:** one GPFIFO entry holds a push of up to 1 GiB: launches of up to 512 MiB with 16-byte elements or
  256 MiB with 8-byte or 1-byte ones, and a 1-byte tail. Every push releases its own payload on its last launch.
  There is no host semaphore; a push slot is reused once its payload has been seen. The fast scrubber is not used.
- **Not a divergence:** the completion rule. Launches before the last are `PIPELINED` without flush or semaphore
  (`LAUNCH_DMA` `0x04002581`), the last one adds the SYS flush and the one-word release (`0x0400258d`), and a
  payload counts as completion of everything before it. The words are the same bits as stock's
  (`tools/generate_ce_scrub_oracle.py`). Stock's UVM also puts several pipelined memsets in one push behind one
  final SYS-flushed release (`uvm_va_block.c:2865-2888`).
- **Why:** the cut is the one nvdriver's CE scrubber already used; the change to pipelined launches kept it. Capping
  a launch at 256 or 512 MiB and a push at 1 GiB keeps each submission short.
- **Stock's likely reason:** guess: byte elements need no alignment or tail handling, and one launch per entry lets
  one push-buffer block size fit every CeUtils operation.
- **Suspect it when:** VRAM handed out after a scrub is not zero, above all at a 256 or 512 MiB boundary, in the
  last 1 to 15 bytes, or in a range that does not start on 16 bytes; or a scrub times out on Hopper or later.
- **Code:** `src/nvidia/src/gpu/gv100_ce_scrub.rs` (`encode_phys_memset_zero_push_pipelined`, comment
  `stock divergence SD-50`), `src/nvidia/kernel/ga10x_scrub.rs` (`encode_scrub_push`).
- **Status:** open. A readback right after the payload was observed found no uncleared word on TU106 (GSP-RM 580.178.04)
  and AD102 (GSP-RM 620.85.02), 2026-12-22, PR #2165. It sampled `submit_range` pushes; other chips were not tested.

### SD-79: a DMA segment that is not made of whole pages below 2^64 is refused
- **Stock:** `nv_load_dma_map_scatterlist` (580.178.04 `nv-dma.c:298-324`) reads one address per page from every DMA
  segment and checks neither its alignment nor its end.
- **nvdriver:** `nv_rs_rmapi_dma_span_base` accepts a segment only if it starts on a page and its end fits in 64 bits.
  `nv_rs_rmapi_dma_load_segments` also refuses one that is empty or ends inside a page. A scatterlist with a refused
  segment is unmapped and the pages are mapped one by one; if it had the guard page of SD-26, it is first mapped again
  without that page. A lookup that meets a refused address returns `INVALID_ADDRESS`.
- **Why:** a PTE cannot hold an unaligned address, and a sum that wraps would point the GPU at the wrong memory.
- **Stock's likely reason:** guess: the kernel's DMA API returns page-aligned segments for page-aligned memory, so the
  case does not occur.
- **Suspect it when:** mapping system memory fails with `INVALID_ADDRESS` (0x1e), or an allocation that should have one
  DMA segment is mapped page by page.
- **Code:** `kernel-open/nvidia/rmapi_node.c` (`nv_rs_rmapi_dma_span_base`, `nv_rs_rmapi_dma_load_segments`, comment
  `stock divergence SD-79`).
- **Status:** open.

### SD-52: some UVM page table entries do not have stock's PTE kind
- **Stock**: From Turing on UVM writes GENERIC_MEMORY (6) in every entry of its own, for system, video and peer memory
  (`make_pte_turing`, 580.178.04 `uvm_turing_mmu.c:32-106`; `make_pte_hopper`, `uvm_hopper_mmu.c:174-200`). An external
  mapping gets the kind of its memory object, also through a peer aperture (`nvGpuOpsBuildExternalAllocPtes`,
  `nv_gpu_ops.c:3934-3956`), and only the default kind is translated for the mapping GPU
  (`memmgrGetHwPteKindFromSwPteKind_TU102`, `mem_mgr_tu102.c:524-536`). Pinned user memory records the kind of its layout
  (`os_desc_mem.c:257-270`). An MMU version 3 entry (Hopper and later) has four bits for the kind. For a larger one
  stock writes a valid entry with the low four bits: `nvFieldSet32` does not mask the value (`field_desc.h:275`), and
  the address written later (`nv_gpu_ops.c:4012`, then `:4227`) replaces the bits above the field. This is read from the
  source, not observed.
- **nvdriver**:
  - UVM's own system memory entries (managed memory, semaphore pools) have kind 0 (pitch), also from Turing on.
  - External mappings of a peer GPU's video memory have kind 0 on every GPU, whatever the object recorded.
  - Pinned user memory records no kind: a block linear (before Turing) or depth/stencil layout gets the default kind.
  - Integrated UVM turns the 0xfe of a block linear object of a GPU before Turing into 6 when a Turing or later GPU maps
    it. Stock, and the bridge for the stock `nvidia-uvm.ko`, leave 0xfe.
  - Integrated UVM writes an empty entry for a kind above 0xf (most depth/stencil kinds from before Turing, such as
    0x11) when a GPU with MMU version 3 maps the object. The map call still returns OK, and access faults as unmapped.
- **Why**: the first three are older than the change that made external mappings use the object's kind, which left them
  alone. The other two come from the leaf writers, which translate Volta's kinds for all entries; `from_v2_pte` drops an
  entry whose kind does not fit, so that access faults instead of using another kind (0x11 would become 1, Z16).
- **Stock's likely reason**: "NV_MMU_PTE_KIND_PITCH no longer exists" from Turing on (comment in `uvm_turing_mmu.c`).
- **Suspect it when**: a kind violation (Xid 13 "2D KIND Violation") or wrong contents show up for block linear or depth
  access to managed, peer or pinned user memory; integrated UVM and the bridge differ for memory of a Volta that a
  Turing or later GPU maps; or a Hopper or later GPU faults on depth/stencil memory of a GPU before Turing although the
  map call succeeded.
- **Code**: `src/nvidia/kernel/uvm_node.rs` (`map_page_4k`, `map_external`, `map_peer_bar1`, the semaphore pool and 2 MiB
  managed mappings), `src/nvidia/src/uvm/managed.rs` (`make_sys_pte`), `src/nvidia/kernel/uvm_interface_ffi.rs`
  (`nv_rs_uvm_iface_get_external_alloc_ptes`), `src/nvidia/kernel/rmapi_node.rs` (`lookup_memory`),
  `src/nvidia/kernel/gsp_route.rs` (`ga10x_kind`), `src/nvidia/src/uvm/mmu_v3.rs` (`from_v2_pte`).
- **Status**: open.

### SD-34: a CPU mmap places a dma-buf export into BAR1 and holds it
- **Stock:** on a GPU without static BAR1 (`kbusIsStaticBar1Enabled` false) only `nv_dma_buf_map` places an export
  into BAR1 (580.178.04 `nv-dmabuf.c:1089-1096`), and the last unmap releases it. `nv_dma_buf_mmap` (`:1230`) maps
  whatever an importer's map left placed; with nothing placed it fails with `-EINVAL` ("Could not find first map
  page"). A VMA does not keep the placement. A failed importer map reaches the importer as `-ENOMEM`.
- **nvdriver:** the first importer map or the first CPU mmap places the export, each map and each VMA holds the
  placement, and the last of them releases it. A failure says why: `-ENOSPC` for a full dynamic window, `-ENOMEM` for
  host memory, `-ENODEV` once the runtime or GPU is gone.
- **Why:** a CPU mapping has to work without an importer, and must not outlive the BAR1 range it points to.
- **Stock's likely reason:** guess: mmap of such an export was added for the static BAR1 case.
- **Suspect it when:** BAR1 stays in use while no importer has the buffer mapped (a VMA still holds it), or an mmap
  that fails on stock works here.
- **Code:** `kernel-open/nvidia/dmabuf_p2p.c` (`nv_rs_dmabuf_bar1_get_locked`, `nv_rs_dmabuf_mmap`).
- **Status:** open.

## UVM

### SD-90: a managed VMA split that Linux rolls back is undone in the range tables

- **Stock**: 580.178.04 `kernel-open/nvidia-uvm/uvm.c` [A]. `uvm_vm_open_managed` splits the VA range and points the
  ranges of the new VMA at its `vma_wrapper`. Linux 6.1 and 6.2 `__split_vma()` (`mm/mmap.c`) can fail after that:
  `vma_adjust()` returns `-ENOMEM` from `mas_preallocate()`, and `.close` runs on the new VMA with
  `vm_start == vm_end`. `uvm_destroy_vma_managed` then finds no range in the empty VMA and only frees the wrapper. The
  split stays, and the ranges of the new half still point at the freed wrapper. Linux 6.3 and later preallocates before
  `.open` and has no failure after it.
- **nvdriver**: `nv_rs_uvm_vma_close` takes an empty VMA as this rollback and calls `nv_rs_uvm_file_vma_unsplit` with
  the boundary that `.open` split. The upper ranges return to the original VMA, the two VA ranges become one unless
  their policies differ (a policy call before or after `.open`), and the two backing slots become one. If there is no
  memory for the joined backing pointer array, the two backing slots stay; every user of that table accepts them.
- **Why**: the VA range table has a fixed size here, stock's range tree does not. Left-over splits would fill it, and a
  later split of a valid mapping would then disable that mapping.
- **Stock's likely reason**: Guess: the rollback close was not considered; extra ranges under one VMA are normal for
  stock ("There can be multiple ranges under the vma already").
- **Suspect it when**: on Linux 6.1 or 6.2, after `mprotect` or `munmap` failed with `ENOMEM` on a managed mapping,
  that mapping loses a policy boundary, or its VA ranges differ from the ones stock reports.
- **Code**: `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_vma_close`), `src/nvidia/kernel/uvm_node.rs`
  (`nv_rs_uvm_file_vma_unsplit`, comment `stock divergence SD-90`), `src/nvidia/src/uvm/va_space.rs` (`join_managed`).
- **Status**: Open.

### SD-81: the managed ranges of a dying process stay until the file closes

- **Stock**: 580.178.04 `kernel-open/nvidia-uvm/uvm.c` [A]. `uvm_vm_close_managed` runs from `exit_mmap()` with
  `current->mm == NULL`. With `UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE` it makes the ranges zombies
  (`uvm_va_range_zombify`): they stay until `UVM_CLEAN_UP_ZOMBIE_RESOURCES` or the file close. Without that flag it stops
  all user channels of the VA space first and then destroys the ranges. `uvm_destroy_vma_semaphore_pool` only unmaps the
  pool from the CPU. 620.73.04 `uvm.c` [A]: when the VA space has an mm (`UVM_MM_INITIALIZE`), the mm file holds a user
  reference on it. `exit_mmap()` then runs from the `mmput()` in `uvm_release_mm`, after `uvm_va_space_mm_shutdown` has
  stopped and detached the channels, and the ranges are destroyed there as well.
- **nvdriver**: `nv_rs_uvm_vma_close` takes `mm_users == 0` as `exit_mmap()` (process exit, or the old mm of an
  `exec`) and never stops channels there. The managed ranges and their pages stay in both modes, split halves included.
  With an mm file (6xx profile, or a process that negotiated RM 610 or later) `exit_mmap()` runs after
  `VaSpace::mm_shutdown` has stopped the channels, as in stock, but the ranges still stay until the VA-space file closes.
  `nv_rs_uvm_file_release` stops the channels first and then frees each range once. Pages that a page tree with an
  unconfirmed channel stop maps (`TreeHold::Kept`) stay until that tree goes, at GPU removal or module unload. Pages
  whose TLB invalidate was not confirmed stay until a later one of the drain succeeds (`drain_deferred_tlb_and_frees`).
  `UVM_CLEAN_UP_ZOMBIE_RESOURCES` frees nothing. Semaphore pools are as in stock.
- **Why**: without an mm file (580 behaviour, or `UVM_MM_INITIALIZE` never called) the files of a killed process are
  still open in `exit_mmap()` and its channels may still run, so unmapping its managed pages there logged an Xid 31.
  Stopping channels needs the RM node lock, which is taken before `nv_rs_uvm_lock` and not under `mmap_lock`. With an mm
  file the channels are stopped by then, unless a stop was not confirmed; the same rule covers both cases.
- **Stock's likely reason**: the comment in `uvm_vm_close_managed` says the channels are stopped "to avoid spurious MMU
  faults in the system log". Guess: the ranges then go at once because nothing can use them any more.
- **Suspect it when**: a process shares its `/dev/nvidia-uvm` file and dies (or calls `exec` with the file still open),
  and its managed memory is not returned, or `mmap` at one of its addresses in another process fails with `EADDRINUSE`
  (only in a VA space without an mm; with one, stock refuses other processes too), until the last reference to the file
  is closed. Memory that stays longer than that points to an unconfirmed channel stop
  (`src/nvidia/src/uvm/channel_stop.rs`) or, also without one, to a TLB invalidate that keeps failing. If they no longer
  fail, the flush worker may have used up its retries before: the pages then stay until something else starts a drain,
  such as a UVM ioctl or the close of a UVM file. That the whole address space of a dead process stays while another
  process holds its mm file is stock behaviour, not this entry.
- **Code**: `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_vma_close`), `src/nvidia/src/uvm/va_space.rs`
  (`KernelFile::vma_closed_range`), both with the comment `stock divergence SD-81`.
- **Status**: Open.

### SD-76: a semaphore pool can be mapped for the CPU only once at a time

- **Stock**: 580.178.04 `kernel-open/nvidia-uvm/uvm.c:876-880` [A]. `uvm_mmap` over an existing semaphore pool calls
  `uvm_mem_map_cpu_user`, which returns `NV_OK` without mapping anything when the pool is already mapped
  (`uvm_mem.c:839`). The second `mmap` succeeds, but its pages are not there.
- **nvdriver**: the second `mmap` fails with `EADDRINUSE` while the first CPU mapping is active. A mapping that a split or
  move has disabled does not count, even while its VMAs still exist.
- **Why**: a pool records one CPU mapping. With two of them, on a `/dev/nvidia-uvm` file that two processes share, the
  close of one would clear the record and revoke the pages of the other.
- **Stock's likely reason**: guess: the early return serves internal callers; one process cannot map a pool twice, because
  the file offset has to equal the address.
- **Suspect it when**: a process that got the file from another one fails to `mmap` a semaphore pool with `EADDRINUSE`.
- **Code**: `src/nvidia/src/uvm/va_space.rs` (`mmap_va_space`, comment `stock divergence SD-76`).
- **Status**: Open.

### SD-77: UVM mappings are wiped in a forked child from the start

- **Stock**: 580.178.04 `kernel-open/nvidia-uvm/uvm.c` [A]. `uvm_mmap` sets `VM_MIXEDMAP | VM_DONTEXPAND | VM_DONTCOPY`
  (`:835`). `VM_WIPEONFORK` is added only in the `.open` callbacks (`:607`, `:697`). A child that inherits the mapping
  after `madvise(MADV_DOFORK)` has it disabled there, which also unmaps the parent's pages; the parent maps them again.
- **nvdriver**: `nv_rs_uvm_mmap` sets `VM_WIPEONFORK` as well. The kernel then copies no page table entries to the child,
  and the parent's stay in place. The exception is a program that clears the flag with `madvise(MADV_KEEPONFORK)`, and
  `VM_DONTCOPY` with `MADV_DOFORK`, on a kernel before 6.9, which copies the entries before it calls `.open`: they are
  removed from both, as in stock, and the driver maps the parent's pages again at once. If that fails, the parent's
  mapping is disabled. For managed memory its range is closed as well; a semaphore pool stays and can be mapped again.
- **Why**: managed memory here is populated when it is mapped, not by CPU faults, so entries that a fork removes from the
  parent do not come back by themselves.
- **Stock's likely reason**: guess: its CPU fault handler maps the parent's pages again on the next access, so it does
  not need the flag from the start.
- **Suspect it when**: `/proc/<pid>/smaps` shows the flag `wf` on a UVM mapping, `madvise` on it behaves differently
  from stock, or, before 6.9, a parent gets `SIGBUS` on managed memory after a fork with both flags cleared.
- **Code**: `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_mmap`, comment `stock divergence SD-77`;
  `nv_rs_uvm_disable_forked_vma`).
- **Status**: Open.

### SD-78: writable CPU entries of UVM memory are created dirty

- **Stock**: 580.178.04 `kernel-open/nvidia-uvm/uvm_va_block.c` (`uvm_cpu_insert_page`) [A] inserts with plain
  `vm_get_page_prot()`. The CPU sets the dirty bit at the first write to each page.
- **nvdriver**: on x86, `nv_rs_uvm_page_prot` adds `_PAGE_DIRTY` to a writable protection. #1554 introduced it.
- **Why**: it saves the hardware update of the dirty bit at the first write to each page.
- **Stock's likely reason**: guess: stock enters its fault handler for the first access anyway, so the bit costs little.
- **Suspect it when**: `/proc/<pid>/smaps` counts UVM pages as dirty that were never written, or `pfn_pte()` warns about a
  dirty entry without write permission.
- **Code**: `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_page_prot`, comment `stock divergence SD-78`).
- **Status**: Open.

## GSP

### SD-55: DMA buffers never start at an address that looks like a failed register read

- **Stock:** 580.178.04 and 620.85.02 write the address of the LibOS arguments to the GSP falcon's `MAILBOX0/1`
  (`kgspProgramLibosBootArgsAddr_TU102`, `kernel_gsp_tu102.c:363` in 580, `:239` in 620) and that of the WPR metadata
  to SEC2's (`kgspExecuteBooterLoad_TU102`) without looking at the value. nouveau does the same.
- **nvdriver:** `nv_rs_dma_allocate` refuses a coherent buffer whose address has the low 32 bits
  `0xbad00000`-`0xbadfffff`, holds it, allocates again and then frees the refused ones. The window is
  `FLCN_BAR0_PRIV_PRI_ERROR_CODE`/`_MASK` (`flcnretval.h`), which contains `FLCN_CSB_PRIV_PRI_ERROR_CODE`
  (`0xbadfXXXX`). It gives up with `-ENOMEM` when memory runs out or after as many buffers as fit in 1 MiB, plus one;
  with the 32-bit coherent mask of a PCI GPU the second case cannot happen. This covers every buffer of that adapter,
  not only the ones whose address goes into a register. Only the start address is checked. Streaming mappings and the
  buffers of `gsp_dma_adapter.c` are not covered; their addresses reach the firmware through memory.
- **Why:** one boot of an RTX 2080 (TU104, 580.178.04 firmware) had the LibOS arguments at `0xbadfd000`. Booter Load
  ended with mailbox `0x15`, Booter Unload too, and the card needed a reboot. In the other 122 recorded boots
  Booter Load succeeded, none had such an address. The likely cause is that Booter reads `MAILBOX0` and takes the
  value for a failed read. Not proven: the Booter images are encrypted, the meaning of `0x15` is not known, and the
  address was not forced on hardware.
- **Stock's likely reason:** Guess: nobody noticed. Few boots get such an address.
- **Suspect it when:** a boot fails with `-ENOMEM` and dmesg shows `no DMA buffer of ... outside 0xbadXXXXX`. On a
  stock driver: Booter fails once with `0x15` and the next boot after a reboot works.
- **Code:** `kernel-open/nvidia/dma_adapter.c` (`dma_alloc_outside_pri_error`).
- **Status:** open.

### SD-40: giving GSP-RM up after three unanswered requests does less than stock

- **Stock**: `_kgspRpcRecvPoll` (580.178.04 `kernel_gsp.c`; `kgspRecvPoll_IMPL` in 615.71.09 and 620.85.02). The third
  RPC timeout marks the GPU for reset, sets `bFatalError`, so that every later RPC fails at once with
  `NV_ERR_RESET_REQUIRED`, and halts the GSP core for a register dump (`kflcnCoreDumpDestructive`). Every logged
  timeout (580.178.04), or the last one (615.71.09+), posts `NV2080_NOTIFIERS_GPU_UNAVAILABLE`. 615.71.09+ reads the
  limit from `RmGspRpcTimeoutGpuResetThreshold` and can switch the reaction off with `RmGspStallDetection`
  (on by default).
- **nvdriver**: the same count, mark and refusal, but no core dump, no `GPU_UNAVAILABLE` event and neither registry
  key. The mark is written only on chips with `gpuWritePBusScratch_TU102` (not GB10x and later). The count starts
  again when GSP-RM is booted again; stock keeps it as long as the `OBJRPC` lives.
- **Why**: this is the part that ends the 10 s wait of each later request under the RM API lock.
- **Stock's likely reason**: (guess) the dump and the event serve bug reports and monitoring tools.
- **Suspect it when**: a monitoring tool does not learn that GSP-RM died, or either registry key has no effect.
- **Code**: `Ga10xGsp::rpc_timed_out` in `src/nvidia/kernel/ga10x_gsp.rs`.
- **Status**: Open.

### SD-93: with `ga10x_gsp=0`, MAP_MEMORY_DMA is forwarded to GSP-RM

- **Stock:** on a GSP GPU, CPU-RM writes the page tables itself (`virtmemMapTo_IMPL`). It sends the RPC
  `MAP_MEMORY_DMA` only when the split VA space management is off (580.178.04 `inc/kernel/vgpu/rpc.h:154`), and it is
  on unless `RMSplitVasMgmtServerClientRm` says otherwise (`gpu_registry.c:171-182`). CPU-RM applies `flags2` (GPU
  cache snoop) and checks `kindOverride` before it maps. The 580 RPC carries neither. The 620 RPC
  (`rpcMapMemoryDma_v2C_05`) carries the PTE kind at 0x24.
- **nvdriver:** the older session path (`gsp_bringup::forward_escape`, only with `ga10x_gsp=0`) sends the RPC in the
  580 layout for each `NV_ESC_RM_MAP_MEMORY_DMA`. `flags2` and `kindOverride` are dropped without an error, also with
  `gsp_abi=620`. `NV_ESC_RM_UNMAP_MEMORY_DMA` (`0x58`) is not forwarded: GSP-RM keeps such a mapping until its objects
  are freed. The default path (`gsp_route.rs`) maps on the CPU side as stock does.
- **Why:** that path passes a session's RM calls on to GSP-RM instead of doing CPU-RM's part of them.
- **Stock's likely reason:** guess: CPU-RM owns the client's page tables, so a map needs no round trip.
- **Suspect it when:** with `ga10x_gsp=0`, a map is refused by GSP-RM, or a mapping that asks for a PTE kind or a snoop
  mode shows corrupt data.
- **Code:** `src/nvidia/kernel/gsp_bringup.rs` (`forward_escape`, `0x57`).
- **Status:** open.

## PCIe

### SD-63 — a failed PEX lane-counter read returns its error instead of OK

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv057450rm` (`0x6272d10`) returns `0x56` without `OBJBIF`, and
  otherwise `_nv017526rm` (`0x6278700`, bound at `OBJBIF+0x418` on all 12 tags GM107..GV100) reads `0x8d400`,
  `0x8d40c`, `0x8d410`, `0x8d414` and `0x8d418` through `_nv053907rm` and returns 0 whatever those reads did.
  `_nv053907rm` hands back a value, not a status: a missing register object gives the value `0xd0d0d0d0`
  (`_nv015884rm`), and a failed access leaves the value word it returns.
- **nvdriver**: `pex_lane_counters` stops at the first failed checked BAR0 read (`nv_rs_pci_read32` answers
  `-ENODEV` for a removed GPU) and returns that status; the parameter block keeps the caller's bytes.
- **Why**: the checked read tells "the GPU is gone" apart from a counter value, and the value stock's helper
  stores for the same failure is not established. Returning OK would report a reading that was never taken.
- **Stock's likely reason**: Guess: stock's register accessor reports a failure by logging and returning a
  value, so the control has no error to pass on.
- **Suspect it when**: `nvidia-smi pci --getErrorCounters` reports an error for the lane error field (RM
  `0x40` INVALID_STATE) on a GPU being removed, where stock would print counters.
- **Code**: `src/nvidia/src/rmapi/providers/bif.rs` (`pex_lane_counters`, comment `stock divergence SD-63`).
- **Status**: Open.

### SD-69: a PCIe error counter that cannot be read is an error, not OK

- **Stock:** `_nv057449rm` (580.178.04, `0x20801813`) reads each requested counter through `_nv017519rm` and
  `_nv017518rm`. Their read helper returns a value and no status, so the control returns 0 for each defined counter.
- **nvdriver:** `pex_counters` stops at the first read that fails and returns its status. A PRI fault word (`0xbadXXXXX`
  or all ones) gives `NOT_SUPPORTED`, but not for the four lane counters, where all ones can be a count. The fields
  of the earlier mask bits keep their values.
- **Why:** the low bits of a PRI fault word look like a count. No recorded reading shows which of these registers exist
  on each GM107 to GV100 chip.
- **Stock's likely reason:** guess: the register access of stock reports a fault in the log only.
- **Suspect it when:** `nvidia-smi -q` or an NVML client shows N/A for a PCIe error counter where stock shows a
  number.
- **Code:** `src/nvidia/src/rmapi/providers/bif.rs` (`pex_counters`).
- **Status:** open.

## Timer

### SD-71: a GPU time that cannot be read is an error, not OK

- **Stock:** `subdeviceCtrlCmdTimerGetTime_IMPL` (580.178.04 `subdevice_ctrl_timer_kernel.c`, `0x20800403`) ignores the
  status of `tmrGetCurrentTime` and returns OK. The time is then ~0 for a lost GPU or a GPU in reset. When TIME_0 has
  bad low bits three times, `tmrGetTimeEx_GM107` starts PTIMER again and the time is 0.
- **nvdriver:** the control returns `GPU_IS_LOST` for a failed read, and `INVALID_STATE` for bad TIME_0 bits or a high
  word that does not settle in eight tries. A pre-GSP GPU without an active engine has no PTIMER access and gets
  `NOT_SUPPORTED`. The time is ~0 in each case. PTIMER is not started again. This applies to a pre-GSP GPU and to the
  default GSP path (`gsp_route.rs`). The older session path (`gsp_bringup::forward_escape`, for example with
  `ga10x_gsp=0`) sends the control to GSP-RM.
- **Why:** a caller cannot tell ~0 or 0 with OK from a time.
- **Stock's likely reason:** guess: the wrapper has always returned OK, and its callers do not check the time.
- **Suspect it when:** a program that asks for the GPU time gets RM status `0xf` or `0x40`, or `0x56` on a pre-GSP GPU
  that is not active.
- **Code:** `src/nvidia/src/rmapi/providers/tmr.rs`, `src/nvidia/src/rmapi/gpu.rs`, `src/nvidia/kernel/gsp_route.rs`.
- **Status:** open.

### SD-72: TIMER_SCHEDULE is refused

- **Stock:** `subdeviceCtrlCmdTimerSchedule_IMPL` (580.178.04 `subdevice_ctrl_timer_kernel.c`, `0x20800401`) runs in
  CPU-RM, also on a GSP GPU (flags `0x8`, no `ROUTE_TO_PHYSICAL`). It starts an OS timer that calls the client's
  `NV2080_NOTIFIERS_TIMER` event one time. Without a kernel callback event on the subdevice, or when a timer is already
  scheduled, it returns `INVALID_STATE`.
- **nvdriver:** the control returns `NOT_SUPPORTED` and does not change the parameters. The default GSP path
  (`gsp_route.rs`) does not send it to GSP-RM. The older session path (`gsp_bringup::forward_escape`, for example with
  `ga10x_gsp=0`) does.
- **Why:** nvdriver has no timer that notifies this event. An OK would report a callback that never comes.
- **Stock's likely reason:** none needed; stock implements the control.
- **Suspect it when:** a kernel client that schedules a subdevice timer gets RM status `0x56`, or waits for a
  `NV2080_NOTIFIERS_TIMER` event.
- **Code:** `src/nvidia/kernel/gsp_route.rs` (`0x2080_0401`), `src/nvidia/src/rmapi/ctrl_ext7.rs` (`CMD_SUBDEV_0401`).
- **Status:** open.

## System sleep and teardown

### SD-48: system sleep ends the programs' GPU work instead of saving it

- **Stock**: `gpuPowerManagementEnter` (580.178.04 `gpu_suspend.c`) unloads the state with `GPU_STATE_FLAGS_PRESERVING`
  and sends `UNLOADING_GUEST_DRIVER` with `bInPMTransition` 1. GSP-RM's state and the driver's own video memory are
  saved, and the channels exist again after the resume. The contents of ordinary client video memory are not kept by
  default in 580.178.04; 620.85.02 keeps them.
- **nvdriver**: a full teardown. Every program's channel gets `ROBUST_CHANNEL_PREEMPTIVE_REMOVAL` (45) in its error
  notifier and its listeners are woken, then GSP-RM's clients are freed, then GSP-RM is unloaded with `bInPMTransition`
  0. After the resume GSP-RM boots anew: OpenGL reports a guilty reset, CUDA returns an error, programs must start over.
  A busy notifier (an overlapping DMA unmap) is waited for at most 100 ms over all channels (`RC_ALL_BUSY_MS`); then
  the channel's listeners are woken without an error code. In normal operation the wait has no limit (SD-32).
- **Why**: nothing saves GSP-RM's state or the video memory yet.
- **Stock's likely reason**: users expect their programs to survive a sleep.
- **Suspect it when**: a program loses its GPU context or stops with Xid 45 in its notifiers after a system sleep.
- **Code**: `gsp_route::fail_channels`, `gsp_route::free_firmware_clients`, called by `Ga10xGpu::teardown`.
- **Status**: Open.

### SD-56: programs are told of a lost GPU only on the quarantine paths, and not all of them

- **Stock**: `osHandleGpuLost` (580.178.04 `osinit.c`) runs wherever a register read finds the GPU gone. It logs
  Xid 79, posts `GPU_UNAVAILABLE` to the subdevices, writes `ROBUST_CHANNEL_GPU_HAS_FALLEN_OFF_THE_BUS` to every
  channel and wakes its listeners, whether the write worked or not. Callbacks of kernel clients run at once.
- **nvdriver**: the same notifications (`ChannelsEnd::Lost`), with these differences:
  - only where a lost GPU is quarantined: it was lost during a suspend, was found removed or revoked when the runtime
    ends, or had a PCIe error while its diagnostic node was open. An ordinary frozen PCIe error goes through the normal
    teardown: code 45, with access to the GPU;
  - no Xid 79 line;
  - a notifier in video memory is not written; the channel's listeners are woken all the same;
  - the driver's own copy channels (`uvm_kchan`, `ga10x_scrub`) get no code: nothing reads their notifiers, and a
    quarantined GPU takes no more work;
  - callbacks of kernel clients are queued, and normally dropped with the GPU's event state before they run;
  - a busy notifier is waited for as in SD-48: at most 100 ms over all channels, then the listeners are woken without
    an error code.
- **Why**: the quarantine is the one place that knows of the loss and may not touch the GPU; callbacks cannot run under
  the RM API node lock, which it holds.
- **Stock's likely reason**: every program should hear of the loss as soon as anything notices it.
- **Suspect it when**: a program hangs, or reports Xid 45, after its GPU fell off the bus.
- **Code**: `gsp_route::fail_channels`, `ga10x_objects::write_notifier_slot`, `Ga10xGpu::quarantine_skipped_teardown`.
- **Status**: Open.

### SD-83: runtime D3 is opt-in and works only while no client has the GPU open

- **Stock**: `NVreg_DynamicPowerManagement` defaults to 3: the GPU powers down after a period of inactivity on Ampere or
  later notebooks (mode 2, fine-grained), and never elsewhere. Mode 1 (coarse-grained) powers it down while it is not
  initialized (580.178.04 `nv-reg.h:617-638`, `:969`). In mode 2 clients stay open: their video memory is kept in
  self-refresh or saved to system memory (`nv-reg.h:640-654`).
- **nvdriver**: `rtd3_enable=1` (default 0) allows runtime PM at probe, with an autosuspend delay of `rtd3_delay_ms`
  (default 500). Every open of a device node, kernel open and exported dma-buf keeps the GPU in D0, so it suspends only
  without a client, as stock's mode 1, and `power` reports `Enabled (coarse-grained)` as stock does for that mode
  (`dynamic-power.c:2779-2786`). The suspend stops the runtime worker and, as stock, leaves the choice of D3cold or
  D3hot to the PCI core. A GV100 that was opened stays in D0: its parked runtime worker holds the operation lock that
  the suspend needs. `NVreg_DynamicPowerManagement` has no effect.
- **Why**: a runtime suspend forgets that the client heap is zeroed, so each resume zeroes all of it again (~95 GiB on
  GB202). That is too much to do by default, and mode 2 needs a video memory save or self-refresh that is not wired.
- **Stock's likely reason**: guess: an idle notebook GPU costs battery life, and applications such as a compositor keep
  the GPU open for the whole session.
- **Suspect it when**: a GPU stays in D0 at idle (`rtd3_enable` is 0, a program still has it open, or it is a GV100), or
  the first open after an idle time is slow with `rtd3_enable=1`.
- **Code**: `rtd3_enable` and `nv_rs_probe` in `kernel-open/nvidia/pci_driver.c` (comment `stock divergence SD-83`),
  `nv_rs_pci_pm_hold_acquire` in `pci_adapter.c`.
- **Status**: Open.

## DisplayPort link training

### SD-19: SET_MANUAL_DISPLAYPORT is not sent when a DP connector is probed
- **Stock:** `EvoMainLink`'s constructor (`dp_evoadapter.cpp:159-165`, 620.73.04) sends
  `NV0073_CTRL_CMD_DP_SET_MANUAL_DISPLAYPORT` (0x00731365, subdevice only) once per link so RM hands off the
  DisplayPort hardware.
- **nvdriver:** does not send it at probe unless `dp_manual_at_init=1` (default 0). The DSC path still sends it
  when a mode actually needs manual watermarks. Virtual fallback connectors are not probed as sinks.
- **Why:** the control latches manual DP for the whole GPU and disables RM's automatic UHBR/watermark path.
  Shipping it on by default would change every SST mode, not only the 4K120 failure under investigation.
- **Stock's likely reason:** DPLib owns link training from the moment the link object exists.
- **Suspect it when:** a mode that stock trains with manual watermarks is left on RM auto-watermarks; dmesg has
  no `DP_SET_MANUAL_DISPLAYPORT` at probe. Set `dp_manual_at_init=1` to send it at probe as stock does. It is still
  skipped, with the warning `skip SET_MANUAL_DISPLAYPORT at probe`, while any head is active or has detach or
  disable cleanup pending, so load the module with that setting rather than changing it on a running desktop.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_query_connectors`, `dp_manual_at_init`).
- **Status:** open.

### SD-20: DP_NOTIFY_LT does not bracket training
- **Stock:** 620 `EvoMainLink::train` (`dp_evoadapter.cpp` ~1446 and ~1676) sends
  `NV0073_CTRL_CMD_DP_NOTIFY_LT` (0x0073138f, 12 bytes: subdevice, displayId, `bLTInProgress` at offset 8).
  TRUE goes out before training when `link.lanes != 0`; FALSE goes out afterwards only if TRUE succeeded.
  The control is not in the 580 tree.
- **nvdriver:** sends the bracket only when `dp_notify_lt=1` (default 0) and the GMC ABI is selected
  (`NV_RS_KMS_ABI_FLAG_GMC`). A failing FALSE send is logged and does not fail the mode.
- **Why:** 580 RM does not implement the control, and whether 620's bracket changes the AUX 0x25 window is the
  live question. Default off keeps the current train sequence.
- **Stock's likely reason:** RM wants to know link training is in progress so it can hold off other DP work.
- **Suspect it when:** 620 link training behaves differently from stock around HPD or FEC and dmesg shows no
  `DP_NOTIFY_LT`. Set `dp_notify_lt=1` on a 620 GSP to match stock.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_dp_ctrl_train`, `kms_dp_notify_lt_send`).
- **Status:** open.

### SD-21: a refused DP_CTRL retries once with FALLBACK_CONFIG, at the same rate
- **Stock:** `EvoMainLink::train` (`dp_evoadapter.cpp` ~1514-1659) clears `FALLBACK_CONFIG` before each
  `DP_CTRL`, sleeps `retryTimeMs`, and stops that inner loop after success or 3 tries or `retryTimeMs == 0`.
  The outer loop then sets `FALLBACK_CONFIG` and walks `lowerConfig` / `CR_DONE_LANE`, clearing the bit again
  before the next `DP_CTRL`.
- **nvdriver:** same inner loop (up to 3 calls, sleep `retryTimeMs` only while it is non-zero). After that,
  one `DP_CTRL` with `FALLBACK_CONFIG` (bit 14) at the same bw and lanes. No `lowerConfig` walk. With
  `TRAIN_PHY_REPEATER` set, this whole sequence runs once per target, from the last of N repeaters down to the
  sink, so one training makes up to 4 * (N + 1) `DP_CTRL` calls; the first target that still fails ends it.
  Downspread bits are set when a successful `GET_CAPS` says the GPU has no downspread. `TRAIN_PHY_REPEATER` is set
  when `bIsTrainPhyRepeater` is set, both repeater counts are valid and the DPCD count equals the DFP count,
  including 0 == 0. A failed `DFP_GET_INFO` leaves the DFP count invalid and the bit clear; a failed LTTPR read
  counts as a valid DPCD count of 0, as in stock.
- **Why:** the rate ladder is a second policy on top of the retry the 0x25 window needs. Keeping the existing
  same-rate fallback preserves the host tests and the previous DSC rollback behaviour.
- **Stock's likely reason:** a sink that fails clock recovery at the requested rate can still train at a lower one.
- **Suspect it when:** stock trains a lower rate after `DP_CTRL` fails and nvdriver either succeeds at the
  original rate via bit 14 or gives up. dmesg: `DP_CTRL bw=0x.. lanes=.. refused ... retrying with fallback`.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_dp_ctrl_train`, `kms_dp_ornament_cmd`).
- **Status:** open.

### SD-22: a failed sink-cap read installs fake DPCD immediately
- **Stock:** `DPCDHALImpl::notifyHPD(true)` (`dp_configcaps.cpp:1150-1169`, 620.73.04) calls
  `parseAndReadCaps` and, while `dpcdOffline`, tries again up to 3 times. `notifyHPD(false)` reads `NV_DPCD_REV`
  (16 AUX retries) and calls `populateFakeDpcd` only when that read fails.
- **nvdriver:** probe and hotplug try the cap read once. A failed read of DPCD `0x000e` or of the 16-byte receiver
  capability block stores fake DPCD (revision 1.1, HBR3 x4, the `populateFakeDpcd` ceiling) and drops the previous
  slot. A failed DSC, FEC, UHBR or LTTPR read keeps the real rate and lanes; without the DSC and FEC bytes the sink
  counts as having no DSC. A disconnected DP display is stored as fake without an AUX read. Validation and training
  use these stored capabilities and do not read them again. Other AUX traffic remains: DPCD `0x600` (sink power)
  in the switch away from the firmware's SST mode, and the DSC and FEC enables.
- **Why:** the live failure is an AUX read that already succeeded at probe and then returns 0x25 during
  atomic_check. Re-reading there is what admitted the GPU maximum. A second or third read on the hotplug path
  can be added if the single attempt proves too eager.
- **Stock's likely reason:** some eDP and LG panels answer AUX only after HPD has settled.
- **Suspect it when:** a sink that stock trains at its real rate is trained at the fake HBR3 ceiling (or
  rejected) after one AUX failure at probe or hotplug. The caps line ends in `fake`. If a mode that
  needs DSC is rejected and the caps line says `live`, the DSC or FEC read may have failed.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_dp_refresh_sink_caps_gsp`).
- **Status:** open.

## Display

### SD-51: no SW_SET_MCLK_SWITCH around the UPDATE when a window gains or loses its surface
- **Stock:** on Turing (C57D core, C57E window) `EvoFlipTransitionWARC5` (580.178.04 `nvkms-evo3.c:4874`, 620.85.02
  `:4644-4667`) marks each window that goes from no surface to a surface or back. `UpdateWindowC3` (580.178.04
  `nvkms-evo3.c:2950-2968`, 620.85.02 `:2895-2913`) then sends the software method `NVC57E_SW_SET_MCLK_SWITCH`
  (0x02b4, `clc57esw.h`) with FALSE before that window's UPDATE and with TRUE after it. The comment there says that this
  tells RM to apply a workaround for hardware bug 2193096. The Volta, Ampere and later versions of the hook are empty.
- **nvdriver:** sends the UPDATE alone in both directions: the window-off of a head that loses its primary framebuffer
  or is detached, and the first flip after it or after a modeset.
- **Why:** not implemented yet. The method is handled by RM, not by the display engine, and nobody has checked here
  what RM does with it.
- **Stock's likely reason:** the source names only the bug number. Guess, from the method's name: a memory clock switch
  while a window starts or stops fetching can underflow the display or hang the switch.
- **Suspect it when:** a Turing GPU shows a flash, an underflow or a stuck memory clock change at the moment a screen
  gets its first framebuffer or loses it, and not during ordinary flips.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_hw_kick_window_update`).
- **Status:** open.

### SD-53: a window-off is confirmed from the armed window state, and a stuck window is not forced idle
- **Stock:** before it frees a surface, `nvEvoClearSurfaceUsage` (620.85.02 `nvkms-flip.c:1187-1215`) syncs the core
  channel and every window channel with `nvRMSyncEvoChannel`, up to 2 s each. To idle layers, `nvIdleLayerChannels`
  (`nvkms-flip.c:1078-1180`) asks RM for up to 0.5 s whether methods are pending and then forces the channel idle.
- **nvdriver:** after the window-off of a head that loses its primary framebuffer, the commit waits until the channel has
  read its methods (at least 40 ms) and until the armed surface in the window's user area is zero (at least 100 ms).
  On a timeout it returns `-ETIMEDOUT`; nvidia-drm warns, and DRM still frees the framebuffer. Until the window-off is
  confirmed or a new surface is sent, every later commit that keeps the head on without a surface waits again, cursor
  moves included: a head whose window is stuck feels frozen. A detach of the head waits for the window too, in a commit
  with the commit lock held, and goes on after a timeout (SD-89).
- **Why:** the armed state answers the question directly, without an RPC, and the methods being read does not mean that
  they took effect.
- **Stock's likely reason:** guess: one path for all channels, and a surface must never be freed while it is in use.
- **Suspect it when:** `flip commit failed (-110)` appears when a program exits or removes its framebuffer, or the screen
  shows foreign memory after it.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`nvdisp_win_wait_off`, `kms_commit_head`).
- **Status:** open.

### SD-62: a GPU with displays but no display channels is registered without connectors
- **Stock:** when the Core or a Window channel cannot be allocated, `nvAllocDevEvo` fails with
  `NVKMS_ALLOC_DEVICE_STATUS_CORE_CHANNEL_ALLOC_FAILED` (580.178.04 `nvkms-evo.c:9237`), and `nv_drm_dev_load`
  returns `-ENODEV` (`nvidia-drm-drv.c:711`). There is no DRM device.
- **nvdriver:** without the Core channel the DRM device is still registered, with its render node and without
  connectors. The firmware framebuffer keeps the console.
- **Why:** display bring-up of GPUs that run without GSP-RM is not complete, and rendering and compute work without it.
- **Stock's likely reason:** guess: stock has no GPU on which the channels are expected to fail.
- **Suspect it when:** a GPU with monitors shows no connector. dmesg: `no display channels, so displays 0x.. are not offered`.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_query_connectors`),
  `kernel-open/nvidia-drm/nvidia_rs_drm.c` (`nv_rs_drm_register_gpu`).
- **Status:** open.

### SD-88: from window class C97E on, the primary plane scans out an imported buffer with one DMA segment
- **Stock:** on a GPU with video memory, a framebuffer outside it gets no NVKMS surface (580.178.04
  `nvidia-drm-fb.c:167-169`, `236-238`), and the plane check returns `-EINVAL` (`nvidia-drm-crtc.c:1178-1181`).
- **nvdriver:** the same refusal up to Ada, and for the cursor plane on every class. From C97E (Blackwell) on, the
  primary plane shows a dma-buf with one DMA segment by its DMA address.
- **Why:** the window takes an address there instead of a context DMA, and this path existed before the refusal.
- **Stock's likely reason:** guess: system memory may not meet the display's bandwidth and latency needs.
- **Suspect it when:** a Blackwell screen underflows or shows garbage while a compositor shows another GPU's buffers.
- **Code:** `kernel-open/nvidia-drm/nvidia_rs_drm.c` (`nv_rs_import_scannable`).
- **Status:** open.

## DRM

### SD-14: the 620 explicit-sync ioctls clean up after a failed fence and accept a missing one
- **Stock:** 620.73.04 `nvidia-drm-fence.c`. When `nv_drm_semsurf_export_to_syncobj_point_ioctl` cannot create the
  fence, it leaks the `dma_fence_chain` (`:1883-1910`) and calls `dma_fence_put` on the error pointer (`:1922-1924`).
  `nv_drm_syncobj_get_syncfd_ioctl` uses the fence of a successful `drm_syncobj_find_fence` without a NULL check
  (`:1965-1977`).
- **nvdriver:** frees the chain, does not touch the error pointer, and takes an already signaled fence for NULL.
  The checks run in stock's order.
- **Why:** a leak and two invalid accesses. In stock the fence fails only when memory runs out; here also when the
  waiter registration is refused, or an earlier signal of the same context failed. NULL comes from kernels without
  `b19926d4f3a6` (5.15.0, for example), for a point that is already signaled.
- **Stock's likely reason:** guess: an oversight.
- **Suspect it when:** not expected to matter.
- **Code:** `kernel-open/nvidia-drm/nvidia_rs_drm.c` (`nv_rs_ioctl_semsurf_export_to_syncobj_point`,
  `nv_rs_ioctl_syncobj_get_syncfd`).
- **Status:** open.

### SD-95: another device's DMA-BUF attach fails for memory without system pages
- **Stock:** 580.178.04 `nvidia-drm-gem.c` sets no `.pin` in its GEM object functions, so another device's attach
  succeeds and `nv_drm_gem_prime_get_sg_table` fails when the importer maps the buffer.
- **nvdriver:** `nv_rs_gem_pin` refuses the attach. An import by the same device does not attach and still works.
- **Why:** i915 imports without mapping, so the failure otherwise comes from the importer's later GPU work.
- **Stock's likely reason:** none known.
- **Suspect it when:** another driver cannot import a video memory DMA-BUF that it never maps.
- **Code:** `kernel-open/nvidia-drm/nvidia_rs_drm.c` (`nv_rs_gem_pin`).
- **Status:** open.

### SD-89: a head is detached with two updates, the window first
- **Stock:** `nvEvoDetachConnector` (580.178.04 `nvkms-evo.c:302-347`) turns the layers of the head off (`BlankHeadEvo`,
  `:255-300`) and detaches the head in one update. `nvEvoUpdateC3` (`nvkms-evo3.c:3121`) interlocks the channels with
  `SET_INTERLOCK_FLAGS` and `SET_WINDOW_INTERLOCK_FLAGS`, so both take effect together.
- **nvdriver:** turns the window off, waits until the armed surface is zero, and then sends the core update. If there
  is no room for the window-off, or it does not take effect in time, it logs a warning and tries to detach the head all
  the same. A core channel without room still refuses that: the head stays and the commit fails. The window is off then,
  unless its own channel had no room or the window-off was not confirmed. The first takeover of a firmware head
  (`ca_sst`) does not touch the window and takes its owner away instead, so that a failed takeover can show the
  firmware's picture again. The wait has to end before the core update. In a commit it runs with the commit lock held:
  no other head can flip meanwhile, normally for up to a frame. With a stuck window it takes roughly 40 to 100 ms per
  try if the channel does not read its methods, and roughly 100 to 350 ms if it reads them but the surface stays armed.
  The last close of the device (`kms_put_device_locked`) detaches the heads that use DSC or whose detach is still
  pending. It does so without that lock, because no commit can come any more.
- **Why:** nvdriver does not interlock window and core updates yet. The head has to go off in any case, because DRM
  frees the framebuffer after the disable.
- **Stock's likely reason:** guess: no dark frame between the two steps, and the core never sees an active head without
  its window.
- **Suspect it when:** the picture goes dark a frame before the monitor turns off, another monitor stutters while one is
  turned off or changes its mode, or dmesg has `window not off before the detach`. The channels keep their interlock
  words, and nvdriver does not write those of the window. A bit that the firmware left there makes the window wait for
  another channel and is one possible reason for the warning.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_hw_detach_window`, `kms_hw_detach_head_core`).
- **Status:** open.

## RM API objects

### SD-66: a copied context DMA binds to the memory its handle names in the copy's client
- **Stock:** a context DMA can be copied (`ctxdmaCanCopy`), and the copy constructor of `ctxdmaConstruct`
  (`src/nvidia/src/kernel/mem_mgr/context_dma.c`, `RS_IS_COPY_CTOR`) takes the source's Memory object and its
  memory descriptor: the copy keeps naming the source client's memory, and depends on it.
- **nvdriver:** a copy made by `NV_ESC_RM_DUP_OBJECT` or by `NV0000_CTRL_CMD_OS_UNIX_IMPORT_OBJECTS_FROM_FD` binds, at
  copy time (for an import batch, after the batch), to the memory object its `hMemory` handle names in the copy's own
  client, or to none. With none, a channel naming the copy as its error notifier gets no notifier.
- **Why:** the notifier holds the memory's pages, and only the owning client's dependency walk frees the channels
  that use a memory object. A copy bound to another client's memory would keep its pages after that client frees it.
- **Stock's likely reason:** guess: stock's resource server tracks dependants across clients, so the source memory's
  free reaches the copy.
- **Suspect it when:** a program that received a context DMA by dup or fd import gets no error notifications (Vulkan
  `VK_ERROR_DEVICE_LOST` missing, or a hang where stock reports a fault), and the copying client has no memory object
  under the source's memory handle.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`GpuClasses::rebind_copied_context_dma`), `src/nvidia/src/rmapi/node.rs`
  (`dup_object`, `import_slot`, the import batch).
- **Status:** open.

## Failed teardown

### SD-49: memory kept after an unconfirmed GSP-RM stop, freed only by a requested reset
- **Stock:** `kgspUnloadRm_IMPL` returns the failure of `kgspTeardown_HAL`, but `kgspDestruct_IMPL` frees the boot
  arguments, logs, RPC queues and boot image whatever it was (580.178.04 `kernel_gsp.c:4319-4430`). It keeps nothing
  and has no switch.
- **nvdriver:** a teardown that cannot prove the stop keeps the DMA contexts, GSP images and GSP queues, each with a
  reference to the device and to the module (`nv_rs_retain`). Root can write the PCI address of the GPU to
  `/sys/bus/pci/drivers/nvidia_rs/release_retained`. The GPU must have no driver and no virtual functions, and must
  support FLR. The driver turns bus mastering off, resets the function by FLR (never by a bus reset), and waits up to
  4 s for the GSP falcon to halt and the GPU's own boot to complete, the two checks stock makes after an FLR
  (`gpuWaitForGfwBootComplete_TU102`, 580.178.04 `kern_gpu_tu102.c:437`, 620.85.02 `:462-498`). It frees the kept
  memory only if the function then answers with bus mastering off and no transaction pending, and BAR0 shows no sign
  of GSP-RM: WPR2 is clear (`0x1fa828` bits 31:4, `kgspIsWpr2Up_TU102`) and the GSP RISC-V core is not active
  (`kflcnIsRiscvActive_HAL`). The config checks alone prove nothing, they held before the reset too. Both states are
  logged before and after. Display buffers parked for the GPU are freed when the module unloads.
- **What the check proves:** if WPR2 was set before the reset (`before the FLR: WPR2 hi`), a clear WPR2 proves the
  reset. If it was already clear, the check is only a consistency check: it could pass although the FLR did nothing.
  The core bit covers only RISC-V mode, and copy engines, host, SEC2 and PMU are not looked at. As a second sign the
  driver sets bit 0 of `NV_PBUS_SW_SCRATCH(30)` (`0x1478`) before the FLR and logs whether the FLR cleared it (`reset
  witness: cleared`, `survived`, `could not be set`). It decides nothing: nobody has verified that an FLR clears that
  register. The bit is stock's `GPU_RESET_REQUIRED` (`gpuSetResetScratchBit_GP100`). Stock never clears it (no caller
  of `gpuUnmarkDeviceForReset`) and reports the recovery action "GPU reset" while it is set
  (`_gpuRefreshRecoveryActionInLock`, 580.178.04 `gpu.c:7007`, 620.85.02 `gpu.c:7555`), so a mark that survives is
  taken back, unless it was set before. Stock keeps the bit for out-of-band monitoring too (`kern_gpu_gp100.c`,
  comment above `gpuSetResetScratchBit_GP100`), so a management controller can see it for the length of the reset. A
  mark that was already set before the switch was used (firmware timeouts, forced shutdown) is left alone: if the FLR
  does not clear it, it stays after a successful reset, and stock then keeps asking for a reset that has already
  happened.
- **Skipped before and after the FLR:** stock prepares a reset (620.85.02, 580.178.04 has the same steps). On Turing
  it shuts NVLink down and unlinks peer-to-peer (`kbifPrepareForFullChipReset_GM107`, `kernel_bif_gm107.c:1291`), then
  clears the engines in `NV_PMC_ENABLE`, among them graphics, copy, host, PMU, display and SEC2
  (`kernel_bif_tu102.c:670-697`, `:734-755`; also `kbifDoFullChipReset_GP10X`, `kernel_bif_gp10X.c:73-81`). For Ampere
  and Ada it says that an FLR needs no preparation besides NVLink unless peer-to-peer is in use
  (`kernel_bif_ga100.c:438-446`). After the FLR it clears the outstanding downstream read counter on Ampere and Ada
  (`kernel_bif_ga100.c:670`; a stub on Turing); no open code reads that counter. If the FLR fails it falls back to a
  secondary bus reset (`kernel_bif_tu102.c:759-763`). Of all this the switch only does what stock does on Turing right
  before the trigger: bus mastering off, wait for pending transactions (`kernel_bif_tu102.c:562-584`; Linux
  `pcie_flr()` waits too).
- **Why skipped:** the engine masks would be written under firmware that may still run and owns those engines, nobody
  has tried that, and after a failed FLR the engines would stay off. NVLink and peer-to-peer need driver state that is
  gone after the unbind. The bus reset also hits the companion functions, and AGENTS.md section 2 forbids it. One bare
  FLR on an RTX 2080 with WPR2 stuck was followed by a normal boot (2026-12-16).
- **Limits:** only Turing, Ampere and Ada have a known rule for "no sign of GSP-RM"; other GPUs are refused before the
  reset, and so are a GPU whose BAR0 reads all ones and a GPU in D3hot without `No_Soft_Reset`. The companion
  functions (audio, USB, USB-C) are not checked: unbind them first (docs/INSTALL.md). A teardown worker can give up
  more memory after a release; that needs another write and another FLR. The GPU stays refused until the module is
  reloaded. Memory kept while the module already unloads is lost until the next reboot. Not freed: client and UVM
  pages given up with `nv_rs_rmapi_os_abandon_pages` (they do not pin the module), a DMA context whose PCI lease could
  not be released because its transactions never drained (`PCIe DMA quiesce failed, keeping PCI lease`), and memory
  kept for a device that was since removed from the bus and found again.
- **Why:** firmware that still runs may write to freed memory. Without the switch the pinned module needs a reboot. A
  reset at unbind or unload would be automatic, but some machines must never have a GPU reset (AGENTS.md section 2).
- **Stock's likely reason:** guess: the falcons were reset just before, so a failed unload is taken as stopped.
- **Suspect it when:** `rmmod nvidia_rs` says the module is in use after `GSP-RM not confirmed stopped`, or a GPU was
  reset without another cause (dmesg: `after the FLR: WPR2 hi`, `FLR done, N retained sets freed`). Stock or
  `nvidia-smi` reports that the GPU needs a reset after a release (dmesg: `the reset mark may still be set`, or `reset
  witness: survived` with bit 0 set in the first value). After a release the next load fails in the GPU's own boot,
  FWSEC or Booter, an engine does not start, or an NVLink peer reports errors: the skipped preparation above.
- **Code:** `kernel-open/nvidia/dma_adapter.c` (`nv_rs_retain`, `nv_rs_free_retained`),
  `kernel-open/nvidia/pci_adapter.c` (`nv_rs_pci_flr_unbound`), `kernel-open/nvidia/pci_driver.c`
  (`release_retained_store`, comment `stock divergence SD-49`), `src/nvidia/src/gpu/ga10x_gsp.rs` (`gsp_after_reset`).
- **Status:** open.

### SD-91: GR context buffers whose unmap or TLB invalidation failed are kept until the VA space retires
- **Stock:** the unmap has no result that the free could use. `shrkgrctxDetach_IMPL` unmaps the buffers when the channel
  goes (580.178.04 `kernel_graphics_context.c`, `kgrctxUnmapAssociatedCtxBuffers_IMPL`), through
  `kgraphicsUnmapCtxBuffer_IMPL` (`kernel_graphics.c:2018`) and, for the main buffer, `_kchannelClearVAList`
  (`kernel_channel.c`). Both end in `dmaUnmapBuffer_GM107` (`virt_mem_allocator_gm107.c:2904`), which drops the status
  of `vaspaceFree`. Below it `gvaspaceUnmap_IMPL` only asserts on a failed `mmuWalkUnmap` (`gpu_vaspace.c:2252`), and
  the void `kgmmuInvalidateTlb_GM107` gives up silently when the invalidation times out (`kern_gmmu_gm107.c:103`).
  `kgrctxFreeAssociatedCtxBuffers_IMPL` frees the main, PM and patch buffers with `memdescFree` once the context has no
  objects left, whatever became of the unmap.
- **nvdriver:** `tsg_release` frees a group's main, PM and patch buffer only when the unmap and the TLB invalidation
  succeeded. Otherwise it records them with the root of their VA space, in a slot reserved before they were mapped; if
  there is none, they stay on the dead TSG slot, which is not reused. `retire_vas` frees them after a confirmed
  invalidation of the root and before the root's tables are freed. Buffers of a root that never retires wait for
  `release_all`, when the GSP-RM session ends. If a failed `gr_object_alloc` cannot take its mappings back, the live
  group keeps the buffers, and the next GR object in it gets `EBUSY`.
- **Why:** after a failed unmap or invalidation the GPU may still reach the buffers through `root`, and their pages would
  go to the next allocation.
- **Stock's likely reason:** guess: the channel is off the runlist by then, so nothing uses the context's mappings, and a
  GPU whose TLB invalidation times out is expected to be reset.
- **Suspect it when:** after a failed unmap or TLB invalidation, the kernel-side video memory stays in use although the
  clients are gone (`kernel-side video memory full` in dmesg), or a new channel group or GR object is refused.
- **Code:** `src/nvidia/kernel/ga10x_objects.rs` (`UnretiredGrBacking`, `record_unretired_gr_backing`,
  `drain_unretired_gr_backing_for_root`, `Tsg::retain_gr_backing`, comments `stock divergence SD-91`).
- **Status:** open. Tested on the host only.

## VBIOS Fan 2.x admission

### SD-85 — Fan Cooler Table extent is checked before classification

- **Stock**: 580.178.04 `_nv000199rm` dispatches to `_nv013029rm`, which reads entries individually, skips non-cooler types and attempts insertion at each active entry's slot (loop at `0x2b4402`, insertion at `0x2b43f0`).
- **nvdriver**: Rejects an extent outside the PROM window before inspecting entries. A fully bounded table is confirmed passive at any count when every entry type was read successfully and none is active. A failed PROM read or a table above 32 rows with an active type returns unknown.
- **Why**: An active prefix cannot establish a valid cooler group from an oversized or truncated declaration. Confirmed passivity suppresses the legacy PWM fallback.
- **Stock's likely reason**: The stock loop constructs objects as it reads them and can report failures during the walk.
- **Suspect it when**: A truncated table or an oversized table with an active entry falls back to unclassified fan capability.
- **Code**: `src/nvidia/src/rmapi/nvml_ctrl.rs` (`PerfGroupTable::fan_coolers_built`).
- **Status**: Open.

### SD-94 — Fan Policy ROM inspection preflights the last token and entire table

- **Stock**: 580.178.04 `_nv037435rm` updates the Fan Policy pointer after successful token unpack. `_nv013030rm` walks v1 rows individually, skipping types other than 1.
- **nvdriver**: The host view requires an admissible final BIT P v2 entry and the full declared table extent before inspecting a policy. Candidates are limited to E32 slots and references. The normal stock construction and controller checks are outside this view.
- **Why**: A malformed final token or truncated declaration cannot supply an authoritative policy candidate. Keeping raw references bounded lets callers check them independently.
- **Suspect it when**: The checked host view refuses a malformed token or table whose earlier bytes contain a type-1 policy.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::gv100_fan_policy_candidates`).
- **Status**: Open.

## VBIOS thermal channel admission

### SD-91 — Thermal ROM selection requires disjoint, complete table rows

- **Stock**: 580.178.04 `_nv013051rm` normalizes short device strides to three bytes during the iteration. The extended channel and adjustment readers (`_nv000263rm`, `_nv000261rm`) advance by the declared stride and read their fixed formats individually.
- **nvdriver**: Checks the complete declared extent against the owned ROM and rejects strides smaller than the fixed row formats.
- **Why**: The slot selector must establish each row's byte span before using it as a source of GPU bounds and calibration.
- **Stock's likely reason**: The existing firmware reader checks individual format reads as objects are constructed.
- **Suspect it when**: A truncated or overlapping thermal table makes checked device-0 slot selection unavailable.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::p_v1_rows`).
- **Status**: Open.

## PMGR power policy

### SD-75 — GV100 class 0x29 SET uses initial host policy state

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv053486rm` and `_nv053533rm` serialize live policy state and client counts. `_nv051580rm` and `_nv029968rm` resolve the logical GPIO function to its lowest registered pin. `_nv053694rm` and `_nv015719rm` account for violation clients.
- **nvdriver**: Encodes initial client counts and the PMGR PWM clock from the matched boot profile and computes violation references from ROM tails. Extended type-0 SETs require the host's nonzero ordered TGP envelope capped at 1,000,000 mW. Unsupported type-0 parameters, duplicate physical pins (SD-54), and conflicting PWM modes are refused. Other layouts use the existing V100 encoder.
- **Why**: Initial SET encoding has ROM data and no live RM policy graph.
- **Stock's likely reason**: Guess: serializing live objects supports policy updates and board-specific GPIO routing.
- **Suspect it when**: Policy counts differ after reconfiguration or an extended envelope or GPIO route refuses replay.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`pwr_policy`, `pwr_policy_gpio`, `visit_pmgr_gpio`).
- **Status**: Open. The full class 0x29 payload matches all three ROM-matched stock captures.

## FIFO and PBDMA

### SD-80: a PBDMA count readback that is a PRI error addresses no PBDMA

- **Stock:** `KernelFifo+0x288` returns `0x2004 & 0xff` before the engine list exists (`_nv040335rm`, 580.178.04
  `0x0668b860`), so a PRI-error readback such as `0xbadf_5040` gives a count of `0x40`. GM107 and GM108 bind
  `_nv040334rm`, a constant 2. `_nv028346rm`/`_nv027909rm` access a PBDMA only below the count.
- **nvdriver:** `fifo::init::clear_pending_pbdma_interrupts` uses the constant 2 on GM107 and GM108 too. On the other
  chips it reads `0x2004`: a PRI-fault word addresses no PBDMA, and a count above 16 is capped at 16
  (`mmu::engine_discovery` refuses above 16). The walk also stops at a PBDMA whose `INTR_0` word is a PRI fault.
  If only `INTR_1` is a PRI fault, it is not written back and the walk goes on. Stock's accessors do not test the words.
- **Why:** the low byte of an error word is part of the error code, not a count; a walk of `0x40` or `0xff` units would
  read and write back error words at registers that may not exist.
- **Stock's likely reason:** guess: stock never expects this register read to fail.
- **Suspect it when:** a chip's `0x2004` readback is a PRI-fault word and the PBDMA interrupt clear touches no unit, or
  a chip reports more than 16 PBDMAs and units above 15 are not cleared.
- **Code:** `src/nvidia/src/fifo/init.rs` (`clear_pending_pbdma_interrupts`).
- **Status:** open.

## VBIOS BIT token admission

### SD-87 — BIT directory entries with `data_ptr == 0` are skipped

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv037435rm` (`0x262690..0x2626a8`) passes a token's raw `data_ptr` straight to `_nv060179rm` -> `_nv000068rm` (`0x24d519..0x24d54e`), which checks `data_ptr + packed_size <= image_size` without testing `data_ptr == 0`.
- **nvdriver**: Shared `BitDirHeader::find_token` skips a matching entry with `data_ptr == 0` when selecting a payload for a VBIOS slice or a checked PROM consumer. **Why**: Offset `0` of every PCI option ROM is the `0x55 0xaa` ROM header, never a valid BIT token payload; rejecting `0` prevents a zeroed/unpopulated directory pointer from aliasing the ROM header. **Stock's likely reason**: The VBIOS builder is expected to supply a populated pointer. **Suspect it when**: A synthetic or corrupted ROM places a BIT token payload at image offset `0` and both slice and PROM parsers skip it.
- **Code**: `src/nvidia/src/gpu/rom_bit.rs` (`BitDirHeader::find_token`, comment `Stock divergence SD-87`). **Status**: Open.

### SD-86 — BIT admission requires the full declared token payload

- **Stock**: `_nv037435rm` chooses an unpack format by token size. `_nv000068rm` checks the packed size of that format against the image end.
- **nvdriver**: `BitDirHeader::find_token` requires the whole declared span to fit. This treats an incomplete declaration as malformed even when the requested slot fits. **Stock's likely reason**: The format reader only needs the bytes it decodes. **Suspect it when**: A usable prefix of a truncated BIT token is skipped. **Code**: `src/nvidia/src/gpu/rom_bit.rs` (`BitDirHeader::find_token`). **Status**: Open.
- **GV100 thermal selection**: Applies SD-86 and SD-87 to the last matching P v2 entry. Stock updates the thermal fields only after unpack succeeds and retains earlier fields after a failed unpack. A later token read can replace the directory status. The thermal view rejects an inadmissible final P v2 payload so it cannot expose pointers from an earlier entry. Other checked BIT consumers retain their existing search for a usable entry.

## System memory release

### SD-70: the L2 eviction at system-memory release on Maxwell, Pascal and Volta
- **Stock:** `_memdescFreeInternal` (`src/nvidia/src/kernel/gpu/mem_mgr/mem_desc.c`) evicts a GPU-cached system-memory
  descriptor through `kmemsysCacheOp_GM200` on the owning GPU, waiting on GPU timeouts (`GPU_TIMEOUT_DEFAULT`, 4 s on
  bare-metal graphics GPUs, `ga10x_gsp.rs`), and frees the pages whatever the status. The waits are time-based:
  `_nv041575rm` (KernelMemorySystem HAL +0x120, GM107-GV100) starts one timeout for the cache operation and passes it
  to every register poll (`_nv041588rm`, polling through `_nv059505rm`); the sysmembar flush it sends first has its own
  (`_nv018613rm`).
- **nvdriver:** (1) each of the three registers (`0x70000`, `0x70010`, `0x70004`) gets its own limit of 10,000 reads
  instead of the time limit, so the limit is time under the RM API node lock, not a deadline; all three are
  always attempted, so a release whose eviction fails spends up to 30,000 BAR0 reads (when all three registers stay busy). The pages are freed
  after a timeout, as in stock, and the failure is logged. (2) With no live engine (GPU retired by
  `deactivate_runtime`) nothing is evicted and nothing is logged.
- **Why:** (1) the existing bus-flush poll is reused. (2) there is no register lease.
- **Suspect it when:** dmesg shows `sysmem release: GPU L2 eviction failed`; freeing many objects on a sick GPU is slow.
- **Code:** `src/nvidia/kernel/rmapi_engine.rs` (`evict_sysmem_from_l2`, `uflush_checked_pci`),
  `src/nvidia/src/rmapi/memory.rs` (`release`, the eviction's only caller, through the engine the
  caller holds).
- **Status:** open.
