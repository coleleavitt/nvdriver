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
  - **Strict replies:** a live voltage SET (`0x0e/0x02`) or reading (`0x0e/0x04`) counts only from a published reply that was copied to the caller in full and had a regular message frame (`pmu_exec_volt_rpc_strict`). Stock takes the status byte of any matched reply (`_nv052461rm` `0xa065ab`): a short reply leaves that byte as sent (`_nv052433rm` `0xa07828..0xa07858`), and a wrong frame number or checksum is only logged (`_nv013403rm` `0x573608..0x5736e1`, `0x5737b0..0x573818`). Symptom: the PMU VOLT log line shows `get=0x40` or `set=0x40`.
  - **Unretired SET:** while a voltage SET has no matched reply, runtime scaling uses no cached voltage and sends no second SET, and a loaded restore stays pending (`pmu_volt_transport_state`, `pmu_volt_cached_uv_eligible`). One nonblocking service pass may retire it when a late clean reply is there. A reply with a wrong frame number or checksum never retires it (SD-36), so this then lasts for the session. Symptom: clocks stay at the PWM fallback, the unload note `504d007b` appears, and the rail stays raised after unload.
  - **Measured startup raise:** `runtime_pmu_volt_init_and_scale` reads `VID0_PWM_0/1` before and after each voltage reading (`runtime_pmu_volt_sample_verified_status`). It takes the boot voltage and the raised voltage only when both PWM reads are settled and equal and agree with the PMU within one 6,250 uV step, and it reports a raise only when the lower of the two values reaches the target. Once a SET went out, a startup voltage counts as confirmed only from such a reading after the last SET; an acknowledgment alone is not enough. Symptom: no raise is reported although the log line shows `set=0x0` and a higher PWM value.
  - **Measured restore:** `runtime_pmu_volt_restore_to` takes a bracketed measurement before it sends a SET, in the same way as startup. If that one fails its check, it sends none. It takes a fresh measurement only when its SETs have reached the target, each one acknowledged, and the connection to the PMU is still usable; if no SET is needed, the first one decides. It reports success only when both values of the deciding measurement are less than one step from the target. Otherwise the retained record keeps the highest of its earlier value, the voltages sent and the valid PMU readings, also a reading whose check against the PWM fails. A PWM value counts only from a measurement that passed its check, and from the fresh one only if the connection is still usable after it. At startup, a reading is taken after the SETs only if every one was acknowledged and the connection is still usable; its PMU value then also counts if its check fails. A boot reading that fails its check is not recorded, and startup then sends no SET.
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

### SD-107 — GV100 VF status copy requires clean command retirement

- **Stock.** `_nv052433rm` reports a bad checksum or unexpected message number
  and can still finish the matched command. `_nv020035rm` describes the
  `0x50110`-byte VF status window, separate from `0x110` bytes of command scratch.
- **Ours.** The scoped VF status read requires successful retirement and a
  clean full caller reply before copying the window. An irregular matching
  reply leaves the window reserved for a clean late retirement. A failed
  retirement leaves it reserved until software teardown.
- **Why.** The host declines the copy while firmware ownership is unresolved.
- **Stock's likely reason.** Guess: one damaged frame should not stop the queue.
  `_nv013403rm` logs a wrong number or checksum, takes the next expected number
  from the received frame and reads on.
- **Suspect it when.** After an irregular VF status reply, another request is
  refused with `STATE_IN_USE`.
- **Status.** Offline transport primitive with no runtime caller. The caller
  still needs VFE admission and a stable mapping with a fresh firmware queue.
- **Code.** `src/nvidia/src/gpu/pmu_fbq.rs` (`Transport::receive`, comment
  `Stock divergences SD-36 and SD-107`).

## GSP-RM events and RC

### SD-32 — A busy error notifier holds the GPU's later RC records

- **Stock**: 580.178.04 / 615.71.09 `_kgspRpcRCTriggered` (`src/nvidia/src/kernel/gpu/gsp/kernel_gsp.c`) handles an `RC_TRIGGERED` when the message arrives: the channel lookup, the error notifier (CPU-RM writes it from 615.71.09, `krcErrorSetNotifier`), the client notifications and `gpuNotifySubDeviceEvent` run in one go, in message order. There is no "busy" outcome: the write goes to memory CPU-RM has mapped.
- **nvdriver**: The CPU-RM half runs in the event pass over a per-GPU queue (`write_rc_notifiers`, oldest first). When a notifier write finds the memory busy (an overlapping DMA unmap, `nv_rs_rmapi_os_kernel_write`), the record stays at the head with its progress, and the pass returns: the later records of the GPU wait, including those of other channels and clients whose backing is ready, and so do their client and subdevice notifications. The Xid lines wait a bounded time (`RcXidHold`), then print.
- **Why**: One order for every record. Letting a later record pass the busy head would deliver subdevice notifications out of fault order and could hand a SINGLE action to the later fault instead of the waiting one; per-channel ordering alone would not prevent that. The wait ends with the unmap that made the memory busy.
- **Stock's likely reason**: Stock has nothing to wait for: its notifier memory is mapped for CPU-RM, so the write cannot be refused.
- **Suspect it when**: A client's RC notification (error notifier, error context DMA event, `NV2080_NOTIFIERS_RC_ERROR` on a subdevice) arrives late, after another client's channel faulted while a DMA unmap of its notifier memory was in progress; when the wait outlasts the Xid hold, the trace shows `RC: error notifier still busy, Xid lines no longer wait for it`.
- **Code**: `src/nvidia/kernel/gsp_route.rs` (`write_rc_notifiers`, comment `stock divergence SD-32`), `src/nvidia/kernel/ga10x_gsp.rs` (`keep_rc_notify`, `RcXidHold`).
- **Status**: Open.

### SD-118 — The RC error list stays empty on a GPU without GSP-RM

- **Stock**: 580.178.04 keeps one list of RC errors and GPU dumps for the whole system (`_nv029075rm+0x228`: count at `+0x70`, list at `+0x78`). `NV2080_CTRL_CMD_RC_GET_ERROR_COUNT` (`0x20802205`, `_nv058613rm`) returns the count and `NV2080_CTRL_CMD_RC_GET_ERROR_V2` (`0x20802213`, `_nv058614rm`) one record. On a GPU with GSP-RM both are sent to GSP-RM.
- **nvdriver**: Prints the Xid and keeps no record. Without GSP-RM the count is always 0, and every record is absent (`outputRecordSize` 0): stock's answers before the first error. With GSP-RM both go to GSP-RM and its status is the answer, as in stock; a request that did not reach GSP-RM gets an error, never an empty list. A client that has only the MIG monitor capability is refused unless GSP-RM says that MIG is on; stock also needs a GPU instance. On the older GSP-RM route (`gsp_bringup.rs`) the MIG state is not known, so such a client is always refused. That route waits for a reply of full size: a shorter one gives `TIMEOUT`, also when it carries a refusal. There is no proof that GSP-RM sends such a short refusal.
- **Why**: A record is an NVIDIA crash dump message (`RmPrbErrorInfo_V2`), which nvdriver does not build. A count above 0 without a readable record would be worse for a client than 0.
- **Stock's likely reason**: Guess: the list is for NVIDIA's bug report tools.
- **Suspect it when**: The kernel log has an Xid of a channel error, and a tool that reads these two controls reports no error. Or a MIG monitoring tool that is not an administrator gets `INSUFFICIENT_PERMISSIONS`.
- **Code**: `src/nvidia/src/rmapi/gpu.rs` (`CMD_RC_GET_ERROR_COUNT`, comment `stock divergence SD-118`); `src/nvidia/kernel/gsp_route.rs` (`mig_is_on`); `src/nvidia/src/rmapi/node.rs` (`refuses_rc_error_info`).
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

### SD-130: a Maxwell or Pascal card that nothing initialized is refused, not initialized
- **Stock:** the first open runs the VBIOS start program (devinit) when the system firmware did not, and then reads the
  memory size. When the start fails, the open fails with `-EIO` (`rm_init_adapter failed` in `nv.c`).
- **nvdriver:** runs devinit by default only on the GTX 1070, Tesla P4 and Quadro P400, and with
  `pascal_cold_post_unverified=1` on other GP104 (not GTX 1080), GP106, GP107 and GP108 cards. On any other card
  without a measured size the open fails with `-EIO`, a log line and note `4c470020`. It does not choose a size.
  The start after system sleep, or after D3cold with `rtd3_enable=1`, follows the same rule.
- **Why:** devinit is not proven on the other cards, and a chosen size (16 GiB before) offers memory that does not exist.
- **Stock's likely reason:** guess: a second card is often not initialized by the system firmware, and must work too.
- **Suspect it when:** the kernel log says "its memory size cannot be measured", and `nvidia-smi` does not list the card.
- **Code:** `legacy_runtime_capacity` in `src/nvidia/src/mmu/vram.rs`, `boot_maxwell_pascal_pre_gsp_inner` in
  `src/nvidia/kernel/adapter_start.rs`.
- **Status:** open.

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
  (`make_pte_turing`, 580.178.04 `uvm_turing_mmu.c:32-106`; `make_pte_hopper`, `uvm_hopper_mmu.c:174-200`). An
  external mapping gets the kind of its memory object, also through a peer aperture (`nvGpuOpsBuildExternalAllocPtes`,
  `nv_gpu_ops.c:3934-3956`), and only the default kind is translated for the mapping GPU
  (`memmgrGetHwPteKindFromSwPteKind_TU102`, `mem_mgr_tu102.c:524-536`). Pinned user memory records the kind of its
  layout (`os_desc_mem.c:257-270`). Channel resources (graphics context buffers) get the kind of their memory
  descriptor, only the default kind translated (`nvGpuOpsGetChannelResourcePtes`, `nv_gpu_ops.c:10818`). Nothing found
  in the source sets one for these buffers, so stock probably writes 0 there (read, not observed). An MMU version 3
  entry (Hopper and later) has four bits for the kind. For a larger one stock writes a valid entry with the low four
  bits: `nvFieldSet32` does not mask the value (`field_desc.h:275`), and the address written later
  (`nv_gpu_ops.c:4012`, then `:4227`) replaces the bits above the field. This is read from the source, not observed.
- **nvdriver**:
  - External mappings of a peer GPU's video memory ignore the kind of the object. Integrated UVM writes the default of
    the mapping GPU (0 before Turing, 6 from Turing on); the bridge for the stock `nvidia-uvm.ko` writes 0 on every
    GPU.
  - Integrated UVM writes 6 for channel resources from Turing on. The bridge writes 0 on every GPU, as stock probably
    does.
  - Pinned user memory records no kind: a block linear (before Turing) or depth/stencil layout gets the default kind.
  - Integrated UVM turns the 0xfe of a block linear object of a GPU before Turing into 6 when a Turing or later GPU
    maps it. Stock, and the bridge for the stock `nvidia-uvm.ko`, leave 0xfe.
  - Integrated UVM writes an empty entry for a kind above 0xf (most depth/stencil kinds from before Turing, such as
    0x11) when a GPU with MMU version 3 maps the object. The map call still returns OK, and access faults as unmapped.
- **No longer different**: integrated UVM's own entries (managed memory, semaphore pools) had kind 0 also from Turing
  on. `ga10x_kind` now writes 6 there, in MMU versions 2 and 3.
- **Why**: peer mappings and pinned user memory are older than the change that made external mappings use the object's
  kind, which left them alone. The others come from the leaf writers, which translate kind 0 and Volta's kinds for all
  entries; `from_v2_pte` drops an entry whose kind does not fit, so that access faults instead of using another kind
  (0x11 would become 1, Z16).
- **Stock's likely reason**: "NV_MMU_PTE_KIND_PITCH no longer exists" from Turing on (comment in `uvm_turing_mmu.c`).
- **Suspect it when**: a kind violation (Xid 13 "2D KIND Violation") or wrong contents show up for block linear or
  depth access to peer or pinned user memory; integrated UVM and the bridge differ for memory of a Volta that a Turing
  or later GPU maps, for peer memory or for channel resources; or a Hopper or later GPU faults on depth/stencil memory
  of a GPU before Turing although the map call succeeded.
- **Code**: `src/nvidia/kernel/uvm_node.rs` (`map_external`, `map_peer_bar1`),
  `src/nvidia/kernel/uvm_interface_ffi.rs` (`nv_rs_uvm_iface_get_external_alloc_ptes`,
  `nv_rs_uvm_iface_get_channel_resource_ptes`), `src/nvidia/kernel/rmapi_node.rs` (`lookup_memory`),
  `src/nvidia/kernel/gsp_route.rs` (`ga10x_kind`), `src/nvidia/src/uvm/mmu_v3.rs` (`from_v2_pte`).
- **Status**: open.

### SD-82: a GPU VA space with an unconfirmed page table write takes no new mappings
- **Stock**: UVM writes page table entries in a channel push (by CPU only to bootstrap some GPUs, `uvm_mmu_use_cpu`,
  580.178.04 `uvm_mmu.c:268-276`). A push that fails is a channel error, and `uvm_channel_check_errors` makes it a
  global fatal error (`uvm_channel.c:2092-2125`): from then on the UVM ioctls of every process return that error
  (`uvm_api.h:53`, `:92`), and open and mmap fail (`uvm.c:147`, `:763`). So stock does not look at the status when it
  clears the entries of a channel buffer (`uvm_va_range_destroy_channel`, `uvm_va_range.c:537-541`), and the split of
  a 64 KiB entry (`block_gpu_map_big_and_4k`, `uvm_va_block.c:7103`) has no rollback.
- **nvdriver**: Integrated UVM's CPU writes the entries, and a write or clear of a table in video memory can be refused.
  Only the GPU VA space concerned is then held back:
  - A channel resource, global GR context buffer, SKED-reflected range or external mapping whose entries are not
    confirmed clear: the VA space takes no new mapping and no new channel until it is unregistered. Nothing retries the
    clear.
  - A 64 KiB split that fails and whose rollback is refused: what is missing (the 64 KiB entry, or the clear of the
    4 KiB entries under it) is recorded and tried again at the next map, bind or unmap. Until it lands and a TLB
    invalidate completes, the VA space takes no new mapping. Until it lands, no other 64 KiB entry of it is split
    either, because only one restore can be recorded.
  - A fresh 4 KiB table whose PDE write failed and whose rollback clear was refused: the unlinked table and its
    populated PTE range are recorded (`PendingOrphanClear`) and retried before the VA space takes new mappings, and
    quarantine clears only after the clear and a checked TLB invalidate both succeed.
  - A TLB invalidate that does not complete after a rollback, an unmap or a channel bind (`flush_rollback_tlb`): the
    next external map, channel map or bind, prefetch or SKED map tries it again, and the VA space takes no new mapping
    until one completes. A managed mmap that maps at once tries it too, unless another task holds the RM API lock,
    which it cannot wait for. A replayable fault is cancelled without trying: its handler holds the state that an
    invalidate needs.
- **Why**: an entry that may still be valid can point at memory that has another owner by now. One refused write does
  not have to stop UVM for every process.
- **Stock's likely reason**: guess: a failed push means that the GPU or its channel is broken, and there is no other way
  to write the entries.
- **Suspect it when**: every later map call for one GPU VA space returns `INVALID_STATE` (0x40), also binding a channel
  (first case), or `NO_MEMORY` (0x51) or `TIMEOUT` (0x65) with memory free (the other cases). In all cases
  replayable faults of the VA space are cancelled, and a managed mmap that maps at once is refused with `BUSY_RETRY`
  (0x03), which the program sees as `EAGAIN`. Or: memory that was mapped as external memory stays allocated after the
  program freed it. When the unmap, or the rollback of a failed map, is not confirmed, the page tree keeps the memory
  pinned until the tree is destroyed, and the unregister of the GPU VA space can return before that.
- **Code**: `src/nvidia/kernel/uvm_node.rs` (`clear_channel_range`, `note_refused_clear`, `PendingBigRestore`, and
  `PendingOrphanClear`, comments `stock divergence SD-82`; `split_64k_if_valid`, `write_pte_4k_batch_converted`,
  `retry_pending_big_restore`, `retry_pending_orphan_clear`, `ensure_ready`, `is_quarantined`).
- **Status**: open.

### SD-24: the Turing membar WAR is set on every client TLB invalidate, not only on downgrades
- **Stock:** `kgmmuInvalidateTlb_GM107` (`kern_gmmu_gm107.c:230-235`, 620.85.02) calls
  `kgmmuSetTlbInvalidateMembarWarParameters_HAL` for every non-BAR2 PTE downgrade (unmap, permission drop). On Turing
  (`kern_gmmu_tu102.c:181-182`) that sets `SYS_MEMBAR_TRUE` and `ACK_GLOBALLY` in `MMU_INVALIDATE`. On Ampere and
  later the callback does nothing.
- **nvdriver:** `Ga10xMem::tlb_invalidate` sets both bits on every Turing client invalidate (`0x8000_00c1`, or
  `0x8000_00c3` for all PDBs). Its callers do not say whether the change was a downgrade. Before this entry, both
  bits were missing on every invalidate.
- **Why:** without the barrier, an engine write already translated through a dropped entry can land after the pages
  go back to the kernel. That is the leading suspect for the 2026-12-17 memory corruption, which showed
  up once the PAT pool no longer held freed WC/UC pages back. Setting the bits on upgrades too costs a little
  latency and is never wrong.
- **Stock's likely reason:** guess: it skips the system membar on upgrades because nothing in flight can be using a mapping
  that does not exist yet.
- **Suspect it when:** map-heavy workloads (UVM, many small allocations) have noticeably higher latency on Turing
  than stock. The fix is to pass a downgrade flag from the unmap callers.
- **Code:** `src/nvidia/src/gpu/ga10x_gsp.rs` (`VfTlbInvalidate::MEMBAR_WAR`), `src/nvidia/kernel/ga10x_mem.rs`
  (`tlb_invalidate`).
- **Status:** open.

### SD-25: GPU-cacheable sysmem frees do not evict the L2 on Hopper and GB10x
- **Stock:** `memdescFlushGpuCaches` (`mem_desc.c:1775-1790`, 620.85.02) runs `kmemsysCacheOp_HAL(.., FB_CACHE_EVICT)`
  before a GPU-cacheable system-memory free. Up to Ada that is `kmemsysCacheOp_GM200`: sysmembar, then
  `NV_UFLUSH_L2_FLUSH_DIRTY` and `L2_SYSMEM_INVALIDATE` (VF 0xf00 from Turing on), each polled.
  Hopper and later use `kmemsysCacheOp_GH100`.
- **nvdriver:** `Ga10xGpu::evict_sysmem_from_l2` does the GM200 sequence on Turing, Ampere and Ada, and GB20x has
  its own sequence (`gb20x_evict_sysmem`, #1835). Maxwell, Pascal and Volta evict through the live engine (SD-70).
  Hopper (GH100) and GB10x still do nothing. Before these, no family did anything (the hook only counted).
- **Why:** the GH100 sequence was not derived for this change.
- **Stock's likely reason:** guess: a dirty L2 line of a freed page would be written back after the page is reused.
- **Suspect it when:** memory corruption after GPU-cacheable sysmem frees on Hopper or GB10x GPUs.
- **Code:** `src/nvidia/kernel/rmapi_memory.rs` (`flush_gpu_cache`), `src/nvidia/kernel/ga10x.rs`
  (`evict_sysmem_from_l2`), `src/nvidia/src/gpu/ga10x_gsp.rs` (`pre_hopper_evict_sysmem`).
- **Status:** open (Hopper and GB10x).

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

### SD-45: a doubtful PCIe path to a dma-buf importer is a warning, not a refusal
- **Stock:** 580.178.04 refuses a PCI importer on three chipsets (Grace TH500, Ampere Altra and AmpereOne,
  `osinit.c:1857-1871`), unless it shares an upstream bridge with the GPU; it skips the check for passed-through GPUs
  and on coherent platforms, and `NVreg_GrdmaPciTopoCheckOverride` overrides it (`nv-dmabuf.c:1042`,
  `nv-pci.c:2156-2195`). From 615 on RM's chipset table decides instead (620.85.02 `osinit.c:2051-2056`,
  `chipset_pcie.c` `pciePeerAccessCaps`), and a chipset it does not list is refused.
- **nvdriver:** warns when `pci_p2pdma_distance()` finds no supported path, and allows the importer. `1` allows without
  the warning, `2` refuses all, with `-EOPNOTSUPP` like the neighbouring checks where stock returns `-ENOTSUPP`. That
  includes coherent platforms, where stock allows the importer before it reads the override (`nv-pci.c:2161-2168`).
- **Why:** the kernel's list leaves out platforms that work and that stock allows, most Intel desktops among them, so
  refusing would break them. The warning names the likely cause where data does get lost. nvdriver does not identify
  the chipset the way RM does.
- **Stock's likely reason:** `osinit.c` says it: these chipsets are incapable of PCIe peer-to-peer.
- **Suspect it when:** an importer on such an ARM server attaches here, is refused on stock, and its data is wrong.
  dmesg: `dma-buf: the kernel does not list the PCIe path`. The line is missing on a kernel without
  `CONFIG_PCI_P2PDMA` and for an importer that is not a PCI device.
- **Code:** `kernel-open/nvidia/dmabuf_p2p.c` (`nv_rs_dmabuf_topology_allowed`).
- **Status:** open.

### SD-108: GA10x page tables of a client VA space are freed only when the operation itself shows them empty
- **Stock:** the MMU walker (`libraries/mmu/mmu_walk.c`) keeps the state of every entry of each page-table instance in
  CPU memory (`pStateTracker`, `mmuWalkSetEntryState`) and counts its valid, sparse, reserved and hybrid entries. After
  an unmap, sparsify or unsparsify it calls `_mmuWalkPdeRelease` on the entries it changed, and that frees every
  sub-level whose counts reached zero and writes the parent entry invalid (or sparse). A table that holds nothing does
  not outlive the operation that emptied it, unless its entries are reserved: a virtual allocation that is neither lazy
  nor externally managed pins its page tables (`gvaspaceAlloc` -> `mmuWalkReserveEntries`) until it is freed
  (`mmuWalkReleaseEntries`).
- **nvdriver:** keeps no per-entry state; it frees a table only when the operation that changes it writes every entry
  that could hold something, so it needs no read to know the table is empty. Only tables in the VA space's list are
  freed; a table outside it is kept and its entries are written as before.
  - A 2 MiB slot an unmap (`unmap4k_range_opt`, invalid fill) or a sparse free (`unsparsify_range`) covers whole: its
    Big and Small page tables are freed and the PD0 entry cleared. An unmap that puts sparse entries back keeps them,
    as stock does (their entries are sparse).
  - A 512 MiB region such an unmap or free covers whole: when every slot ended up empty, the PD0 table is freed too
    and the 512 MiB entry cleared. A sparse or kept slot keeps the PD0 table and the entry.
  - A sparse reservation (`sparsify_range`) over a whole region whose PD0 table holds only empty or sparse slots (left
    by an earlier free that covered part of the region) writes the 512 MiB entry sparse and frees the table: the end
    state stock reaches, one operation later.

  Every other table stays until it is next covered that way or the VA space is destroyed: a page table an unmap or
  free covers only in part (a Small or Big page table with other pages mapped, or a slot at a range's end), and the PD0
  table of a region the operation covers only in part. Nvdriver reserves no page tables for a virtual allocation
  (`reserve_page_tables` does nothing), so it frees at the unmap where stock keeps a non-lazy allocation's tables until
  the allocation is freed.

  Freed tables stay allocated until the caller has flushed FB and invalidated the TLB (`retire_detached_tables`).
  When that fails they stay allocated until a later sparse reservation or free, unmap (also of a context buffer,
  `unmap_ctx_bufs`), or DMA map or unmap (`sync_dma_vas`) of the same VA space flushes and invalidates successfully
  and calls `retire_detached_tables`, or until the VA space is freed; until then they count as retained video memory.
  The unmap of GR context buffers invalidates every VA space, so it settles the tables of all of them.
- **Why:** knowing that a partly covered table is empty needs either its entries read back over BAR1 or a CPU copy
  of every entry's state. The read costs about 0.75 µs a word in a block: 384 µs for a Small page table or a PD0 table
  (512 words), 24 µs for a Big page table, against about 6 µs of reads for a 4 KiB unmap today; read at each partial
  sparse free (about 20,400 regions in the #2526 CTS run), it would add up to about 8 s. A CPU copy would have to be
  kept right by each of the about 44 places that write a client v2 table, and one that is missed frees a table that
  still maps pages.
- **Stock's likely reason:** guess: it keeps video memory free and lets a later reservation over the region be a single
  entry.
- **Suspect it when:** kernel-side video memory (`kernel-side video memory: peak, in use at teardown` at unload)
  grows with a workload that maps and unmaps small ranges without freeing its reservations, or a sparse reservation
  or free over a region that was mapped in part before is much slower than over a fresh one, or a mapping made again
  after an unmap fails with `NO_MEMORY` where stock keeps the reserved tables.
- **Code:** `src/nvidia/kernel/ga10x_mem.rs` (`unmap4k_range_opt`, `sparsify_range`, `unsparsify_range`,
  `release_slot`, `release_pd0`, `detach_vas_page`, `retire_detached_tables`), `src/nvidia/kernel/gsp_route.rs`
  (`sync_dma_vas`, `pre_unmap_memory_dma`, `ga10x_unmap_root`, the sparse reservation and its free).
- **Status:** open.

### SD-149: GA10x MMU v2 walks read the PD0 entries they need back from video memory
- **Stock:** the CPU-RM's walker reads no page-table entry from the GPU (580.178.04 and 620.85.02,
  `libraries/mmu/mmu_walk*.c`): what each entry holds and which sub-level tables exist is in CPU memory (SD-108). A
  sparse free (`_gvaspaceInternalFree` -> `mmuWalkUnmap`, `mmuWalkReleaseEntries`) writes the range's entries, flushes
  once (`kbusFlushSingle_GV100`: one `MEM_RD32` through a CPU mapping of video memory) and invalidates the TLB once
  (`kgmmuInvalidateTlb_GM107`: a read of `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` for one pending, three writes, the
  poll). Three uncached reads in all.
- **nvdriver:** keeps the address of the PD0 table of recently walked 512 MiB regions (`pd0_cache`) but nothing below.
  A walk reads each 2 MiB slot it visits (the PD0 entry's two words; with the slot's 64 KiB entry where a range's end
  cuts a 64 KiB page) through the BAR1 window, once per call: a free of a 64 KiB sparse range into which video memory
  was mapped (the Vulkan CTS `memory.allocation` shape) reads 2 words, then flushes and invalidates as stock does. Five
  uncached reads in all; each read of a word through the window is one 8-byte read on a 64-bit kernel
  (`nv_rs_pci_bar1_wc_read64`). Maps, unmaps and sparse reservations read the slots they visit the same way.
- **Why:** a CPU copy of the entries would have to be kept right by every place that writes a client v2 table, and one
  that is missed writes through a stale table address (SD-108's reason).
- **Stock's likely reason:** its walker needs the per-entry state anyway, to count entries and free tables.
- **Suspect it when:** page-table operations cost more than stock's by a few uncached reads each on a link where those
  are slow (Thunderbolt: about 3 µs a read), or an entry written by something other than `Ga10xMem` is acted on.
- **Code:** `Pd0Slots::get`, `unsparsify_range`, `unmap4k_range_seen`, `sparsify_range`, `prepare_small_pt_seen` in
  `src/nvidia/kernel/ga10x_mem.rs`; the free's bus accesses are pinned by
  `a_sparse_free_of_the_vulkan_cts_shape_makes_these_bus_accesses_v2` and
  `sparse_virtual_free_flushes_and_invalidates_once` (`gsp_route.rs`).
- **Status:** open.

### SD-109: GA10x-route video memory asked for optional compression is allocated uncompressed
- **Stock:** on Turing and later the CPU-RM grants a vidmem request with `NVOS32_ATTR_COMPR_ANY` a compressible PTE kind
  (`memmgrAllocHal_GM107`, `memmgrChooseKind_TU102`, `kmemsysAllocComprResources_KERNEL`: `GENERIC_MEMORY_COMPRESSIBLE`
  0x08, `COMPR_REQUIRED` and `ZBC_PREFER_ZBC` written back) and scrubs it with a compressible kind
  (`memmgrGetPteKindForScrubber_TU102`, kind 0x09), through CeUtils in virtual mode when comptags are 1:1
  (`memmgrInitCeUtils_IMPL`), so the CE memset also clears the compression bits. Observed [O]: stock
  620.85.02 on an RTX 3090 answers the Vulkan video images' `NVOS32_FUNCTION_ALLOC_SIZE` (flags 0xc10d, attr
  0x01002000, attr2 0x4) with attr 0x11001000, attr2 0x6, format 0x08.
- **nvdriver:** with `ga10x_gsp=1` the asynchronous scrubber (`ga10x_scrub`) is up, so client video allocations
  (class 0x40) come back as clean grants (`ScrubGrant::Clean`). `Bound::video_memory`'s clean branch
  (`clean_grant_compr`, `downgrade_compressible`) rewrites a compressible kind to the uncompressed one, because that
  scrubber zeroes through the physical aperture and leaves the compression bits alone: attr 0x11000000
  (`COMPR_NONE`), attr2 0x5 (`ZBC_PREFER_NO_ZBC`), format 0x06. `COMPR_REQUIRED` fails with NOT_SUPPORTED. When the
  scrubber is down, the synchronous path does the same: `scrub_video_memory_for_kind` refuses the compressible kind
  and `video_memory` downgrades. The GSP-RM sessions of `gsp_bringup` keep compression when their scrubber has a BAR1
  scratch window.
- **Why:** there is no compression-aware scrub on that route; a compressible surface zeroed with an uncompressed kind
  could read back stale compressed data.
- **Stock's likely reason:** guess: memory bandwidth, and ZBC fast clears, which need a compressible surface.
- **Suspect it when:** a graphics or video workload passes on stock and fails or runs slower here, and the capture
  shows `COMPR_ANY` allocations answered with format 0x06 instead of 0x08 (for example #2518, Vulkan encode QP
  feedback, where this is the only allocation-level difference before the first failing query; not confirmed as the
  cause).
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`Bound::video_memory`, `clean_grant_compr`, `downgrade_compressible`),
  `src/nvidia/kernel/rmapi_engine.rs` (`scrub_video_memory_for_kind`).
- **Status:** open.

### SD-112: a double-bit memory error on GV100 is reported once a second, without its address
- **Stock:** the FBPA ECC interrupt service `_nv044644rm` prints Xid 48 and Xid 171 with physical address, partition and
  subpartition (`0x478588`, `0x4785cb`), if the address differs from the last one printed for the GPU (`0x478553`).
- **nvdriver:** the 1 Hz runtime tick prints one Xid 48 line per poll, without an address and without Xid 171. It lists
  each `partition/subpartition` whose count is above its last known value (physical partition numbers, as in stock), or
  `unknown` if there is none. Known values are those at the start and at each line. A new error at the last address is
  reported again; errors from before the runtime started are not, unless the partition could not be read then.
- **Why:** there is no FBPA interrupt service here, and the address words are not read. `nvdriver-tune` lowers the memory
  clock once per Xid 48 line, so one poll must not print several.
- **Stock's likely reason:** guess: the address is needed to retire the page.
- **Suspect it when:** a script finds no `physAddr` or no Xid 171, a line comes late or lists several places, the place
  reads `unknown` (the total rose only because a partition with known counts could be read again), or a place is missing
  (its count fell after the last line and rose again, but not above its known value).
- **Code:** `src/nvidia/src/gpu/hbm_clock.rs` (`take_risen_dbe`), `kernel-open/nvidia/gpu_owner.c`
  (`nv_rs_ecc_dbe_xid_log`), called from `src/nvidia/kernel/pmu_bringup.rs`.
- **Status:** open.

### SD-120: the memory error counts of a GV100 are read, but never cleared
- **Stock:** `_nv044644rm` reads each count as a 32-bit word. When its overflow bit is set in the status word (bit 17
  single-bit, 18 double-bit), it adds 2^32 (`4787b4`, `478639`) and writes the status word back. `_nv044537rm` writes
  `0x60006` to the status words and 0 to the counts; the recorded first open of stock does the same.
- **nvdriver:** writes none of them. A count is the word, plus 2^32 while its overflow bit is set. That bit stays set,
  so a second overflow makes the count fall by 2^32: no Xid 48 line or lower memory clock until the total passes its old
  maximum. The NVML counts stay, or fall to the new sum if that is smaller, and go on from there: too low, never too
  high. Counts from before the start are only in the Xid 48 totals.
- **Why:** the poll only reads, and what a write to the status word does has not been tested on a card.
- **Stock's likely reason:** guess: it clears the interrupt with the same write, and starts each session at 0.
- **Suspect it when:** the first Xid 48 total is larger than its `delta`, a total is above 4.29 billion, or NVML counts fall.
- **Code:** `fbpa_ecc_count` in `src/nvidia/src/gpu/hbm_clock.rs`, `update_live_ecc_snapshot` in `rmapi/gpu.rs`.
- **Status:** open.

### SD-125: some of the GV100 driver's own memory can lie on a retired page
- **Stock:** `_nv043851rm` loads the list while it builds the heap (`4d060c`), gives it to the page allocator (`4d0720`)
  and allocates each other listed page inside the heap at its address (`4d07b8`, `_nv035539rm`; not if `_nv031447rm`
  counts several GPUs, probably linked ones). A page that cannot be allocated is logged and left out (`72de20`).
- **nvdriver:** the client heap and the runtime window (`alloc_vram`, `alloc_vram_pt_tracked`, `alloc_pt_page`) go around
  the pages. Two places do not: the top 48 MiB, laid out at the first open before the list is read (`compute_placement`:
  WPR, PMU, BAR1 and BAR2 memory; `nvenc_ucode_vram`: the NVENC image at a fixed address), and the UVM bridge window
  (`uvm_pma_window=1`), handed out without a look at the list. On Maxwell and Pascal only the client heap has the list.
- **Why:** the first-open layout has few free ranges and needs consecutive BAR1 pages; the bridge window is off by default.
- **Stock's likely reason:** guess: one heap serves clients and driver, so one reservation covers both.
- **Suspect it when:** a board with retired pages fails its first open, or has BAR1, BAR2 or PMU faults or double-bit
  errors in the top 48 MiB, or a UVM bridge client gets a retired page.
- **Code:** `src/nvidia/src/mmu/vram.rs` (`RetiredPages`, `uvm_pma_layout`), `src/nvidia/src/mmu/placement.rs`
  (`InternalHeap`), `apply_gv100_retired_pages` in `src/nvidia/kernel/rmapi_node.rs`, `nvenc_ucode_vram` in `pmu_bringup.rs`.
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

### SD-92: an unmap that cannot be completed on the GPU refuses the file's UVM calls, except teardown

- **Stock**: a TLB invalidate is a push, and whoever depends on it waits for its tracker without a limit
  (`uvm_tracker_wait`, 580.178.04 `uvm_tracker.c:331`). The wait ends early only on a global fatal error
  (`uvm_tracker_check_errors`, `uvm_tracker.c:388`); a channel error becomes one (`uvm_channel_check_errors`,
  `uvm_channel.c`; `uvm_global_set_fatal_error`, `uvm_global.h`). From then on every command of every process gets that
  status in `rmStatus` before its handler runs, also `UVM_FREE` and the unregister commands (`UVM_ROUTE_CMD_*`,
  `uvm_api.h:45-107`), `uvm_open` and `uvm_mmap` fail with its errno (`uvm.c`), and only `UVM_DEINITIALIZE`, munmap and
  the file close go on. It is never cleared without the builtin tests.
- **nvdriver**: an invalidate that fails after an munmap or an eager managed mapping stays owed by the file, and so
  does the removal of an unmapped managed range's PTEs when it fails (no memory for a split, a table write). The file's
  next UVM command tries both again, with the RM node lock if needed. If something is still owed then, `rmStatus` is
  `NV_ERR_TIMEOUT` (0x65) and the handler does not run. The system call returns 0.
  - Only the file that owes something is refused, and `UVM_MM_INITIALIZE` when its target file does.
  - Teardown (`ioctl::is_teardown`) runs: `UVM_FREE`, `UVM_UNMAP_EXTERNAL`, `UVM_UNREGISTER_CHANNEL`,
    `UVM_UNREGISTER_GPU_VASPACE`, `UVM_UNREGISTER_GPU`, `UVM_DISABLE_PEER_ACCESS`, `UVM_DESTROY_RANGE_GROUP`,
    `UVM_CLEAN_UP_ZOMBIE_RESOURCES`.
  - The refusal ends when every removal and invalidate the file owes is done, on all its GPUs, or the program has
    unregistered the GPU VA spaces that owe them. If the channels of such a space have stopped, nothing uses its stale
    translations. Its removal may still be retried then, and so may the PTE removals and the invalidate it owes; the
    pages wait until those are done or the space is gone. If a channel stop was not confirmed, the channel may still
    use them: the page tree is kept whole and counts as held (next point).
  - A range that waits only for a held page tree (a channel or the page directory's removal was not confirmed), or for
    one whose tables went with the GPU's video memory (after a system sleep, SD-48), refuses nothing: no retry can help.
    If another tree of the file still owes the range a PTE removal or an invalidate, that refuses as above.
  - Such a range keeps its pages until the hold ends or the tree is gone. The hold can end first: when a GPU VA space
    whose channels have stopped is unregistered and RM does not confirm the removal of its page directory
    (`TreeHold::PendingUnset`), the drain removes the PTEs from that tree while the removal is retried, and frees the
    pages once no other tree holds the range. A tree that lost its tables has to go first.
  - `UVM_DEINITIALIZE` returns success before any of this, as in stock. `NV_RS_UVM_EXPORT_DMABUF`, nvdriver's own
    command, has its own handler and is not refused: it changes no mapping, and RM checks the caller's right to the
    memory.
  - mmap is not refused: it runs under `mmap_lock`, where a busy RM node lock is normal and leaves an invalidate owed.
- **Why**: a failed invalidate here is a timeout of one GPU and is retried, so it need not end UVM for every program. As
  it is not final, the program must be able to clean up. The status is the one of an invalidate that timed out and not
  `BUSY_RETRY`, although the same call can succeed later: libcuda repeats `UVM_REGISTER_GPU_VASPACE` and
  `UVM_MM_INITIALIZE` at once and without a limit while it gets `BUSY_RETRY` (580.178.04 `0x44a2f9`, `0x449ead`;
  620.85.02 `0x4e76b9`, `0x4e726d`), so `cuCtxCreate` on a healthy GPU would never return.
- **Stock's likely reason**: "the driver should refuse to do anything other than try and clean up as much as possible"
  (comment at `uvm_global_set_fatal_error`).
- **Suspect it when**: UVM commands of one program keep returning `NV_ERR_TIMEOUT` while others work, or a program runs
  on after a UVM error that would have stopped every program with stock.
- **Code**: `src/nvidia/kernel/uvm_node.rs` (`nv_rs_uvm_file_ioctl`), `src/nvidia/src/uvm/ioctl.rs` (`is_teardown`).
- **Status**: open.

### SD-84: an external sysmem mapping is looked up as a whole or in batches of up to 32 MiB, not per PTE buffer

- **Stock**: 580.178.04 `uvm_map_external.c`. `uvm_pte_buffer_get` (`:133-210`) queries as many PTEs from RM as fit in
  its buffer (`MAX_PTE_BUFFER_SIZE`, 96 KiB) or as the mapping still needs, in one call: 12,288 4 KiB PTEs (48 MiB)
  or 6,144 2 MiB PTEs of 16 bytes (12 GiB). `map_rm_pt_range` (`:280-352`) writes the queried PTEs chunk by chunk
  (`copy_ptes`) and queries again only when the next chunk is not fully in the buffer. So a mapping up to one buffer
  is queried whole before its first PTE is written, a failed query writes none of its PTEs, and a failed write is
  followed by no further query.
- **nvdriver**: `map_external_sysmem_runs_with` first asks whether one DMA segment holds the whole range. If so, that is
  the only lookup, before the first PTE write and for any length. Otherwise `map_external_sysmem_runs_source` looks up
  one 2 MiB window per call. In both cases a window that takes a 2 MiB PTE is staged, and the staged run is written when
  it holds 16 windows (32 MiB), when a window does not continue it, or at the end. With one lookup per window, a full
  batch is written before the next lookup. The differences on failure:
  - One segment: a failed lookup writes nothing (after `NO_MEMORY` the mapping goes on with one lookup per window). For a
    mapping larger than stock's buffer, stock has written the PTEs of the queries before the failed one. When a write
    fails, the whole range has already been looked up.
  - One lookup per window: up to 15 windows after a window whose write fails have already been looked up. Stock looks
    further ahead inside one buffer, but never past its end.
  - One lookup per window: a failed lookup first writes the windows staged before it. A failure of that write
    (`NO_MEMORY`) is returned instead of the lookup's status.
  - Pages that were looked up may stay DMA-mapped until the allocation is freed. The caller unmaps the written prefix
    from the GPU in every case, with the windows of a failed batch whose PTE may be in place.
- **Why**: Each batch is one BAR1 write-combining run and one `sfence`. A 2 MiB window has one PTE, so writing each
  window before the next lookup leaves nothing to batch: 512 writes per GiB instead of 32. The DMA scratch buffer
  holds one window, so a 96 KiB query as in stock does not fit it. Writing the staged windows on a failed lookup
  reports the first failure in VA order, as with one write per window.
- **Stock's likely reason**: The comment at `MAX_PTE_BUFFER_SIZE` says it: large enough to amortize the call into RM,
  small enough for the CPU caches.
- **Suspect it when**: A failed `UVM_MAP_EXTERNAL_ALLOCATION` of system memory returns another status than stock or
  leaves DMA mappings of pages after the failed window.
- **Code**: `src/nvidia/kernel/uvm_node.rs` (`map_external_sysmem_runs_with`, `map_external_sysmem_runs_source`,
  comment `stock divergence SD-84`; `Pde0Batch2m`).
- **Status**: Open.

### SD-114: a device page whose address a GPU may still translate is not waited for when it is evicted
- **Stock:** at a VA space's end and at GPU removal, `uvm_hmm_unregister_gpu` (`uvm_hmm.c:322-375`,
  open-gpu-kernel-modules 615.71.09) migrates every device page of the GPU back to system memory and retries until
  each one has moved (`uvm_hmm_pmm_gpu_evict_pfn`: `migrate_device_range`, the copy, a zeroed page if the copy
  fails). Its GPU mappings are always torn down first, so every page moves in the end.
- **nvidia_rs:** the same eviction runs at the VA space's end (`nv_rs_uvm_hmm_evict`) and at GA10x end, at removal and
  before a suspend's teardown, while the GPU can still copy (`nv_rs_uvm_hmm_gpu_evict`), with a zeroed page when the
  copy fails. Two differences remain. A device page whose address some block still has a PTE, a held page or a stale
  page at (a GPU PTE clear or TLB invalidate that was not confirmed) is skipped, and the others are retried up to
  `NV_RS_UVM_HMM_EVICT_TRIES` times rather than without end. A page left at the VA space's end stays in video memory,
  unlinked, until a CPU access migrates it back or its GPU goes. A page left when its GPU goes stays device-private on a
  retired range (`nv_rs_hmm_devmem_dead`), and its next CPU access gets a zeroed page without a copy. The video memory
  roots under such pages stay reserved in the RM allocator while the GPU's stop is not confirmed (its DMA quarantined
  after `ga10x::end`), so no later allocation is placed where the GPU may still write; once it is confirmed they go
  back with the next release of empty roots. Every device page pins the module while it exists
  (`rmmod` reports it in use), so a page an eviction left or such a copy still reads never reaches unloaded code; a CPU
  access to a page such a copy still reads fails with SIGBUS until the stop is confirmed, rather than faulting again.
- **Why:** moving such a page makes the kernel invalidate its CPU mapping, and that invalidation waits until the GPU's
  TLB invalidate is confirmed or its DMA is confirmed stopped (`nv_rs_uvm_hmm_invalidate`). The eviction holds
  `nv_rs_uvm_lock`, and at GPU removal the RM API node lock, which that confirmation (`nv_rs_uvm_hmm_gpu_quiesced`)
  needs. Stock has no such page: it unmaps under its own locks and never keeps a translation it could not retire.
- **Stock's likely reason:** the data of a device page exists only in that GPU's memory.
- **Suspect it when:** after a GPU fault or a TLB invalidate failure with HMM migration on (`uvm_hmm_migration=1`), a
  process reads zeros where its data was, or the log has "device pages could not go back to system memory" or "goes
  with ... device pages not moved back".
- **Code:** `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_hmm_evict`, `nv_rs_uvm_hmm_gpu_evict`,
  `nv_rs_uvm_hmm_page_busy`, `NV_RS_UVM_HMM_EVICT_TRIES`, comment `stock divergence SD-114`);
  `kernel-open/nvidia/hmm_adapter.c` (`nv_rs_hmm_devmem_migrate_to_ram`); `src/nvidia/kernel/rmapi_node.rs`
  (`nv_rs_rmapi_gpu_remove`, `HMM_VRAM_CLIENT`).
- **Status:** open.

### SD-172: `UVM_MIGRATE` over pageable memory runs after the ioctl's locks, and not to a GPU yet
- **Stock:** `uvm_api_migrate` (`uvm_migrate.c:839-1066`, open-gpu-kernel-modules 615.71.09) holds the VA space's
  mm (`mmap_lock`) and the VA space lock for the whole call. A range that no VA range covers is
  `UVM_API_RANGE_TYPE_CDMM` (`uvm_policy.c:60-104`) and goes through `uvm_hmm_migrate_ranges` (`uvm_hmm.c:3464-3510`):
  to the CPU, or to the GPU when pageable migrations are on, where the pages are moved into video memory
  (`uvm_hmm_va_block_migrate_locked`, `uvm_hmm.c:3319-3462`). A page is made CPU-resident through `hmm_range_fault`,
  which fails any fault with `-EFAULT`. The semaphore of an asynchronous call is released before the VA space lock is
  dropped.
- **nvdriver:** the checks under the RM API node lock and `nv_rs_uvm_lock` are stock's; the rest runs after both are
  dropped, with the mm retained (`nv_rs_uvm_hmm_migrate_api`). Three differences:
  1. With `uvm_hmm_migration=1` and a GPU destination, the pages are not moved: the call checks each VMA as the CPU
     side does (`nv_rs_hmm_vma_eligible_range`: a PROT_NONE, userfaultfd-armed or `/dev/nvidia-uvm` VMA gives
     `NV_ERR_INVALID_ADDRESS`), populates nothing (a page already in the GPU's memory stays there) and returns
     `NV_OK`; each page moves at its first GPU fault (HMM H4c), from whichever GPU faults on it. The semaphore of an
     asynchronous call is released then, so it signals that the request was accepted, not that the pages are resident
     on the GPU. A page that `uvm_hmm_must_use_sysmem` keeps in system memory (not anonymous, for example a readable
     file-backed mapping; COW-shared after `fork()`; `VM_IO`, `VM_PFNMAP`, `VM_MIXEDMAP`, hugetlb or DAX) passes the
     check and stays in system memory at that fault, where the GPU maps it remotely, as stock's own fault path does.
     With migration off, or for a VA space initialized with `UVM_INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS`, the
     destination is the CPU, as stock's with `pageable.migrations_enabled` false (`uvm_migrate.c:984-987`,
     `:992-995`); such a VA space's GPU faults also leave its pages in system memory (`uvm_hmm_must_use_sysmem`).
  2. The CPU side populates each VMA as `uvm_populate_pageable_vma` does (`handle_mm_fault`, then
     `get_user_pages_remote`), so a failed page gives that function's status (for example `NV_ERR_NO_MEMORY`) where
     stock's `hmm_range_fault` gives `NV_ERR_INVALID_ADDRESS`.
  3. Between the checks and the work no UVM lock is held. A semaphore pool freed meanwhile makes the release fail
     with `NV_ERR_INVALID_ADDRESS`, also when the file has allocated another pool at the same address since: the
     release writes only to the pool allocation the checks found (`nv_rs_uvm_file_semaphore_serial`). A VA range
     created over the span meanwhile no longer stops the population (a VMA of `/dev/nvidia-uvm` does: it fails with
     `NV_ERR_INVALID_ADDRESS`).
- **Why:** the RM API node lock and `nv_rs_uvm_lock` are taken under the `mmap_lock` elsewhere (`mmap`, `munmap`'s
  `.close`), and a device page's `migrate_to_ram` needs the RM API node lock; the population has to run without them.
  The GPU destination needs the H4c migration without a fault to answer (HMM H4f-2).
- **Stock's likely reason:** its VA space lock is a rwsem below the `mmap_lock` (`uvm_va_space_mm.h`'s lock order).
- **Suspect it when:** `cudaMemPrefetchAsync` of `malloc()` memory to a GPU leaves the first kernel slow with
  `uvm_hmm_migration=1`, or a waiter on its semaphore expects the pages on the GPU already; a prefetch to the CPU
  returns `NV_ERR_NO_MEMORY` where stock returns `NV_ERR_INVALID_ADDRESS`; a prefetch races a `cudaFree` of its
  semaphore's pool or a mapping over the same span.
- **Code:** `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_hmm_migrate_api`, comment `stock divergence SD-172`);
  `kernel-open/nvidia/hmm_adapter.c` (`nv_rs_hmm_make_resident_cpu`, `nv_rs_hmm_vma_eligible_range`);
  `src/nvidia/kernel/uvm_node.rs` (`nv_rs_uvm_file_semaphore_serial`, `nv_rs_uvm_file_semaphore_release`);
  `src/nvidia/src/uvm/va_space.rs` (`VaSpace::migrate`).
- **Status:** open (1 until HMM H4f-2).

### SD-173: a push on the UVM kernel channel is waited for 4 s, not until it completes

- **Stock:** `uvm_push_wait` waits in `uvm_tracker_wait` / `wait_for_entry_with_spin` (`uvm_tracker.c:301-360`,
  open-gpu-kernel-modules 615.71.09) for as long as the entry takes. It stops early only on an error of the channel
  (`uvm_channel_check_errors`, the RC notifier) or once a global fatal error is set (`uvm_global_set_fatal_error`,
  `uvm_channel.c:2122`). The replayable buffer stays registered until `uvm_parent_gpu_fault_buffer_deinit`.
- **nvdriver:** a push is waited for `PUSH_TIMEOUT_US` (4 s, `GPU_TIMEOUT_DEFAULT` in graphics mode) and then
  fails with `ETIMEDOUT`: the channel's port takes no push any more (`ready` cleared, klog "uvm kchan: push not
  completed"), the GPU's pageable-fault service is withdrawn (`uvm_r620::kchan_broken`), the R620 pass ends early,
  and later passes skip the GPU. Its buffer stays registered until the GPU's teardown (`uvm_r620::unlink`).
- **Why:** the wait holds the producer mutex and the fault service mutex (before #2071 step 2b also the RM API node
  lock); an endless wait would stop every later push and pass, and the UVM kernel channel has no RC notifier here
  that would end it.
- **Stock's likely reason:** a hung channel is reported by RC, which then sets the channel error the wait checks.
- **Suspect it when:** after "uvm kchan: push not completed" a GA10x/AD10x GPU's replayable faults are no longer
  serviced (a faulting program waits, `UVM_PAGEABLE_MEM_ACCESS` reports 0 again) where stock would still be waiting.
- **Code:** `src/nvidia/kernel/uvm_kchan.rs` (`PUSH_TIMEOUT_US`, `push_locked`, comment `stock divergence SD-173`);
  `src/nvidia/kernel/uvm_r620.rs` (`kchan_broken`).
- **Status:** open.

### SD-174: a replayable fault buffer whose REGISTER got no answer keeps its pages

- **Stock:** `kgmmuFaultBufferReplayableAllocate_IMPL` (`kern_gmmu.c:1284-1295`, open-gpu-kernel-modules 615.71.09)
  frees the buffer's memory on any failure of the `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` control,
  a timeout included. It sends no UNREGISTER and does not check whether GSP-RM took the buffer.
- **nvdriver:** a REGISTER that GSP-RM refused with its own status frees the pages as stock. One without an answer
  (`RegisterFail::NoAnswer`: no control header, or `NV_ERR_TIMEOUT`) keeps them (`gsp_holds`): the GPU services no
  fault in that GSP-RM session, its teardown sends the UNREGISTER (`uvm_r620::unlink`), and the pages go once
  GSP-RM confirmed it, or once GSP-RM is confirmed stopped (`after_gsp_stop`); a GPU retired without that keeps them
  allocated and DMA-mapped (`abandon`).
- **Why:** without an answer GSP-RM may have taken the buffer; freeing pages it may still write lets it write into
  memory the kernel has given to someone else.
- **Stock's likely reason:** guess: a control that timed out is treated as one that failed everywhere in CPU-RM.
- **Suspect it when:** klog has "uvm r620: REGISTER_FAULT_BUFFER failed (kind, value)" with kind 6 and the buffer's
  system memory stays allocated until the GPU goes.
- **Code:** `src/nvidia/kernel/uvm_r620.rs` (`link`, comment `stock divergence SD-174`; `unlink`, `after_gsp_stop`,
  `abandon`).
- **Status:** open.

### SD-175: the R620 fault service is one mutex for all GPUs, and some passes keep the RM API node lock

- **Stock:** each GPU's replayable bottom half takes that GPU's ISR lock (`uvm_parent_gpu_replayable_faults_isr_lock`,
  `UVM_LOCK_ORDER_ISR`, open-gpu-kernel-modules 615.71.09) and no RM API lock; its pushes take the channel pool's
  lock (`UVM_LOCK_ORDER_CHANNEL`) to submit and not while they wait.
- **nvdriver:** every GPU's pass, the publication of its buffer and its instance table take one
  `nv_rs_uvm_r620_fault_mutex` (`Lock::FaultService`), and a push holds the producer mutex across its wait
  (#2071 steps 2a and 2b). The fault poll worker runs the pass without the RM API node lock, except for a GPU whose
  UVM kernel channel has USERD in video memory (the sysmem USERD fell back, klog "uvm kchan: userd (in sysmem, addr,
  reason)" with 0): its pushes write GP_PUT through the stateful BAR0 window, so its pass runs in the worker's part
  under that lock. Until #2071 step 2c a GPU in mode 3 (`uvm_r620_faults=3`) is passed only when the worker gets
  `nv_rs_uvm_lock` (tried, not waited for).
- **Why:** the BAR0 window is the RM API node's; HMM's deferred pages and the page trees are under `nv_rs_uvm_lock`
  until step 2c gives them their own lock; one mutex keeps the instance table and the slots simple.
- **Stock's likely reason:** its bottom halves run per GPU on their own work items.
- **Suspect it when:** one GPU's replayable faults are serviced late while another GPU's pass waits for a push;
  mode 3 faults wait while UVM ioctls keep `nv_rs_uvm_lock` busy; RM API calls stall behind the fault worker on a
  GPU whose USERD is in video memory.
- **Code:** `src/nvidia/kernel/uvm_r620.rs` (module doc, comment `stock divergence SD-175`; `poll`);
  `kernel-open/nvidia/uvm_node.c` (`nv_rs_uvm_fault_work_fn`, `nv_rs_uvm_r620_fault_mutex`).
- **Status:** open.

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

### SD-171: `RMCTRL_FLAGS_COPYOUT_ON_ERROR` leaves `params` untouched on `NV_ERR_NOT_SUPPORTED`

- **Stock:** `rpcRmApiControl_GSP` (580.178.04 `rpc.c:11064`, `control.c:315`; 620.85.02 `nvidia.ko`
  `.text+0x421ac3..0x421c3c`) copies `rpc.params` back to the caller's parameter buffer for any non-zero RM status
  when the control is exported with `RMCTRL_FLAGS_COPYOUT_ON_ERROR` (`0x800`), including `NV_ERR_NOT_SUPPORTED` (`0x56`).
- **nvdriver:** `control_copies_params_on_error` copies complete error replies back for the `COPYOUT_ON_ERROR`
  `NV04_DISPLAY_COMMON` controls (`0x0073_0108`, `0x0073_1341`, `0x0073_1343`, `0x0073_1383`) on every non-zero status
  except `NV_ERR_NOT_SUPPORTED` (`0x56`).
- **Why:** when GSP-RM answers `NV_ERR_NOT_SUPPORTED`, `route_control_reply` returns `None` so the host RM layer can
  fall back to a native control handler, which reads `params` as the original caller request.
- **Stock's likely reason:** stock `rpcRmApiControl_GSP` has no second native fallback handler after GSP-RM refuses a
  GSP-routed control with `NV_ERR_NOT_SUPPORTED`.
- **Suspect it when:** a caller of `0x0073_0108`, `0x0073_1341`, `0x0073_1343` or `0x0073_1383` expects GSP-RM output
  fields to have been mutated inside `params` on an `NV_ERR_NOT_SUPPORTED` reply where no native handler took over.
- **Code:** `src/nvidia/src/gpu/ga10x_gsp.rs` (`control_copies_params_on_error`, `route_control_reply`),
  `src/nvidia/kernel/ga10x.rs` (`rm_control_reply`).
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

### SD-180: a GPU whose DMA was revoked counts as gone for GSP-RM's RPCs

- **Stock:** `_kgspRpcSanityCheck` (580.178.04 `kernel_gsp.c:281`) refuses an RPC, and ends the wait for a reply after
  the status queue was drained (`:2458`), when the GPU is not attached or marked lost. It does not look at the GPU's
  DMA: `gpuCheckSysmemAccess` always returns true (`gpu.c:6034`). The wait for the suspend at the unload
  (`kgspWaitForProcessorSuspend_TU102`) ends early only when the GPU is in reset or not attached (`timeoutCheck`,
  `gpu_timeout.c:451`, and `_threadNodeCheckTimeout`, `thread_state.c:408`).
- **nvdriver:** both also end while the driver has the GPU's DMA revoked (`nv_rs_pci_revoke_bus_master_for_suspend`),
  although its registers may still read. Nothing is sent to it either. Bus Master is off then because a suspend found
  the GPU lost, or because a PCIe error came while its diagnostic node was being opened or the GPU was being suspended.
  It stays off until a resume or a slot reset succeeds.
- **Why:** GSP-RM reads its requests and writes its replies by DMA, so no reply can come. Each wait would only hold the
  RM API lock for up to 10 s.
- **Stock's likely reason:** guess: it has no such state. It marks the GPU itself lost (`gpu.c:5120`).
- **Suspect it when:** an RM call that was waiting for GSP-RM when the GPU was lost ends at once with an error, while
  the GPU's registers still read. Later calls do not get that far: the GPU's slot is quarantined by then.
- **Code:** `Ga10xGsp::gpu_gone` in `src/nvidia/kernel/ga10x_gsp.rs`.
- **Status:** open.

### SD-59: GSP-RM's `NOT_SUPPORTED` for the ECC status is remembered

- **Stock:** 580.178.04 asks GSP-RM on every call. `0x2080_012f` (`QUERY_ECC_STATUS`) has flags `0x50158`
  (`g_subdevice_nvoc.c`): `ROUTE_TO_PHYSICAL`, neither `CACHEABLE` nor `CACHEABLE_BY_INPUT`, so
  `rmresControl_Prologue_IMPL` sends it. The control cache stores successful replies only (`rmapiControlCacheSet` is
  reached with `rmStatus == NV_OK`, `control.c`).
- **nvdriver:** the first `NV_ERR_NOT_SUPPORTED` (`0x56`) is remembered per GPU and per `flags` (< 8,
  `grRouteInfo == 0`, clean padding, and one of the three block sizes the releases send: 1,464, 1,664 or 1,824 bytes)
  until the driver state is torn down or GSP-RM answers any later `0x2080_012f` request successfully. Equal requests
  are answered `0x56` without an RPC until then. The cache never holds refusals and successful ECC replies (SD-60)
  together: an answer of one kind drops the other. The rule is the same on every route to GSP-RM, the 615+ pass-through
  included. A refusal of any other request is not remembered; its status is GSP-RM's as well. That includes thermal events (`0x2080_8546`):
  nothing shows that their support stays the same for the session.
- **Why:** NVML, Vulkan and CUDA start-up repeat the query, and each one costs a GSP round trip. ECC support does not
  change without a GPU reset.
- **Stock's likely reason:** guess: a refusal is not a cacheable result in its design, and the answer is GSP-RM's.
- **Suspect it when:** `nvidia-smi` or NVML reports ECC as not supported for the whole session although stock reports a
  value, above all when the first query came early during bring-up.
- **Code:** `src/nvidia/src/gpu/rm_ctrl_cache.rs` (`lookup`, `note_answer`, `note_ecc_answer`),
  `src/nvidia/kernel/gsp_route.rs` (`pre`, `forward_r620_resized_gsp`, `finish_gmc_pass_through`).
- **Status:** open.

### SD-60: successful GR info, class list and all-disabled ECC replies are reused

- **Stock:** 580.178.04 marks none of these commands `CACHEABLE` (`0x400`) or `CACHEABLE_BY_INPUT` (`0x20000`):
  `0x2080_1201` / `0x2080_1228` (`GR_GET_INFO`, `_V2`) have flags `0x118` / `0x10118`, `0x0080_0292`
  (`GPU_GET_CLASSLIST_V2`) `0x1010b`, `0x2080_012f` (`QUERY_ECC_STATUS`) `0x50158`
  (`src/nvidia/src/rmapi/control_table.rs`). Its handlers run on every call; the ECC query goes to GSP-RM
  (`ROUTE_TO_PHYSICAL`).
- **nvdriver:** the first complete successful GSP-RM reply is kept per GPU until the driver state is torn down and
  answers later equal requests without an RPC:
  - GR info per index, only for the default route (`grRouteInfo == 0` in the request and in the reply) and only once
    MIG is confirmed to be off; dropped, and no longer kept, once MIG becomes active. While the MIG state is unknown
    every request is asked, because with MIG the default route names the client's own GR instance. MIG is off when it
    does not exist on the GPU, which boot decides as stock does (`PDB_PROP_GPU_MIG_SUPPORTED`: the chip list in
    `g_gpu_nvoc.c`, then `bIsMigSupported` of GSP-RM's static info, `gpuValidateMIGSupport_KERNEL`), or when a
    client's `GPU_SMC_MODE` query (`0x2080_0102` index `0x2a`, in the 580, 610 or 620 size) is answered unsupported or
    disabled;
  - the class list, shared by `0x0080_0201` and `0x0080_0292`; not dropped when MIG becomes active;
  - ECC status per `flags` (< 8) and buffer size (1,464, 1,664 and 1,824 B, so also the resized 595 and 620 requests), only
    when every unit reports ECC disabled with zero counters. With ECC enabled each request is asked. A refusal, or a
    reply that reports ECC enabled or a count, or a success without a readable reply, drops every ECC reply kept so
    far, whatever its size and `flags`. So does a reply whose `flags` or `grRouteInfo` are not those of a request that
    could be kept (`flags` < 8, default route, output bytes zero): stock's handler (`_nv057872rm` / `_nv031075rm`)
    writes neither, so it answers something else. It goes to the caller and is not kept. For any other request of one
    of these sizes the two fields are not compared: its reply is never kept, and an all-disabled one leaves the older
    all-disabled replies in place. A successful reply of any other size drops them.
- **Why:** Vulkan, CUDA and NVML start-up repeat these queries, and each one costs a GSP round trip. The replies
  describe the chip, or a state (ECC) that changes only with a GPU reset.
- **Stock's likely reason:** guess: its own handlers for GR info and the class list are cheap, and ECC counters are live.
- **Suspect it when:** a GR unit count or the class list differs from stock or stays the same after a configuration
  change without a driver reload, or ECC is still reported as disabled after it was enabled.
- **Code:** `src/nvidia/src/gpu/rm_ctrl_cache.rs` (`try_get`, `try_get_info`, `note_answer`, `mig_allows_info`,
  `ecc_status_all_disabled`, `ecc_block_key`), `src/nvidia/src/gpu/chip_arch.rs` (`may_have_mig`),
  `src/nvidia/kernel/ga10x.rs` (`static_info`), `src/nvidia/kernel/gsp_route.rs` (`gr_info_v2_cached`,
  `class_list_v2`, `forward_r620_resized_gsp`).
- **Status:** open.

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

### SD-69: a PCIe counter that cannot be read is an error, not OK

- **Stock:** `_nv057449rm` (580.178.04, `0x20801813`) reads each requested counter through `_nv017519rm` and
  `_nv017518rm`. Their read helper returns a value and no status, so the control returns 0 for each defined counter.
  `_nv057451rm` (`0x20801819`, PCIe throughput) reads its counters through `_nv017531rm` in the same way.
- **nvdriver:** `pex_counters` stops at the first read that fails and returns its status. A PRI fault word (`0xbadXXXXX`
  or all ones) gives `NOT_SUPPORTED`, but not for the four lane counters, where all ones can be a count. The fields
  of the earlier mask bits keep their values. `pex_util_counters` has the same rule, and writes nothing after a failed
  read. A count with bit 31 set can look like a fault word: a throughput count during about 1 GB of traffic, and also
  a link state count (a stock V100 trace has `0xfc45c11e` in `0x88a50`). A removed GPU gives `INVALID_STATE` (`0x40`).
- **Why:** the low bits of a PRI fault word look like a count. No recorded reading shows which of these registers exist
  on each GM107 to GV100 chip.
- **Stock's likely reason:** guess: the register access of stock reports a fault in the log only.
- **Suspect it when:** `nvidia-smi -q` or an NVML client shows N/A for a PCIe error counter or the PCIe throughput where
  stock shows a number, or "Unknown Error" on a GPU that was removed.
- **Code:** `src/nvidia/src/rmapi/providers/bif.rs` (`pex_counters`, `pex_util_counters`).
- **Status:** open.

### SD-139: the PCIe throughput counters are started at activation, and are an error while they do not run

- **Stock:** its PMU firmware sets bit 0 of `0x88a44` when it gets a list of counters to sample: read, set the bit, write
  if the word changed. The images for GM107, GM20x, GP100, GP10x and GV100 have the same code. In a stock GM107 trace all
  seven counters are 0 while the bit is 0, and count in the later loads, where it is 1. `_nv017531rm` (`0x20801819`) does
  not look at the bit and answers OK with the counters as they are.
- **nvdriver:** never sends such a list, also where it runs this firmware (GV100). The activation of a GM107 to GV100
  GPU without GSP-RM sets the bit in the same way. `0x20801819` gives `NOT_SUPPORTED` and writes nothing while the bit
  is 0 (a failed read: SD-69).
- **Why:** a counter that does not run is no measurement of 0 KB/s.
- **Stock's likely reason:** guess: its firmware always has the counters running when a client asks.
- **Suspect it when:** `nvidia-smi -q` shows N/A for the PCIe throughput, or a trace of nvdriver shows a write to
  `0x88a44` that stock's CPU code does not do.
- **Code:** `src/nvidia/src/rmapi/providers/bif.rs` (`start_pex_util_counters`, `pex_util_counters`) and its two callers
  in `src/nvidia/kernel/rmapi_engine.rs`.
- **Status:** open. The write was not run on a card.

## NVLink

### SD-154: reading or clearing the error counters of a GV100 link that is not active, or that cannot be read, is an error

- **Stock:** `_nv047333rm` (580.178.04, `0x20803050`) reads the counters of each link that the discovery table of the
  GPU lists, also when the link is not active. The register reads give no status, so a register that does not answer
  becomes a count. `_nv038425rm` (`0x20803051`) clears them in the same way: it sets bits in the control registers of
  the link and writes back what it read, also a fault word. In other registers it clears throughput counters (bits 1
  and 3) and sets a bit for bit 21. Bits 0 and 2 give `INVALID_ARGUMENT`.
- **nvdriver:** `counters_gv100` answers `NOT_SUPPORTED` for a link that nvdriver has not brought up. A PRI fault word
  (`0xbadXXXXX` or all ones) also gives `NOT_SUPPORTED` if the link state register of that link gives one too; if not,
  the word is taken as a count. A fault word for the lane order (`0x3000`), which is not a count, always gives
  `NOT_SUPPORTED`. It writes no counts with an error. `clear_counters_gv100` gives `NOT_SUPPORTED`, and clears nothing,
  for the same links and for bits 0 to 3 and 21. It also gives `NOT_SUPPORTED` when a control register reads as a fault
  word. It does not write that register, but the registers and links before it are already cleared.
- **Why:** a count that was not read must not look like a count, and a counter that was not cleared must not look
  cleared. NVML asks only for links that `0x20803002` gives as active, and only for bits 8 to 17 and 20.
- **Stock's likely reason:** guess: it starts all links itself, and its register access reports a fault in the log only.
- **Suspect it when:** `nvidia-smi nvlink -e` shows an error for a link where stock shows a number.
- **Code:** `src/nvidia/src/rmapi/providers/nvlink.rs` (`counters_gv100`,
  `link_counters`, `clear_counters_gv100`).
- **Status:** open.

## Channel preemption

### SD-96: a GV100 group preempt waits 100 ms by default, not 4 s

- **Stock**: `_nv028339rm` waits for the group to leave its engines for up to 4 s (`OBJGPU+0x1e0c`). In each iteration
  it services the pending interrupts (`_nv037739rm`).
- **nvdriver**: waits 100 ms (`PREEMPT_LIMIT_US`) when the client gives no timeout, and only reads status registers.
- **Why**: the wait holds the RM node lock. That lock also holds off the fault and recovery workers, so a hung group
  must reach the caller's recovery soon. A teardown waits one or more times for each channel, and the total has to stay
  under the hardware context-switch timeout (register `0x2a0c`, 4.19 s).
- **Stock's likely reason**: Guess: 4 s is the general GPU timeout, and stock can wait that long because it services
  interrupts in the wait.
- **Suspect it when**: a shader or compute kernel that runs longer than 100 ms is on the GPU, and `0xa06c0105`
  (`NVA06C_CTRL_CMD_PREEMPT`) or the destroy of a UVM copy-engine channel returns `TIMEOUT` (0x65). `EVICT_CTX` returns OK
  after a timeout and leaves its target channel disabled: the sign is a channel that no longer runs. A channel free
  returns nothing: the sign is an engine recovery that stops the work of another channel
  of the group, or GPU memory of the freed channel that stays in use until the next schedule on its runlist.
- **Code**: `src/nvidia/kernel/rmapi_engine.rs` (`PREEMPT_LIMIT_US`).
- **Status**: Open.

## Timer

### SD-71: a GPU time that cannot be read is an error, except in the time correlation

- **Stock:** `subdeviceCtrlCmdTimerGetTime_IMPL` (580.178.04 `subdevice_ctrl_timer_kernel.c`, `0x20800403`) ignores the
  status of `tmrGetCurrentTime` and returns OK. The time is then ~0 for a lost GPU or a GPU in reset. When TIME_0 has
  bad low bits three times, `tmrGetTimeEx_GM107` starts PTIMER again and the time is 0. The time correlation
  (`0x20800406`, `_nv058659rm`) checks the GPU only for the OS time: a GPU that is lost gives `GPU_IS_LOST`. For the
  TSC and the platform time it uses the register words as they are, so a lost GPU gives OK and a time of ~0.
- **nvdriver:** the control returns `GPU_IS_LOST` for a failed read, and `INVALID_STATE` for bad TIME_0 bits or a high
  word that does not settle in eight tries. A pre-GSP GPU without an active engine has no PTIMER access and gets
  `NOT_SUPPORTED`. The time is ~0 in each case. PTIMER is not started again. This applies to a pre-GSP GPU and to the
  default GSP path (`gsp_route.rs`). The older session path (`gsp_bringup::forward_escape`, for example with
  `ga10x_gsp=0`) sends the control to GSP-RM.
  On a pre-GSP GPU, `0x20800406` returns OK with paired CPU and GPU times. Clocks 1 and 2 take the requested number
  of samples. With a count of 0 they read neither clock and return OK even if the GPU is lost. Clock 3 takes one
  sample for any valid count, including 0. If the CPU clock is unavailable, the engine is inactive, the GPU is lost
  or its timer cannot provide a stable value, the driver writes `(0, 0)` for that sample and continues.
- **Registers of `0x20800406`, stock:** for clocks 2 and 3 (`_nv059580rm` and
  `subdeviceCtrlCmdTimerGetGpuCpuTimeCorrelationInfo_IMPL`) stock reads the high word once, then only the low word
  between two CPU times, and the high word again after the third sample. If it changed, all three are taken again. On
  GV100 stock reads `NV_USERMODE_TIME_0` and `_1` (`0x810080`, `0x810084`) for these clocks while
  `PDB_PROP_GPU_NV_USERMODE_ENABLED` is set (`tmrGetGpuPtimerOffset_GV100`, `_nv059609rm`, `_nv059606rm`), and
  `0x9400` and `0x9410` while it is not.
- **Registers of `0x20800406`, nvdriver:** each GPU time is one checked read of high, low and high word, so at least
  three registers lie between two CPU times. GV100 always uses `0x9400` and `0x9410`. The CPU time is the start plus
  half of the gap; stock halves the sum of both times, which is the same as long as the sum fits in 64 bits.
- **Why:** a caller cannot tell ~0 or 0 with OK from a time. `0x20800406` is the exception, also for a lost GPU and a
  timer that gives no clean value: NVML sends it with the OS time when it sets up a GPU (580.178.04 `libnvidia-ml.so`,
  `cDmalDeviceInit`, 0xa2430, disassembly), and the first versions of `nvmlInit` (0x93c00), `nvmlDeviceGetCount`
  (0x93f70) and `nvmlDeviceGetHandleByIndex` (0x941e0) stop at the first GPU whose setup fails, except for missing
  permission. An error would hide the healthy GPUs after it. Stock can do that for a lost GPU, but nvdriver also reads
  a PRI error word in TIME_1 as a lost GPU, which stock does not. The registers: `0x20800406` uses the read that
  `0x20800403` has, with its checks, and stock reads the same two registers on GV100 without the property.
- **Stock's likely reason:** guess: the wrapper has always returned OK, and its callers do not check the time. For the
  registers also a guess: one register between two CPU times keeps the gap short, and the usermode page is the
  timer that user space reads on GV100.
- **Suspect it when:** a program that asks for the GPU time gets RM status `0xf` or `0x40`, or `0x56` on a pre-GSP GPU
  that is not active; or `0x20800406` returns OK with a CPU and GPU time of 0, also for a GPU that is lost.
  The registers: converted GPU times for clocks 2 and 3 are less exact than on stock by about two
  register reads, or a GV100 gives times that do not agree with its usermode timer.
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

### SD-39: system sleep waits at most 12 s for calls inside the driver, then refuses
- **Stock:** suspend takes `nv_system_pm_lock` for writing (`nv.c`, `nv_set_system_power_state`, 620.73.04) and waits
  for the tasks inside without a limit. Every file operation takes it for reading.
- **nvdriver:** the same, with one gate for the RM API and UVM files (`entry_gate.h`), but the wait ends after
  `NV_RS_GATE_DRAIN_MS` (12 s, just above one GSP RPC timeout). GPUs that suspend in parallel share these 12 s.
  The gate then opens again, which can take one RCU grace period more for each of them, and the suspend fails with
  `-EBUSY`, before anything on the GPU was touched. The gate closes in the device's suspend callback, not in the
  procfs interface nvidia-sleep.sh uses, which nvdriver does not have.
  Once this wait ran out for one GPU, every GPU that closes the gate later in the same attempt refuses too, before it
  is touched. Any other failure of a device that suspends in parallel does not stop them, as in stock.
  Opening the control or the UVM node does not wait: both are misc devices, so a sleeper would hold the kernel's
  `misc_mtx`, and these opens set up host memory only. Stock's nodes have their own major numbers.
- **Why:** a GPU reset will close the same gate, and it must be able to give up when a call never returns.
- **Stock's likely reason:** Guess: its lock is an rwsem, which has no bounded write wait.
- **Suspect it when:** the machine does not go to sleep and dmesg shows `system sleep refused: a call into the driver
  did not finish`. The call that did not return is the fault to look for. `it was refused for another GPU` follows
  from that on machines with several GPUs.
- **Code:** `kernel-open/nvidia/entry_gate.c`, `kernel-open/nvidia/pci_driver.c` (`nv_rs_pm_system_suspend`).
- **Status:** open.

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
  When such a program exits, UVM gives its memory back without an unmap or an `UNSET_PAGE_DIRECTORY`, which the new
  GSP-RM could not confirm (`SysmemPageTree::lost_and_stopped`); after a stop that was not confirmed it stays held.
- **Why**: nothing saves GSP-RM's state or the video memory yet.
- **Stock's likely reason**: users expect their programs to survive a sleep.
- **Suspect it when**: a program loses its GPU context or stops with Xid 45 in its notifiers after a system sleep.
- **Code**: `gsp_route::fail_channels`, `gsp_route::free_firmware_clients`, called by `Ga10xGpu::teardown`.
- **Status**: Open.

### SD-170: `s2idle_keep_gpu` leaves a GPU in use powered during suspend-to-idle

- **Stock**: with `EnableS0ixPowerManagement=1` the GPU enters GC6 in suspend-to-idle: video memory stays in self-refresh
  and the rest of the GPU is off (610.57.04 `RmGcxPowerManagement`). Otherwise the memory is copied to system memory.
- **nvdriver**: neither exists. By default a sleep ends the programs (SD-48). With `s2idle_keep_gpu=1` the GPU stays in D0
  with GSP-RM running, only if the system is on AC power when the sleep starts and a program has a GPU VA space in UVM.
  The kernel's `power_supply_is_system_supplied()` decides what AC power is: a desktop counts, but before Linux 6.4 not
  one with a wireless mouse or keyboard whose battery the kernel lists.
  Unplugging it during the sleep changes nothing: the GPU then runs on the battery until the system wakes. Hibernation,
  S3 and a sleep started on battery tear it down as before. The entry gate (SD-39) is closed for this sleep too. At resume GSP-RM must still run, or the GPU is torn down.
  If the GPU does not answer at all then, its DMA cannot be confirmed stopped: it is quarantined, and a later resume does
  not bring it back, even if it answers again. That takes a reboot.
  `s2idle_keep_gpu=2` drops both conditions, for a desktop whose compositor uses the GPU, and refuses S3 (`EBUSY`
  from `.prepare`, before any device is suspended) while the GPU has a session to lose. Hibernation is not refused.
- **Why**: suspend-to-idle does not cut the GPU's power, so its programs can go on without saving anything.
- **Stock's likely reason**: a guess: the power. An idle GPU in D0 draws several watts for the whole sleep.
- **Suspect it when**: the system draws more power or gets warm in suspend-to-idle on AC power.
- **Code**: `kernel-open/nvidia/pci_driver.c` (`nv_rs_pm_stays_on`, `nv_rs_pmops_prepare`).
- **Status**: Open.

### SD-190: `sleep_save_vram=1` saves all video memory during a suspend, only for a GPU that a CUDA program uses

- **Stock**: 580.178.04 always keeps the programs' objects in a suspend. What of their video memory is saved follows
  `NVreg_PreserveVideoMemoryAllocations` (`kernel-open/nvidia/nv-reg.h`); only allocated memory is copied
  (`memmgrSavePowerMgmtState_KERNEL` in `mem_mgr_pwr_mgmt.c`). `nv_preempt_user_channels` in `kernel-open/nvidia/nv.c`
  revokes the programs' mappings and stops their channels at once, without a wait for running kernels.
- **nvdriver**: by default a sleep ends the programs (SD-48). With `sleep_save_vram=1` (GB20x with the 580 GSP-RM) the
  programs are paused, all video memory is copied to system memory, allocated or not, and GSP-RM saves itself. If any
  step fails the GPU is torn down as before. A hibernation does the same, so its image has the saved memory in it: it
  needs that much more swap space and time. One GPU at a time is saved, the first that
  gets the memory for it before the programs are frozen.
  A GPU without a CUDA program is torn down as before, also when a graphics program uses it, and so is every GPU while
  video memory is exported to another device as a dma-buf (RM exports; not the PRIME path of the DRM driver). A GPU
  with the replayable fault service (`uvm_r620_faults`) is not saved either: unless `s2idle_keep_gpu` keeps it powered, it
  is torn down. On resume or restore the driver opens the entry gate (SD-39) before user tasks run again.
  If hibernation stops after the snapshot, the saved GPU stays off until the post-hibernation notifier runs.
  User tasks can already be running then, so calls to other GPUs can wait at the same gate while the notifier
  tries to power on the saved GPU. After two failed attempts the driver gives up the programs' state and opens
  the gate. Calls find no such GPU and accesses to its BARs end with SIGBUS. The driver retries every 5 s and
  restarts the GPU when it powers on. Before the kernel
  freezes the programs it takes their BAR mappings away and waits up to 5 s until GR0 is quiet for 20 ms, so that no
  running kernel is interrupted, not even one that spins until its program's CPU side writes a flag.
  A restore that fails restarts the GPU without its programs. While an open of the diagnostic node holds the GPU
  that is refused, so it is tried again every 5 s and the programs stay blocked until then.
  A GPU that does not get quiet before the freeze, or is busy again after it, is torn down instead of saved. The page list of GSP-RM's own video memory
  has to fit four RPC records (about 127 MiB); a GPU with more is torn down too.
- **Stock's likely reason** (a guess): it tracks every allocation, so it can copy less, and it has to serve systems with
  less free memory than video memory.
- **Why**: a program with a GPU VA space in UVM is what cannot start over by itself.
- **Suspect it when**: a suspend fails or takes long with little free system memory, or a program computes wrong results
  after a sleep. A kernel of about 5 ms that the pause does interrupt never ends, with stock 580.196.07 neither.
- **Code**: `kernel-open/nvidia/pci_driver.c` (`nv_rs_pm_saved`), `src/nvidia/kernel/ga10x_scrub/sleep_copy.rs`.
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

### SD-44: AUX sequences are serialized per output, not under one global lock
- **Stock:** NVKMS runs every ioctl, KAPI call and deferred work item, hotplug included, under one `nvkms_lock`
  (`nvidia-modeset-linux.c:549-553, 1073`, 620.85.02). The RM hotplug callback only schedules that work
  (`nvkms-rm.c`, `ReceiveHotplugEvent`). No two DisplayPort AUX sequences of any two outputs ever overlap.
- **nvdriver:** one mutex per output (`dp_aux_lock`) covers a capability refresh, a link training with its DSC and
  FEC enable, a DSC/FEC teardown and an EDID read. Sequences of different outputs may overlap. The hotplug callback
  only schedules work, as in stock, on a queue that a system suspend freezes. Plug events that arrive before that work
  runs are merged into one, which can name several outputs. Not covered: AUX transfers that RM clients issue themselves,
  and any that GSP-RM does inside the probe's `GET_CONNECT_STATE`.
- **Why:** training can take over a second. A device-wide lock would let the AUX refresh of one output hold up the
  modeset, and with it `commit_lock` and the page flips, of another.
- **Stock's likely reason:** guess: one lock for all of NVKMS is simple, and DPLib was not written to be reentrant.
- **Suspect it when:** AUX transfers or training fail only while a second DisplayPort output is probed or trained.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`dp_aux_lock`, `kms_dp_aux_mutex`,
  `kms_hotplug_work_fn`).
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

### SD-98: teardown stops the display FE by clearing the instance memory pointer, and the next session writes it back
- **Stock:** RM writes the display instance memory pointer (FE `0x610010` enable and aperture, `0x610014` address >> 16)
  once, at GPU state init, through `NV2080_CTRL_CMD_INTERNAL_DISPLAY_WRITE_INST_MEM` (620.85.02
  `disp_inst_mem.c:362-399`, `instmemStateInitLocked`); it is not written on a channel allocation. nvidia-modeset
  never touches the FE: it frees its channels through RM.
- **nvdriver:** when the last NVKMS client of a GPU closes, teardown keeps `0x610010`/`0x610014` live through
  pushbuffer detach (`nv_rs_modeset_gsp_detach_pushbuf`) and RM channel/client free (`#2048`), then saves the values
  it read per GPU (`kms_save_disp_instmem`) and clears both registers before freeing pushbuffer DMA (`#1181`). The
  next display session on that GPU writes them back, address first, before its first RM object, but only while both
  registers still read 0.
- **Why:** the clearing keeps the FE from polling channel memory that is being freed, so the next driver can allocate
  its core channel (on TU106 stock's core channel alloc failed with `NV_ERR_TIMEOUT` after a session that scanned
  out). Without the write-back every later session in the same load fails: `[O]` on an RTX 3090 the new core channel
  stopped at GET `0x50` of PUT 200 ("core channel init did not complete", no windows, ALLOC_DEVICE `-EIO`).
- **Stock's likely reason:** RM owns the register for the GPU's lifetime and nothing else writes it.
- **Suspect it when:** a display session after the first one in a load logs "core channel init did not complete", or
  "display instance memory pointer restored" is followed by display faults (the kept pointer no longer matches RM's
  instance memory, for example after a GPU reinit that left both registers 0).
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_put_device_locked`, `kms_save_disp_instmem`,
  `kms_restore_disp_instmem`).
- **Status:** open.

### SD-15: SET_FLIPLOCK_GROUP is refused
- **Stock:** 580 `SetFlipLockGroup` (`nvkms.c:4753-4840`) validates the request (devices, disps, active heads, modeset ownership) and `nvSetFlipLockGroup` enables hardware fliplock across the requested heads.
- **nvdriver:** returns `-EINVAL` for every request, with a one-time warning. Stock's own failures are also `-EINVAL`, so only a valid request differs.
- **Why:** nothing in `nvidia_rs_modeset` drives fliplock yet. 620 changed the layout (328 -> 72 bytes), so 620 clients are refused before the handler.
- **Stock's likely reason:** guess: fliplock keeps multi-head flips from tearing across CRTCs that share a swap group.
- **Suspect it when:** a multi-head or framelock client (nvidia-settings, a VR compositor) fails to lock flips; dmesg shows "SET_FLIPLOCK_GROUP ... refused" (580 client) or "620 NVKMS cmd 58 (size 72) ... not ported" (620 client; logged once per command).
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`nv_rs_modeset_set_fliplock_group`).
- **Status:** open.

### SD-33: 620 clients cannot subscribe to NVKMS events
- **Stock:** 620 `DECLARE_EVENT_INTEREST` selects the events a file queues, and `GET_NEXT_EVENT` drains them. `DECLARE_DYNAMIC_DPY_INTEREST` succeeds without doing anything (620.85.02 `nvkms.c`: `DeclareEventInterest`, `GetNextEvent`, `DeclareDynamicDpyInterest`).
- **nvdriver:** all three return `-EINVAL` to a client that allocated its device with a 620 version string. 580 clients are served.
- **Why:** the 620 `GET_NEXT_EVENT` layout is not ported. If a subscription were accepted, the first hotplug would leave `poll()` readable for ever. For the same reason interest that a client declared before its first `ALLOC_DEVICE` queues nothing once that call selects the 620 ABI.
- **Stock's likely reason:** not applicable, this is a missing port.
- **Suspect it when:** a 620 client does not notice a monitor being plugged in or removed; dmesg shows "620 NVKMS cmd 15" or "cmd 32 ... not ported".
- **Code:** `src/nvidia/src/nvkms/mod.rs` (`CMD_620_TO_580`), `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`nv_rs_modeset_broadcast_hotplug_event`).
- **Status:** open.

### SD-99: the surface of a vblank semaphore control is imported when the control is enabled
- **Stock:** `REGISTER_SURFACE` with `useFd` imports the RM object at registration (580.178.04 `nvkms-surface.c:506-526`); enabling a control only maps that surface for the CPU (`nvkms-vblank-sem-control.c:266-277`).
- **nvdriver:** registration keeps the exported `struct file`; `ENABLE_VBLANK_SEM_CONTROL` imports the object from it, without a temporary user fd, and maps it. Video memory is used only when a BAR1 mapping of it already exists.
- **Why:** most registered surfaces never get a control, and no new BAR1 space is taken for one that does.
- **Stock's likely reason:** guess: one import serves every later use of the surface.
- **Suspect it when:** `ENABLE_VBLANK_SEM_CONTROL` fails on a surface that was registered without an error.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (comment `stock divergence SD-99`).
- **Status:** open.

### SD-73: memory stays allocated while GSP-RM has not confirmed the free
- **Stock:** `FreeSurfaceEvoRm` ignores the status of `nvRmApiFree` for a surface's memory (580.178.04
  `src/nvidia-modeset/src/nvkms-surface.c:146`), and RM only asserts GSP-RM's answer before it deletes its own object
  (`clientFreeResource_IMPL`, `src/nvidia/src/libraries/resserv/src/rs_client.c:843-849`).
- **nvdriver:** if the free of a framebuffer's memory object or context DMA is not confirmed, the display module keeps
  the video memory it took with `nv_rs_modeset_vram_alloc`, or the system pages mapped for scanout. They are freed when
  the free of the display's RM client is confirmed, or GSP-RM was confirmed stopped. If the display module is unloaded
  before that, `nvidia_rs` takes them over and sends the client's free again when the display module next opens the GPU.
  Not covered: the video memory of a framebuffer that is an RM object (class `0x0040`, the usual case). `nvidia_rs`
  frees that before it asks GSP-RM.
- **Why:** the display may still read the memory through the object that was not freed. If it were used again, the
  screen would show another program's data.
- **Stock's likely reason:** guess: a refused free is a bug in stock's own object tracking, hence the assertion.
- **Suspect it when:** video memory stays in use after a framebuffer is gone, and the kernel log shows `kernel RM escape
  0x29` with a status for a display thread; or after the display session or a module unload, with `root RM FREE failed
  for client` or `scanout backing parked for client`.
- **Code:** `kernel-open/nvidia-modeset/nvidia_rs_modeset.c` (`kms_retain_mem_entry`,
  `kms_release_retained_mem_list`), `kernel-open/nvidia/modeset_iface_exports.c` (`nv_rs_modeset_sysmem_park`).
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

### SD-113: the ECC state of a GV100 can come from bit 0 of `0x9a050c`, and UVM is told that ECC is on
- **Stock:** takes the ECC state from FECS register `0x409660`: bit 16 for the FBPA and 15 for L2 (`_nv031834rm`). A
  graphics unit is on with its own bit (12, 13, 14 and 17: `_nv033918rm`, `_nv033911rm`, `_nv033914rm`, `_nv033905rm`)
  or with its override byte, which `_nv044618rm` sets for all four once bit 15 or 16 is set and the checks pass: a VBIOS
  gate that is missing or open and, with bit 16 set, bit 4 of `0x9a050c` (`_nv044317rm`). `0x20800133` answers from the
  `EEN` object and a VBIOS bit (`_nv057868rm`). `0x20800157` (`_nv057879rm`) tests that bit first, then asks the same
  function for `EEN` (`_nv037256rm`), and every error becomes NOT_SUPPORTED. UVM is told ECC is on only if
  `0x2080012f` shows a supported unit and all of those enabled (`_nv046795rm`). No stock test of bit 0 of `0x9a050c` was
  found. `0x20800133` is NOT_SUPPORTED without `EEN`. On a virtual GPU (`_nv057869rm`) it is NOT_SUPPORTED, or the ECC
  state set for the guest and 1.
- **nvdriver:** only `0x2080012f` and, for units 8 and 9, `0x2080b402` use `0x409660`:
  all six units on if all six bits are set and those checks pass, or
  all off if none is set, the gate is open and `EEN` is valid. `EEN` is put together from its blocks like `IMG` and
  `OBD` (SD-104), so with overlapping blocks the answer can be OK with ECC off where stock says NOT_SUPPORTED, or the
  reverse. In every other state, after a failed read, with all ones or `0xbadxxxxx` in the word that holds the gate, and
  with `disable_ecc=1` (which skips these register and gate reads, but not that of `EEN`), the stored bit 0 of
  `0x9a050c` decides for all six together: on, or NOT_SUPPORTED. Stock then shows, with some bits set, a state for each
  unit; with all set but bit 4 clear, units 3 to 6 on and 0 and 1 zero; with a unit on but the gate closed,
  NOT_SUPPORTED, as with none on and no open gate or valid `EEN`. The retired pages and the ECC counters
  always use bit 0, except `0x2080b402` on a physical GV100: it refuses L2 and DRAM (units 8 and 9) while `0x2080012f`
  shows no unit on, where stock refuses each of the two by its own unit there (`_nv044862rm`). The places it accepts are
  stock's, but the counts behind them were read before the call: GPCs and TPCs from the fuses, where stock reads
  `0x120078` and `0x2608` of each GPC, and L2 slices from `0x14058c`, where it reads `0x140480` of each LTC. If the L2
  and FBPA counts could not be read, those of a full GV100 are used. Stock tests ECC in
  neither `0x2080b400` nor `0xc3e10101`. UVM is always told that ECC is on, except with `disable_ecc=1`. The
  parameter also clears the stored bit 0 at the first open, after activation. A later activation (system resume, runtime
  resume with `rtd3_enable`, open after a PCIe error) stores it as read; then only UVM is told off.
  `0x20800133` answers as stock on GV100 and on a Pascal board with a mounted InfoROM (Pascal: static reading only).
  Overlapping `EEN` blocks can change this answer too. A failed read, all ones or `0xbadxxxxx` in the word of either
  VBIOS byte (gate or default mode), and on GV100 a full InfoROM slot table also give NOT_SUPPORTED. A successful
  GSP-RM reply goes directly to the caller. Only the local fallback uses bit 0 for both words before
  activation (`runtime_engines=0`), with `disable_ecc=1`, on a virtual GPU, on a Pascal board without a mounted InfoROM
  (no free slot, or a state that the mount refuses and stock may accept, SD-97) and on every other chip.
  Where `0x20800133` uses bit 0, `0x20800157` is NOT_SUPPORTED if the VBIOS gate was taken as closed, else OK. If only
  the read of the gate byte fails, it gives 0, so the gate counts as closed, also for `0x2080012f`. On all other boards
  without GSP-RM `0x20800157` has the status of `0x20800133`, but it stays OK when only the read of the default mode
  fails. GSP-RM's NOT_SUPPORTED for it is final.
- **Why:** the scrub-done byte of a mixed state depends on the hardware scrub, which is not modelled, and no mixed state
  was ever recorded. On 2026-12-24 three GV100 had ECC off, every unit off and bit 0 set. With two switched to ECC on,
  bit 0 stayed set, and stock's `0x20800133` gave 1, 0 on one and 1, 1 on the other, where the VBIOS bit is set. No
  registry key in stock's handler for physical GPUs stands for `disable_ecc=1`.
- **Stock's likely reason:** not known.
- **Suspect it when:** `nvidia-smi` shows another ECC mode than stock on a GV100 or Pascal board, or N/A for the current
  and the pending mode (NVML fails the whole call when `0x20800133` fails), or ECC counters while the mode is Disabled,
  or N/A for the L2 or DRAM counts while that unit is on, or `0x2080b402` takes or refuses another GPC, TPC, LTC, slice
  or FBPA than stock, or UVM checks for ECC errors on a GV100 with ECC off.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`CMD_GPU_ECC_STATUS`, `CMD_GPU_QUERY_ECC_CONFIGURATION`,
  `CMD_GPU_QUERY_INFOROM_ECC_SUPPORT`, `CMD_ECC_GET_DETAILED_ERROR_COUNTS`), `src/nvidia/src/rmapi/nvml_ctrl.rs`
  (`read_gv100_ecc_units`, `read_ecc_modes`), `src/nvidia/kernel/rmapi_node.rs` (`finish_runtime_activation`,
  `refresh_ecc_modes`), `src/nvidia/kernel/uvm_interface_ffi.rs` (`register_live_gv100`).
- **Status:** open.

### SD-159: stock crashes on `0x2080b402` for units 32 to 35 without an Nvlink object, nvdriver answers

- **Stock:** 580.178.04, `_nv057610rm`. For units 32 to 35 it loads the Nvlink object from `GPU+0x2328` and calls the
  handler at `+0x778` of it, without a test for NULL (`0x5fb07c`). With the object, GV100's handler only returns
  NOT_SUPPORTED (`_nv047234rm`). Units 36 and up get INVALID_ARGUMENT (`0x5fb0c0`), and the object is not used.
  - Observed once, on 2026-12-24, on one Tesla V100 in a disposable VFIO guest: unit 32, location 0, sublocation 0 made
    the guest kernel fault with a NULL read at `0x778`, in `_nv057610rm+0xec`. Units 33 to 39 were not reached.
  - Observed on two Quadro GV100: no fault, NOT_SUPPORTED for units 32 to 35 and INVALID_ARGUMENT for 36 to 39.
  - Static reading only, each point by at least two readers: the missing test, the range of units, and that a board gets
    or loses the object at run time. When its constructor (`_nv047197rm`) returns NOT_SUPPORTED, `_nv030244rm` deletes
    the object, leaves NULL and goes on (`0x5d34ff`). Why that Tesla has no object was not established.
- **nvdriver:** a physical GV100 gives the two answers of the Quadro boards, with or without NVLink (seen on all three
  cards). For these units the handler looks at nothing but the unit. On other chips and on a virtual GPU the local
  handler does not check the unit and answers OK with counts of 0.
- **Why:** the answer does not depend on NVLink, and a fault is not an answer to copy.
- **Stock's likely reason:** guess: an oversight. Other handlers that use this object test it and return NOT_SUPPORTED
  (`_nv058626rm`).
- **Suspect it when:** a comparison of the ECC counts with stock ends in a kernel fault in `_nv057610rm`, or the stock
  side has no answers from unit 32 on.
- **Rule for comparisons:** send units 32 to 35 to stock only in a disposable guest, unless stock has already answered
  them on that same board with the same settings. Where stock is loaded on the host, the query panics the machine if
  `kernel.panic_on_oops=1`. Without that setting the driver's locks can stay held, and later opens can hang.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`gv100_ecc_place`).
- **Status:** open, to stay.

### SD-126: the video decoder capabilities have no VBIOS part, and an unreadable register is an error

- **Stock:** 580.178.04 builds the table of `NVDEC_GET_CAPS_V2` (`0x801c02`) once, at its first start of the decoder
  (`_nv018405rm`). Bytes 1 to 3 and some bits of byte 0 come from flags that `_nv037435rm` takes from the VBIOS. It stores
  the register word as it is: `0xbadf1201` on a GTX 750 Ti whose decoder was still held in reset.
- **nvdriver:** reads the fuses and the decoder register for each request. The VBIOS bits are 0. A PRI fault word
  (`0xbadXXXXX` or all ones), or no running engine, gives `NOT_SUPPORTED`. nvdriver does not release the decoder of
  a GM107 from reset, so this can be the only answer there.
- **Why:** the low bits of a PRI fault word look like codecs. The VBIOS flags are not decoded yet.
- **Stock's likely reason:** guess: its next start of the decoder builds the table from good reads.
- **Suspect it when:** `cuvidGetDecoderCaps` fails, or names another set of codecs than stock on the same board.
- **Code:** `src/nvidia/src/rmapi/providers/nvdec_caps.rs` (comment `stock divergence SD-126`).
- **Status:** open.

### SD-156: GV100 encoder and decoder utilisation is one plain 1 s sample
- **Stock:** `0x20802087` answers 0 % before its first sample. When the host reads the counters, it mixes each
  new value of a video counter with the last one: `(new + 2 * last) / 3` (`_nv050960rm`). With PMU samples the
  period is shorter (167 ms on a P40, run offline).
- **nvdriver:** the busy share of the last second, not mixed, with the period 1 s. Before the first sample, and with
  no engine running, `NOT_SUPPORTED`, so `nvidia-smi` prints N/A.
- **Why:** 0 % would say that the engines were measured and were idle.
- **Stock's likely reason:** guess: the mix keeps its clock policy steady; the same counters feed that policy.
- **Suspect it when:** the encoder or decoder utilisation of a V100 moves faster than with stock, or is N/A in the
  first moment after the driver starts.
- **Code:** `src/nvidia/src/gpu/pmu_pmgr.rs` (`peek_video_idle_counters`), `src/nvidia/src/rmapi/nvml_ctrl.rs`
  (`perf_video_engine_sample`).
- **Status:** open.

### SD-150: the ECC mode cannot be changed on a chip without GSP-RM
- **Stock:** `0x20800134` (`nvidia-smi -e`) takes 0 or 1 and puts a changed mode into the `EEN` object (`_nv057900rm`,
  `_nv037402rm`), which goes to the InfoROM flash (`_nv013827rm`). Other values give INVALID_ARGUMENT, and no `EEN`
  gives NOT_SUPPORTED.
- **nvdriver:** answers NOT_SUPPORTED, or INVALID_ARGUMENT for `0xffffffff`, and writes nothing. A chip with GSP-RM
  sends the request to GSP-RM instead.
- **Why:** nvdriver does not write the flash of the InfoROM.
- **Stock's likely reason:** not applicable: it has the feature.
- **Suspect it when:** `nvidia-smi -e 0` or `-e 1` fails with Not Supported. Stock can change the mode; nvdriver then
  follows it.
- **Code:** `src/nvidia/src/rmapi/ctrl_ext5.rs` (`gpu_0134`).
- **Status:** open.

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

### SD-121: a scheduled channel stays on the runlist while its timeslice is written
- **Stock:** `0x0080170f` disables and preempts a scheduled channel, takes it off the runlist and unbinds it. Then it
  writes the word and does all of this in reverse (`_nv027720rm`). It stores the value in its software scheduler too.
- **nvdriver:** disables the channel and its group, preempts the group and writes only after a confirmed preempt. The
  channel stays bound and on the runlist. A runlist that cannot confirm a preempt (video engines on Maxwell, the
  runlists 1 to 5 on GV100) answers NOT_SUPPORTED (0x56), and nothing changes. Nothing else stores the value. After an
  error the channel runs again. Stock leaves it off, but its next group schedule enables every channel again
  (`_nv028267rm`); here a schedule of a group that runs does nothing.
- **Why:** a disabled channel after a confirmed preempt is off the GPU, which is what the write needs.
- **Stock's likely reason:** not known.
- **Suspect it when:** a program gets 0x56 for `0x0080170f` on a scheduled channel, or a new timeslice has no effect.
- **Code:** `src/nvidia/src/rmapi/channel.rs` (`set_channel_properties`). Chips without GSP-RM only.
- **Status:** open.

### SD-103: a channel's own GPFIFO schedule does part of what stock does
- **Stock:** `_nv019339rm` (internal control of 0xa06f0103) clears physical +0x3b0 (the delayed scheduling flag) for
  each parameter set except [1, 1, 1], and passes a list of one channel to `_nv028267rm`, with the skip and disable
  forms included. The disable forms do nothing to a channel that is not on the runlist, and answer OK.
- **nvdriver:** in a group that runs, the plain form [1, 0, 0] starts the one delayed channel. In a group that is not
  in use, the call schedules this channel and each member that is not delayed. Another delayed member stays out until
  its own schedule. The call also does this when the submission of a group schedule was not confirmed:
  that schedule is completed in the same submission, with the enable that a sibling still misses. The other forms start
  nothing in a group that is in use, and get the answer of the group schedule. Its checks come first: BUSY_RETRY for a
  group on runlist 0 while a GR reset is in flight, and INVALID_STATE when a member, also a delayed one, is a graphics
  channel in an external address space without its context binding. Then the answer is INVALID_ARGUMENT for [1, 1, 1],
  also for a group that runs, and OK for the rest. While a submission of the group is still to confirm, [1, 0, 1]
  submits the group's runlist again, and the forms that submit nothing get NOT_SUPPORTED. While a fault recovery of the
  group is not confirmed, no channel starts in it: the plain form and a group schedule answer OK and start nothing, and
  the allocation of a channel that would start at once answers BUSY_RETRY. A call that is refused or starts nothing
  before the first engine step keeps the flag, because the flag also records that the channel's free has no engine work
  to undo. A start that was tried clears it, also when the start fails, and the free then does the full stop. This
  includes a start that failed at a step for another member: the client asked for this channel's start, so the next
  group schedule can start it, as in stock after the call.
- **Why:** the partial work of the skip forms was not traced. One group schedule at a time keeps one retry state.
- **Stock's likely reason:** guess: bSkipSubmit and bSkipEnable let a client split one start into steps.
- **Suspect it when:** a client that sets NVOS04 flags bit 6 uses a skip form and its channel does not run, a disable
  form does not end the delay, a sibling runs before its own schedule, or a schedule after a fault answers OK and the
  channel does not run.
- **Code:** `src/nvidia/src/rmapi/channel.rs` (`Table::channel_schedule`, comment `stock divergence SD-103`).
- **Status:** open.

### SD-115: share policies are evaluated as if MIG were off, and a kernel destination's token by its process alone
- **Stock:** the share callback of a GpuResource (`gpuresShareCallback_IMPL`, gpu_resource.c:182-283) checks a
  RS_SHARE_TYPE_SMC_PARTITION policy with MIG in use against the GPU instances of the source's and the destination's
  devices. This includes the REQUIRE in the server's internal list (sharing.c:355-363), which then keeps a dup across
  instances from every user client. An RS_SHARE_TYPE_OS_SECURITY_TOKEN policy with a kernel destination compares the
  source token with the current task's (`cliresShareCallback_IMPL`, client_resource.c:187-216): its effective uid or its
  process.
- **nvdriver:** the resource server does not know whether MIG is in use. It evaluates SMC_PARTITION as stock does with
  MIG off: a REQUIRE is met and any other SMC_PARTITION policy is a GPU one. A kernel destination (the UVM bridge, the
  DRM fence import, modeset's requester check) is matched by the calling process only, because the check has no
  effective uid of the caller.
- **Why:** MIG partitions are managed in GSP-RM, and the share check runs without a view of them. The euid is taken
  once, when a client is created (`OsMemory::current_euid`), not at each check.
- **Stock's likely reason:** not applicable (the behaviour is stock's; nvdriver lacks the state).
- **Suspect it when:** with MIG enabled, a dup between clients of different GPU instances succeeds. Or a kernel-side
  user of an object shared by token, from another process of the same user, is refused.
- **Code:** `src/nvidia/src/rmapi/server.rs` (`Server::share_callback`, comment `stock divergence SD-115`).
- **Status:** open.

### SD-117: GM107, GP102, GP106, GP107 and GP108 list some classes that their stock list does not have
- **Stock:** lists `0xa0e0` and `0xa0e1` on these chips, and `0xc0e1` on GP102 too (`_nv030504rm`, `_nv030505rm`,
  `_nv030506rm`). `0xc3e0` and `0xc3e1` are only in the tables of later chips. GM107 has none of these five
  (`_nv030499rm`). It lists the channel classes `0xa06f` and `0xa16f`, and with a display `0x9470`, `0x9471`, `0x947d`,
  `0x917a`, `0x917b`, `0x917e` and `0x927c`.
- **nvdriver:** the four Pascal chips list `0xc3e0` and `0xc3e1` in the places of `0xa0e0` and `0xa0e1`, and leave out
  `0xc0e1`. All other classes in the list are those of stock. `0xa083` is not listed either: stock's PreInit
  deletes it on boards without virtual heads (`_nv030928rm`). GP104 has the stock list, also for these classes. GM107 lists
  `0xc3e0` and `0xc3e1` too, `0xb06f` as the only channel class, and of the display classes only `0x73`. A Tesla M10 lists `0xa083`;
  whether stock lists it there is not settled.
- **Why:** NVML picks its ECC code from the class list and takes the first of `0xc3e0`/`0xc3e1`, `0xc0e0`/`0xc0e1` and
  `0xa0e0`/`0xa0e1` that it finds (580.178.04 `libnvidia-ml.so`, disassembly). Our allocator accepts only the first pair.
  After these NVML takes `0x90e0`/`0x90e1`, which stock GM107 has; ours accepts them, but not their counter controls.
  CUDA takes the channel class from the list, and our allocator has no `0xa06f` or `0xa16f`. The display classes would
  be accepted without display hardware behind them.
- **Stock's likely reason:** not applicable: its allocator has the classes that it lists.
- **Suspect it when:** a client that knows only the Pascal ECC classes finds none on these chips, ECC counters on GP104
  are missing where another GP10x shows them, or a client finds no display or no known channel class on a GM107.
- **Code:** `src/nvidia/src/rmapi/providers/class_db.rs` (`listed_ecc_class`, `map_class_for_arch`),
  `src/nvidia/src/rmapi/gpu.rs` (`lists_displayless_class`).
- **Status:** open, until the allocator has the stock classes.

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

### SD-91: context buffers whose unmap or TLB invalidation failed are kept until the VA space retires
- **Stock:** the unmap has no result that the free could use. `shrkgrctxDetach_IMPL` unmaps the buffers when the channel
  goes (580.178.04 `kernel_graphics_context.c`, `kgrctxUnmapAssociatedCtxBuffers_IMPL`), through
  `kgraphicsUnmapCtxBuffer_IMPL` (`kernel_graphics.c:2018`) and, for the main buffer, `_kchannelClearVAList`
  (`kernel_channel.c`). Both end in `dmaUnmapBuffer_GM107` (`virt_mem_allocator_gm107.c:2904`), which drops the status
  of `vaspaceFree`. Below it `gvaspaceUnmap_IMPL` only asserts on a failed `mmuWalkUnmap` (`gpu_vaspace.c:2252`), and
  the void `kgmmuInvalidateTlb_GM107` gives up silently when the invalidation times out (`kern_gmmu_gm107.c:103`).
  `kgrctxFreeAssociatedCtxBuffers_IMPL` frees the main, PM and patch buffers with `memdescFree` once the context has no
  objects left, whatever became of the unmap. `kflcnFreeContext_IMPL` does the same with a falcon context buffer
  (`kernel_falcon.c:332-335`).
- **nvdriver:** `tsg_release` frees a group's main, PM and patch buffer only when the unmap and the TLB invalidation
  succeeded. Otherwise it records them with the root of their VA space, in a slot reserved before they were mapped; if
  there is none, they stay on the dead TSG slot, which is not reused. `retire_vas` frees them after a confirmed
  invalidation of the root and before the root's tables are freed. Buffers of a root that never retires wait for
  `release_all`, when the GSP-RM session ends. If a failed `gr_object_alloc` cannot take its mappings back, the live
  group keeps the buffers, and the next GR object in it gets `EBUSY`.
  The falcon context buffer of a video channel is recorded the same way (`unmap_falcon`), at the channel's release or
  when a failed `media_object_alloc` takes it back.
- **Why:** after a failed unmap or invalidation the GPU may still reach the buffers through `root`, and their pages would
  go to the next allocation.
- **Stock's likely reason:** guess: the channel is off the runlist by then, so nothing uses the context's mappings, and a
  GPU whose TLB invalidation times out is expected to be reset.
- **Suspect it when:** after a failed unmap or TLB invalidation, the kernel-side video memory stays in use although the
  clients are gone (`kernel-side video memory full` in dmesg), or a new channel group or GR object is refused.
- **Code:** `src/nvidia/kernel/ga10x_objects.rs` (`UnretiredGrBacking`, `record_unretired_gr_backing`,
  `drain_unretired_gr_backing_for_root`, `unmap_falcon`, `Tsg::retain_gr_backing`, comments `stock divergence SD-91`).
- **Status:** open. Tested on the host only.

### SD-182: a program cannot free anything in a client that used a GPU whose GSP-RM ended without a confirmed stop
- **Stock:** the free goes on whatever GSP-RM says. `clientFreeResource_IMPL` only asserts the answer and then deletes
  its own object (580.178.04 `src/nvidia/src/libraries/resserv/src/rs_client.c:843-849`), and with it the pages.
- **nvdriver:** `NV_ESC_RM_FREE`, the two frees of `NV_ESC_RM_VID_HEAP_CONTROL` and `NV_ESC_RM_UNMAP_MEMORY_DMA` answer
  `NV_ERR_INVALID_STATE` and do nothing in a program's client that has used such a GPU, whichever GPU the object is on.
  Another client of the same program that has not used it goes on as before. The client's memory stays allocated, also
  after the program has ended, until the stop of the GPU is confirmed. Nothing confirms it later for a GPU that stays
  quarantined, so then it takes a reboot.
  Not covered: the display module's own client, whose frees go on as before, so a buffer that the display writes to can
  be handed out again; and the program's memory on a second GPU, if the last close of that GPU's node comes before the
  close of its control node.
- **Why:** the GPU may still write to memory that the client had mapped on it, whoever gets the pages next.
- **Stock's likely reason:** guess: the falcons were reset just before, so a failed unload is taken as stopped (SD-49).
- **Suspect it when:** after a GPU was lost or `GSP-RM not confirmed stopped`, a program gets `NV_ERR_INVALID_STATE`
  (`0x40`) from every free in one of its clients, also for objects on its other GPUs, and that memory stays in use after
  it has ended.
- **Code:** `src/nvidia/kernel/rmapi_node.rs` (`refuse_quarantined_free`, comment `stock divergence SD-182`).
- **Status:** open. Tested on the host only.

### SD-102: GA10x context buffers that do not fit the kernel-side area come from 32 MiB chunks of the client heap
- **Stock:** each GR context buffer is its own allocation from the whole FB heap. 580.178.04
  `kgrctxAllocMainCtxBuffer_IMPL` creates it with `ADDR_UNKNOWN` (`kernel_graphics_context.c:1159`) and allocates it
  through `memdescTagAllocList` (`:1177`); the patch and PM buffers do the same (`:1246`, `:1335`).
- **nvdriver:** before a GR, 2D, inline-to-memory or media object, `rmapi_node::spill_top_up` lends the fixed
  kernel-side area 32 MiB, 2 MiB-aligned chunks of the client heap (at most 8, owned by internal client `KERNEL_SPILL`;
  above the BAR1 window when there is a free chunk there, else anywhere in the heap)
  until two context sets would be placed. After such an object or a free (`spill_after_free`) it gives an empty chunk back
  once the area alone would place four; every chunk goes back when the session ends with GSP-RM confirmed stopped
  (`on_ga10x_dma_quiesced`: suspend, a runtime park) or with the GPU.
  `Ga10xMem::alloc_ctx` puts GR and falcon context buffers in a lent chunk first, and in the area only while it keeps
  an eighth free (`ctx_headroom`) for page tables, instance blocks and USERD; with no chunk lent, anywhere in the area.
- **Why:** the area is sized for a fixed number of contexts (`plan_internal_vram_split`); on a 256 MiB BAR1 it filled and
  GR objects failed with `NV_ERR_NO_MEMORY` (#2489). Chunks keep the area's own bitmap allocator, and their context buffers are zeroed like the area's (`alloc_ctx_zeroed`).
- **Stock's likely reason:** stock has one heap (PMA) for RM and clients, so there is no area to outgrow.
- **Suspect it when:** free video memory reads up to 256 MiB lower than stock while context-heavy workloads run, a client
  allocation of nearly all free memory fails while context buffers are live, or dmesg shows `could not lend a client-heap
  chunk` or `kernel-side video memory full (in use, wanted, lent in use, chunks lent)` with 8 chunks lent, or
  `kernel-side video memory full (in use, wanted)` (a page table, instance block or USERD) while chunks are lent: the
  headroom was too small.
- **Code:** `src/nvidia/kernel/ga10x_mem.rs` (`SPILL_CHUNK`, `alloc_ctx`, `ctx_headroom`, `fits`, `spill_wanted`),
  `src/nvidia/kernel/rmapi_node.rs` (`spill_top_up`, `spill_lend`, `spill_after_free`), comments `stock divergence SD-102`.
- **Status:** open.

### SD-116: ACR unload image and PMU mappings kept after an unconfirmed PMU stop on GV100
- **Stock:** logs a failed ACR unload and frees the memory anyway. `_nv016972rm` frees the unload image on every path
  (the failure branch `0xa3fad2` joins the normal one at `0xa3f831`), and the shutdown `_nv000842rm` frees the PMU
  buffers (`_nv051856rm`) whatever the unload pass returned (580.178.04 `nv-kernel.o_binary`).
- **nvdriver:** differs on purpose. It frees the unload image only if its address was never given to the PMU, or if the
  unload succeeded and the PMU was seen reset and halted. The PMU mappings and their buffers follow the same stop rule.
  What is kept stays with its DMA context, even with bus mastering confirmed off.
- **Why:** a PMU that did not stop may still use this memory, and the next open turns bus mastering on before it resets
  the PMU. No PMU hang was seen on hardware; a PMU read of the freed image is not ruled out, a write neither found nor
  excluded. A halted PMU whose unload status is an error (GV100: SEC2 `MAILBOX0`) is kept too, with no known hazard.
- **Why there is no recovery owner:** it would release only BAR0. GV100 has no verified reset rule (SD-49), so the memory
  and its DMA token would stay, and the GPU would still need a successful unload. It would also let a rebind turn bus
  mastering on while the old PMU may still run.
- **What it costs:** the bring-up or session teardown fails. The next open on the same binding is allowed; if a protected
  region is still set, it only tries the unload again. Unbinding frees nothing: BAR0 stays claimed, so a rebind gets
  `-EBUSY`, and `rmmod` fails because the context holds the PCI lease that pins the module. Only a reboot clears this.
  Each case uses one of 160 module-wide DMA tokens; with none left, no new PCI DMA context can be created.
- **Stock's likely reason:** guess: it expects the unload to succeed and has no path that keeps the memory.
- **Suspect it when:** dmesg has `a DMA context was dropped open` and bring-up note `41430074` (bit 0: the image), then a
  rebind fails with `-EBUSY` or the module cannot be unloaded.
- **Code:** `src/nvidia/kernel/acr_bringup.rs` (`unload_step`, `cleanup`). **Status:** open.

### SD-141: the GV100 fan goes back to the card when our runtime ends, and an image that does not come up keeps memory
- **Stock:** PMU PostUnload `_nv052515rm` (580.178.04 `nv-kernel.o_binary`, `0xa1ab70`) starts the ROM's PreOS image
  (app 1) on the PMU, on a Tesla V100 too, and that image runs the fan. It does so whenever a loaded GPU state is
  unloaded: at the last close, and for standby and hibernate (`_nv031035rm`, `0x5e4362`). Not after a failed first open,
  and not while the GPU enters GC6 (`GPU+69e4` is 1, set only at `0x5e6ece`). It only logs a failed start
  (`0xa1acb9`), and waits for the image (`MAILBOX0` bit 8, 200 ms) only if `PMU+ee1` is set.
- **nvdriver:** the same start sequence and the same other skips, with these differences:
  - It runs when our runtime ends: at unbind or `rmmod`, because the runtime outlives the last close. Until then the PMU
    firmware we loaded has the fan. The image is read from the PROM at that point, in stock at the first open.
  - It does not run for a system suspend, a hibernate or a runtime suspend (`suspending()`): the PMU stays halted until
    the resume, as before. Nor when a resume fails after the ACR load, nor without a flush page. Not tried on a card.
  - It runs after a PMU stop SD-116 accepts, even with PMU mappings kept, also when a first open failed after ACR load.
  - It always waits up to 200 ms for `0x1598` bits 15:12 = 1 and `MAILBOX0` bit 8. If they do not come, or the start
    fails after the PMU got the addresses, both image buffers, the flush page (in `0x100c10`) and bus mastering stay.
- **Why:** the image must not lose memory it may still read. By our disassembly of two ROMs (one reader) it makes no
  external transfer after it sets the `0x1598` field, and sets bit 8, which the start cleared, later still.
- **Unknown:** what `0x137650` bit 24, which stock sets first, does; and whether stock has `PMU+ee1` set on these boards.
- **What it costs:** in the kept case the same as SD-116: `-EBUSY` at the rebind, and no `rmmod` until a reboot.
- **Stock's likely reason:** guess: a card without a driver must cool itself, and a failed open is not seen as an end.
- **Suspect it when:** the fan stands still in a suspend or after an unbind (no `41430060`, or not 0), `41430074` has bit 3, or the duty stays as it is after the last close, where stock's moves to the ROM's curve.
- **Note:** section 12.2 (b) of `analysis/closed-driver-580/acr-load-implementation-notes.md` does not apply to GV100.
- **Code:** `acr_bringup.rs` (`hand_back_fan`, `cleanup`). **Status:** open. To do: follow stock at a suspend; untried with the image running, and memory kept after a failed start should not go into one.

## VBIOS Fan 2.x admission

### SD-85 — Fan Cooler Table extent is checked before classification

- **Stock**: 580.178.04 `_nv000199rm` dispatches to `_nv013029rm`, which reads entries individually, skips non-cooler types and attempts insertion at each active entry's slot (loop at `0x2b4402`, insertion at `0x2b43f0`).
- **nvdriver**: Rejects an extent outside the PROM window before inspecting entries. A fully bounded table is confirmed passive at any count when every entry type was read successfully and none is active. A failed PROM read or a table above 32 rows with an active type returns unknown.
- **Why**: An active prefix cannot establish a valid cooler group from an oversized or truncated declaration. Confirmed passivity suppresses the legacy PWM fallback.
- **Stock's likely reason**: The stock loop constructs objects as it reads them and can report failures during the walk.
- **Suspect it when**: A truncated table or an oversized table with an active entry falls back to unclassified fan capability.
- **Code**: `src/nvidia/src/rmapi/nvml_ctrl.rs` (`PerfGroupTable::fan_coolers_built`).
- **Status**: Open.

### SD-145: a GV100 with a fan is reported without one

- **Stock:** 580.178.04 answers `0x2080852e` with the cooler mask and `0x2080852f` with the speed that it asks the PMU
  for (`_nv057639rm` `0x463880`). On two Quadro GV100 NVML shows one fan at 27 to 45 %, 1,010 to 1,699 rpm.
- **nvdriver:** answers `0x2080852e` with an empty mask and `0x2080852f` with NOT_SUPPORTED, as stock does for a board
  without a fan. NVML and `nvidia-smi` show no fan. The register pair `0x200d8`/`0x200dc`, which gives the fan speed of
  other chips here, is not read on GV100.
- **Why:** the pair is not the GV100 fan's. On both boards it stayed at `0x010000d8`/0, "active, 0 %", while stock
  turned the fan; a passive Tesla V100 holds the same words. No answer is better than a wrong speed, and the speed
  from the PMU is not wired yet.
- **Stock's likely reason:** not applicable: it has the PMU's answer.
- **Suspect it when:** `nvidia-smi` shows `N/A` as the fan speed of a Quadro GV100.
- **Code:** `src/nvidia/kernel/rmapi_node.rs` (`update_live_telemetry`), comment `stock divergence SD-145`.
- **Status:** open until the PMU's cooler status is published.

### SD-94 — Fan Policy ROM inspection preflights the last token and entire table

- **Stock**: 580.178.04 `_nv037435rm` updates the Fan Policy pointer after successful token unpack. `_nv013030rm` walks v1 rows individually, skipping types other than 1.
- **nvdriver**: The host view requires an admissible final BIT P v2 entry and the full declared table extent before inspecting a policy. Candidates are limited to E32 slots and references. The normal stock construction and controller checks are outside this view.
- **Why**: A malformed final token or truncated declaration cannot supply an authoritative policy candidate. Keeping raw references bounded lets callers check them independently.
- **Stock's likely reason**: Guess: stock needs no check up front because it handles each item as it reads it. `_nv037435rm` goes on to the next token when one fails to unpack. `_nv013030rm` builds an object for each type-1 row and returns an error at the first row it cannot read.
- **Suspect it when**: The checked host view refuses a malformed token or table whose earlier bytes contain a type-1 policy.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::gv100_fan_policy_candidates`).
- **Status**: Open.

### SD-119: some GV100 fan cooler rows are refused where stock would encode them

- **Stock**: 580.178.04 `_nv027035rm` keeps the whole word of `0x204b0` as the `MAXFAN` event mask (`0x4657c0`, `_nv059084rm` `0xa8a610`) when `OBJPMU+0x928` is set, as on GV100 (`_nv052503rm` `0xa11be8`), and `_nv051586rm` (`0x96daa0`) tests only bit 27 of `0x118f10`. A fault word passes both. Stock also encodes type-1 rows, other row lengths and other PWM sources, does not limit the PWM period (`_nv051645rm`), admits equal RPM or duty bounds when `OBJPMU+0x91a` is clear (`_nv027030rm`, `_nv027031rm`), and handles a nonzero floor duty behind `OBJPMU+0x926` and a board table (`_nv013272rm`, `_nv013273rm`). A cooler table header over 5 bytes lists cooler roles, and bit 0 of its ninth byte becomes byte `+0x0c` of the group (`_nv013029rm`, `_nv013262rm`). Each cooler object reads the registers for itself. A policy group whose table header names a slot without a policy fails (`_nv027128rm` `0x469167`, `0x4691a2`), and so does a table with more than one policy while `OBJPMU+0x92b` is clear, as on GV100 (`_nv013030rm` `0x2b4a13`). A failed or empty cooler group ends the fan setup before the policies (`_nv027163rm` `0x46de1b`). A SET clears its region and then fills it (`_nv017944rm` `0x942430`).
- **nvdriver**: The encoder of a class 0x16 row refuses all of these, and the group refuses a table header over 4 bytes. One refused row refuses the group before anything is written. The registers are read once for all rows. The named slots and the number of policies are not checked, and the policy group does not ask for a staged cooler group: the caller must. The region is not cleared first: every byte is written once, rows before the header.
- **Why**: A fault word is not a mask, and `0xbad.....` has bit 27 set, so it would pass as an enabled fan source. The other forms are in none of the eight VBIOS images seen, so there is no stock row to compare with.
- **Stock's likely reason**: Guess: stock trusts register reads after devinit, and one parser serves all boards.
- **Suspect it when**: A GV100 board with a fan gets no class 0x16 row although stock drives its fan.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::write_gv100_fan_cooler_set_row`), `src/nvidia/src/gpu/fan_cooler.rs` (`read_max_fan_event_mask`).
- **Status**: Open. In the module only the fan session code of `pmu_bringup.rs` uses the group writer. A refused board starts without fan control (SD-185).

### SD-144: a GV100 fan table with a row we cannot use is unknown, not passive

- **Stock**: 580.178.04 `_nv013029rm` builds cooler types 1 and 2 (`0x2b4253`, `0x2b4258`) and `_nv013030rm` builds policy type 1 (`0x2b4788`). Both skip every other type without an error. If no cooler or no policy is left, OBJFAN_INIT returns 0x56 (`_nv027043rm` `0x462eb8`, `_nv027079rm` `0x467b00`) and the open goes on without the PMU fan loop. Stock then looks for a `FAN_PWM` pin in the DCB (`_nv027162rm` `0x461bb5`) and can switch it on (`0x461dbd`). A GPIO row with the skip flag is not a pin for stock (`_nv059910rm` `0x2b6e40`), and stock takes the pin away again when `GPU+0x970` is set (`_nv027162rm` `0x461a60`, `0x461d5e`). Stock reads the pins from DCB 4.3 too (`_nv000066rm` `0x24d78c`) and from a GPIO table of version 4.0 (`_nv059910rm` `0x2b6b28`), and goes on without a pin when there is no DCB or no GPIO table. It also reads a policy table of version 2.x (`_nv000200rm` `0x2b5126`) and treats a cooler table header of 5 bytes like one of 4 (`_nv013029rm` `0x2b4196`, `0x2b4470`).
- **nvdriver**: Only type 0 is an empty row. Any other row that our SET encoders refuse (SD-94, SD-119) makes the cooling class unknown, as does a cooler without a policy or a policy without a cooler. So do a policy table of version 2.x, a cooler table header of 5 bytes, more than 32 cooler rows beside a policy, and two empty tables on a board whose GPIO table has a `FAN_PWM` row, with or without the skip flag, or whose pins we cannot read: no DCB, a DCB that is not 4.0 to 4.2, no GPIO table, or a GPIO table that is not version 4.1 with complete rows.
- **Why**: "Passive" means that nothing on the board needs a fan command. A row we do not understand cannot show that, and neither can a fan pin that we would leave alone.
- **Stock's likely reason**: Guess: skipping unknown types lets one parser read tables with newer row types.
- **Suspect it when**: A GV100 board is reported with an unknown cooling class although stock runs it without the PMU fan loop.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::gv100_fan_table_summary`, `RomRows::fan_slots`).
- **Status**: Open. SD-185 says what an open does with an unknown board.

### SD-185: what a GV100 open does when its fan cannot be turned on

- **Stock:** 580.178.04 `_nv027073rm` sends the cooler SET (`0x45d999`), the policy SET (`0x45d9f6`) and FAN_LOAD(1)
  (`0x45da3c`) and stops at the first error. The engine loop accepts 0 and 0x56 (`0x5dc4d8`); any other status fails the
  first open. The THERM client comes first: the fan client needs its bit 0x23 (`_nv016254rm` `0xa68a94`), which follows
  THERM's own SETs (`0xa68b7f`, `0xa68bbe`). After a failed THERM SET the bit stays clear, so no fan command is sent.
  One caller drops that status (`_nv059144rm` `0xa68dfe`); whether something else then ends the open is not established.
  A third fan group (`0x45dac7`) is never filled on a GV100: that needs `PMU+0x91b` (`0x46de38`).
  FAN_LOAD needs `PMU+0x919`, else the status is 0x40 (`0x45da27`).
- **nvdriver:** `runtime_pmu_fan_start` sends THERM classes 0x22 and 0x23 (unless the voltage load did), then stock's
  three commands, with stock's rule for the status. The differences:
  - A reply that is not clean fails the open whatever its status (SD-28). So does a 0x56 for a command never sent.
    After a failed first open our teardown runs: fan close (SD-135), confirmed PMU stop, hand-back (SD-141).
  - A failed THERM group fails the open too: without it the fan cannot be controlled.
  - THERM's other commands are not sent. Two cards followed their ROM curve without them in a reference run.
  - An unknown board (SD-144) goes on without fan control. So does any board with `v100_fan_control=0`.
  - Without a ROM image the open fails if bit 27 of `0x118f10` is set, or cannot be read. If it is clear, the open
    goes on. The image is missing if the PROM read failed, or if the PMU still ran at that point: the ROM's image was
    asked to stop and did not halt within 10 ms (bring-up note `4143002c`).
  - Each of these cases logs one line. A board that its ROM calls passive logs nothing.
  - It comes after our voltage step, which may fail without failing the open. If that step stops the PMU, the fan
    commands fail too, and the open of a board with a fan now fails. Before, it went on at 1290 MHz.
- **Why:** a card under load whose fan stands at one speed can overheat. Devinit sets bit 27 on cards with a fan: read as
  1 on two Quadro GV100 and as 0 on a passive Tesla V100.
- **Without control for a moment:** from the stop of the ROM's image, in the ACR load, to FAN_LOAD(1), the fan keeps its
  last duty. On one card that was about 1 s, 25 ms of it after the PMU answered. Stock stops the image at the same place
  and sends THERM's SETs before its fan SETs; how long that takes is not measured.
- **Each start is a new one:** the first open after a bind, a resume and a runtime resume all run the whole start, with a
  new session and a new FAN_LOAD(1). If the fan start fails at a resume, the resume fails and there is no hand-back
  (SD-141): the fan keeps its speed until a later resume works.
- **At the end:** the voltage restore comes before the fan close. Stock's order there is not established.
- **Stock's likely reason:** guess: one rule for the whole engine loop.
- **Suspect it when:** a first open or a resume fails with -5 and the log has `GV100 fan ... so the open fails`.
  `v100_fan_control=0` lets it go on without fan control. Status 0xc0: the PMU had stopped or its queue had failed
  before the named step, which was not sent. The voltage line above it has the cause.
- **Code:** `src/nvidia/kernel/pmu_bringup.rs` (`runtime_pmu_fan_start`, `pmu_fan_start_commands`), comment `stock
  divergence SD-185`. **Status:** open. This starts a fan session, so SD-135's "Nothing starts a fan session yet" is out
  of date.

## VBIOS thermal channel admission

### SD-168: the clock samples of Maxwell and GP102 to GP108 are clocks that were read, not programmed

- **Stock:** 580.178.04 adds a record to a ring of 100 for each clock change that it programs (`_nv021137rm`, called
  from `_nv050280rm`). `0x20809040` (`_nv057543rm`) returns the ring. A record has the PTIMER time, and flags and a
  source for each clock. A started card has at least the record of its first change.
- **nvdriver:** the live telemetry (`update_live_telemetry`) adds a record when the clocks that it reads differ from the
  last record. It runs at the end of the start and then about five times per second (every 200 ms). A shorter change can
  be missed, and the time is the time of the reading. The flags and the source are 0. There is no record if one of the
  two clocks cannot be read, so GP104 and GP108, whose memory clock nvdriver cannot read, have an empty log. The log
  starts empty at each activation. The graphics clock has the domain of `0x20809064`: plain on GM107, where stock's captures (Tesla M10, Quadro K1200) have the doubled one.
  GP100 (left to #2277 and #1792), GV100 and GV11B keep `INVALID_STATE`; the telemetry still fills a log for GP100 and
  GV100 that no control returns.
- **Why:** nvdriver does not program the clocks of Maxwell and Pascal, so there is no change to log. The samples are what
  the driver reads: on Maxwell the graphics clock of the PLL, on Pascal the graphics clock that is requested (`0x132a58`).
  The clock that a Pascal card runs at can be lower than the request.
- **Stock's likely reason:** guess: the log is for changes that the driver decides.
- **Suspect it when:** `nvidia-smi -q -d CLOCK` shows one clock sample and a duration of 0.00 sec, or "Not Found".
- **Code:** `src/nvidia/src/rmapi/clock_log.rs` (`ClockLog`, comment `stock divergence SD-168`),
  `src/nvidia/kernel/rmapi_node.rs` (`update_live_telemetry`).
- **Status:** open.

### SD-140: GP102 to GP108 answer the video clock as NVDCLK, from the requested SYS clock
- **Stock:** `0x20809064` gives SYS2CLK at 50 % for the public video clock (recorded on GP102, GP104 and GP106), and
  `0x20809004` gives the actual SYS2CLK.
- **nvdriver:** on GP102 to GP108 except a Tesla P40 or P4 whose clock tables were read, `0x20809064` still names
  NVDCLK at 100 %, and `0x20809004` answers NVDCLK with the SYS clock. The shown value is the same half of SYS2CLK. It
  comes from the frequency request in `0x136e58`, which can be one step (12.7 MHz) above the actual clock in P0. Until
  the first read of that register a query for SYSCLK or NVDCLK alone (on a Tesla P4 also SYS2CLK) gets
  `NOT_SUPPORTED`, and a list gets 0 for them.
- **Why:** NVML joins several clock tables by domain. nvdriver has them in stock's doubled domains only for GP100 and
  the Tesla P40 and P4. The status before the first read is our choice: it shows N/A in place of the clock of another
  chip.
- **Stock's likely reason:** guess: SYS2CLK drives the video engines on these chips.
- **Suspect it when:** a program asks `0x20809004` for NVDCLK itself, or the video clock in P0 is 12 or 13 MHz higher
  than under stock.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`video_clock_is_sys`, `CMD_CLK_GET_INFO_V2`).
- **Status:** open.

### SD-106 — Thermal ROM selection requires disjoint, complete table rows

- **Stock**: 580.178.04 `_nv013051rm` normalizes short device strides to three bytes during the iteration. The extended channel and adjustment readers (`_nv000263rm`, `_nv000261rm`) advance by the declared stride and read their fixed formats individually.
- **nvdriver**: Checks the complete declared extent against the owned ROM and rejects strides smaller than the fixed row formats.
- **Why**: The slot selector must establish each row's byte span before using it as a source of GPU bounds and calibration.
- **Stock's likely reason**: The existing firmware reader checks individual format reads as objects are constructed.
- **Suspect it when**: A truncated or overlapping thermal table makes checked device-0 slot selection unavailable.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`Vbios::p_v1_rows`, comment `Stock divergences SD-106 and SD-94`).
- **Status**: Open.

### SD-105 — GV100 class 0x23 SET image uses host admission and ROM device kinds

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv000263rm` tests whether `_nv013051rm` left an object for the row's device at THERM `+0x7188` (`0x2a4978..0x2a49cb`). Without one, a class-1 row becomes a hole if THERM `+0x351` is set (`0x2a498f`, `0x2a4996`), otherwise the group fails. `_nv013051rm` sets that flag when it drops a device of kind 0x41 or 0x43..0x46 (`0x2a2bf4`). It returns 0x40 on a device row of kind 0x20, 0x21, 0x40, 0x42 or 0x60 (`0x2a2af4`). What stock does after that status was not traced beyond `_nv000264rm` passing it up.
- **nvdriver**: Three differences. (1) Admission: the caller's `admit` callback, a host-side gate with no stock counterpart, must accept every row on a device other than device 0. Device-0 rows are emitted without it. (2) Refusals where stock can send an image: a class-1 row on a drop kind is refused with the flag set or clear, while stock leaves a hole if it dropped that device and goes on to parse the row if it kept it (`0x2a49cd`). Class-1 rows on device 0 of kind 2, 3, 0x70 or 0x71, on kind 1 at a non-zero ordinal, and on kinds 4, 5, 0x72 and 0x73 are refused too. (3) An image where stock's device parser fails: only devices that a class-1 row references are checked, so an unreferenced device of one of the five kinds that return 0x40 does not stop the image.
- **Why**: The ROM gives device kinds, not the platform state that decides which devices stock keeps, and the encoder supports only five device classes.
- **Stock's likely reason**: Guess: stock constructs the device objects first, so a null test is enough and needs no separate gate.
- **Suspect it when**: The encoder refuses a ROM for which stock sends a class 0x23 SET, or returns an image for a ROM whose device table stock rejects with 0x40.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`rom_device_missing`, `write_therm_channel_group_image`, `require_thermal_gpu_device0`).
- **Status**: Open. Host-only encoder. Its image matches the stock captures of boots 04, 06 and 0c.

## PMGR power policy

### SD-75 — GV100 class 0x29 SET uses initial host policy state

- **Stock**: 580.178.04 `nv-kernel.o_binary` `_nv053486rm` and `_nv053533rm` serialize live policy state and client counts. `_nv051580rm` and `_nv029968rm` resolve the logical GPIO function to its lowest registered pin. `_nv053694rm` and `_nv015719rm` account for violation clients.
- **nvdriver**: Encodes initial client counts and the PMGR PWM clock from the matched boot profile and computes violation references from ROM tails. Extended type-0 SETs require the host's nonzero ordered TGP envelope capped at 1,000,000 mW. Unsupported type-0 parameters, duplicate physical pins (SD-54), and conflicting PWM modes are refused. Other layouts use the existing V100 encoder.
- **Why**: Initial SET encoding has ROM data and no live RM policy graph.
- **Stock's likely reason**: Guess: serializing live objects supports policy updates and board-specific GPIO routing.
- **Suspect it when**: Policy counts differ after reconfiguration or an extended envelope or GPIO route refuses replay.
- **Code**: `src/nvidia/src/gpu/gv100_pmu_tables.rs` (`pwr_policy`, `pwr_policy_gpio`, `visit_pmgr_gpio`).
- **Status**: Open. The full class 0x29 payload matches all three ROM-matched stock captures.

### SD-129: without GSP-RM the power source is AC until a client sets it
- **Stock:** `0x2080205a` returns the state at `Perf+0x8e0ec`. The start of Perf (`_nv050970rm`) sets AC on a desktop GPU
  and battery on a notebook GPU (`GPU+0x94c`). `0x2080205b` and power events of the board change it (`_nv050979rm`), and
  each change sets the utilization thresholds and the allowed P-states again.
- **nvdriver:** AC on every GPU without GSP-RM. `0x2080205b` changes the reply and nothing else, and the value stays when
  the GPU stops and starts again. No power event reaches it.
- **Why:** no notebook flag is read without GSP-RM, and only the GSP-RM route follows the ACPI power source.
- **Stock's likely reason:** guess: a notebook GPU starts with the lower limits and gets the higher ones when the system
  says that it is on AC.
- **Suspect it when:** NVML says AC for a Maxwell, Pascal or Volta notebook GPU on battery, or clocks do not change when the
  power cord is removed.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`GpuProps::on_battery`, comment `stock divergence SD-129`).
- **Status:** open.

### SD-186: the limits of the power inputs of a GV100 are kept by nvdriver's clock governor, without balancing
- **Stock:** the PMU evaluates the Power Policy rows. For each input limit (class 4) it takes limit / measured, scales
  the measured power of the core with it and uses the result as a limit of the core (`0x13926`); the lowest wins
  (`0x16c70`). A Quadro has 66 W for input 0 and 175 W for inputs 1 and 2, a Tesla V100 PCIe 66 W and 240 W. A balance
  row, which only the Quadro has, moves a PWM duty toward the input with more room (`0x143a1`). On two Quadros under
  load, input 0 had 27.4 % of the total with stock and 21.6 % with nvdriver; that this row is the reason is inferred.
- **nvdriver:** the 200 ms tick reads the inputs from the power copy-out and turns each limit into the total at which
  the input would reach it: limit * total / measured. `PowerCapGovernor` holds the total to the lowest of these and
  the power limit. There is no filter like stock's and no balancing, so a Quadro is held at up to about 223 W under
  heavy load, where stock was seen at up to 241 W. A row counts only if it is in mW, its limits are in order, its
  maximum is at most 1,000 W and its rated value at least 25 W. Rows of class 5 are not applied: stock programs them
  into the power sensor as hardware thresholds, in mA on the ROMs read. NVML and hwmon still report the limit on the
  total, and the clock reason is SW Power Cap for an input too.
- **Start of a load:** the cap acts after the first reading over a limit. Until the clock is low enough, a load can be
  above a limit for a short time. In two card runs one of two Quadros read up to 192 W on inputs 1 and 2 and needed up
  to 1.7 s to get below 175 W. With a limit of 200 W on the total, the total of both cards stayed above 200 W for 1.5
  to 1.9 s. A warm card started higher. The PMU is read about five times a second, so a shorter peak would not be seen.
- **Without a reading:** an input that reads 0 or cannot be read does not count in that tick. After a failed read of
  the total there are no input limits. One failed read stops the readings until the runtime starts again. With the
  default limit on the total the clock then has no power cap.
- **Boards with a sensor that the CPU reads:** at each start the driver looks for an INA3221 on the GPU's I2C ports. If
  it finds one, the CPU reads the total there, and the input limits are not applied. Only with `v100_pmu_power=1` are
  they applied, in a tick where that read fails. On two Quadro GV100 and a Tesla V100 PCIe the search finds none.
  Which boards have one there is not known; the search starts with the ports of a V100-SXM2.
- **Why:** nvdriver does not run the PMU's policies. A total within its limit had 196 W on inputs 1 and 2 of a Quadro.
- **Stock's likely reason:** guess: the balancing lets the board use both inputs up to their limits at the same time.
- **Suspect it when:** a Quadro GV100 has a lower clock than under stock and SW Power Cap as the reason, although its
  power is well below the limit that `nvidia-smi` shows. Log stage 23 of the PMU power log names the input.
- **Code:** `src/nvidia/src/gpu/thermal_power.rs` (`limit_with_input`), `src/nvidia/src/gpu/gv100_pmu_tables.rs`
  (`pwr_policy_input_limits`), `src/nvidia/kernel/pmu_bringup.rs` (`pmu_check_input_limits`), comments `stock
  divergence SD-186`.
- **Status:** open. Card runs on two Quadro GV100 and a Tesla V100 PCIe on 2026-12-24: from 3 s after the start of a
  load no reading was more than 0.4 W above a limit. No load came near the limit of input 0 or the Tesla's input limits.

### SD-189: the PMU's own power policies are not started on a GV100

- **Stock:** after the clock groups (unit 0x0d) and PERF LOAD, 580.178.04 sends PMGR LOAD (unit 0x18, function 2,
  `_nv051627rm` `0x94ea90`). The PMU then programs the power sensors and the hardware current limits, and on a 20 ms
  timer reads the sensors and evaluates the Power Policy rows that are due (PMU image tag 0x23, `0x12ae9`, `0x15c5b`).
  On a Quadro GV100 that includes the balance row: it moves the duty of a PWM (`0xe118`) to shift load between the
  power inputs (`0x143a1`). A Tesla V100 PCIe has no such row. The policies change no clock themselves: the PMU sends
  a message, and the RM sets its clock limits from it (`_nv050826rm` `0x8680f0`).
- **nvdriver:** does not send LOAD. If it reads the power through the PMU, it uploads the tables of these policies,
  because the readings need them. The clock governor keeps the limits (SD-186). Nothing balances the inputs, and the
  PWM pin stays low.
- **Why not LOAD alone:** its first evaluation looks for the GPC clock domain in the clock groups, which nvdriver does
  not send, and ends in the PMU's error exit (`0x137b2` to `0x224ea`). LOAD itself may be answered OK before that. The
  policies cannot be started one by one: the balance row needs the rows of the input limits and of the core. The
  message queue must also be read all the time, or the PMU's power task blocks once the queue is full.
- **Why not from the CPU:** the chip refuses the write. On a Quadro GV100 `0xe118` kept its value, and the error
  record named the address and the data (`0x122120`, `0x122124`; code `0xbadf510c` in `0x12212c`).
- **Stock's likely reason:** guess: balancing lets the board use all inputs up to their limits at the same time.
- **Suspect it when:** input 0 of a Quadro GV100 stays at 21 to 22 % of the total under load, where stock has about 27
  %, and the clock is lower than under stock with SW Power Cap as the reason. Or a hardware current limit differs from
  stock's.
- **Not known:** what a tripped current limit does on the board; whether the domain group of the clock groups is
  enough for LOAD; and whether the error exit stops the PMU. If it does, nvdriver does not start it again.
- **Code:** `src/nvidia/kernel/pmu_bringup.rs` (`runtime_pmu_power_upload_groups`; `runtime_pmu_pmgr_init`, which
  would send LOAD, has no caller). **Status:** open.

### SD-155: a power limit is refused on a GPU without a power governor
- **Stock:** `0x2080e61e` (`nvidia-smi -pl`) stores the limit and applies it (`_nv058597rm`, `_nv051704rm`). A limit
  outside the board's range gets 0x1f.
- **nvdriver:** without GSP-RM only the runtime engine of GV100 holds the GPU to the limit. On Maxwell, Pascal and Xavier,
  and on GV100 while no engine runs (`runtime_engines=0`), every limit and the reset (`0xffffffff`) get `NOT_SUPPORTED`
  (0x56), also outside the range. A refused request does not change the limit that the queries report.
- **Why:** an OK told the user of a limit that nothing enforced.
- **Stock's likely reason:** not applicable: stock has power control on these GPUs.
- **Suspect it when:** `nvidia-smi -pl` says "Changing power management limit is not supported for GPU" on a board where
  stock takes the limit.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`GpuFacts::has_power_governor`, comment `stock divergence SD-155`).
- **Status:** open. Add a chip to `has_power_governor` when it gets a governor.

### SD-163: a board without a power limit gets an empty power policy table

- **Stock:** 580.178.04 lists each policy of a VBIOS power policy table in `0x2080a618`, also when the table names none
  of them (every index 0xff). With a GTX 1080 image (`86.04.17.00.F8`) the reply has type 0x30, mask 0x1 and one policy.
- **nvdriver:** always the reply that stock gives without a table: type 0, mask 0, no policy, every index 0xff. Byte 0x0c
  of `0x2080a61a` is 0xff; stock has 0 there without a table. With a version 0x1x table stock sets byte 1 of the first.
- **Why:** NVML looks only at the indices. nvdriver does not parse the other fields of a policy.
- **Stock's likely reason:** not known. The one policy holds 5001 W, which other images use as "no limit" (a guess).
- **Suspect it when:** a tool that reads the policy mask, not the indices, shows no policy on a Maxwell or Pascal board.
- **Code:** `src/nvidia/src/rmapi/nvml_ctrl.rs` (`pmgr_pwr_policy_without_limit`).
- **Status:** open.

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

### SD-160: the CE scrubber's `GP_PUT` goes through the BAR0 window when USERD is not in the BAR1 window, or past Ada

- **Stock:** the scrubber's channel (`CeUtils`, 580.178.04 and 620.85.02) keeps its USERD in video memory by default
  (`_memUtilsAllocateUserD`, `NV_REG_STR_RM_INST_LOC_USERD_DEFAULT`, `mem_utils_gm107.c:1168` in 580.178.04, `:1052`
  in 620.85.02), mapped once through BAR1 (`_memUtilsMapUserd_GM107`). Each submit (`channelFillGpFifo`,
  `channel_utils.c:523-531` / `:519-527`) writes `GP_PUT` there with one `MEM_WR32`, flushes the write-combine buffer
  and rings the doorbell: nothing is read, and no FB flush is written. On Hopper and later, 580.178.04 flushes video
  memory before a BAR0 doorbell (`kbusFlushPcieForBar0Doorbell_GH100`, `channel_utils.c:537`; a stub before Hopper).
- **nvdriver:** USERD comes from the BAR1 page-table window when it has a free page (`alloc_userd`), and on Turing,
  Ampere and Ada `GP_PUT` is written there the stock way. Otherwise (no window, the window full, or Hopper and later)
  `GP_PUT` goes through the BAR0 window (`NV_PRAMIN`), is read back, and an FB flush (`NV_UFLUSH_FB_FLUSH`, or the
  chip's flush) is written and polled before the doorbell.
- **Why:** the BAR0 window is the only CPU path to that page then. The read back and the flush are the ordering this
  path had before it was measured; for the BAR0 window stock itself flushes video memory with a read of `NV_PRAMIN`
  (`kbusFlushSingle_GV100`, `BUS_FLUSH_VIDEO_MEMORY_VIA_PRAMIN_WINDOW`). On Hopper and later the BAR1 write is not yet
  tried with stock's flush before the doorbell.
- **Stock's likely reason:** not applicable: stock always has its BAR1 mapping of USERD (or, with BAR access blocked,
  shadow buffers it copies through GSP DMA).
- **Suspect it when:** the kernel log says `CE scrubber USERD outside the BAR1 window` and video-memory frees
  (`NV_ESC_RM_FREE` of a VIDHEAP allocation) cost about 15 us more than stock over Thunderbolt (five uncached reads per
  scrub submit instead of none); or, on the BAR1 path, a scrub push that the CE never starts (a scrub timeout, the
  scrubber retired) on a chip whose BAR1 writes reach video memory after the BAR0 doorbell.
- **Code:** `src/nvidia/kernel/ga10x_scrub.rs` (`publish_gp_put`, `alloc_userd`, comments `stock divergence SD-160`).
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

### SD-157: the clock tables of Maxwell are answered in the form of newer boards
- **Stock:** on a GTX 750 Ti `0x2080a0a7` gives version `0x20`. NVML then takes the maximum clocks from `0x2080a06b`
  and the applications clocks from `0x2080a026`, with GPC2CLK and SYS2CLK as the domains of `0x20809064`. It shows Max
  Clocks 1293 (graphics) and 1164 (video), and Max Customer Boost N/A. `0x2080a026` reads one VBIOS row for each of
  the virtual P-states `0x200`, `0x400` and `0x800`.
- **nvdriver:** version `0x30`, so NVML uses `0x2080a0a8`, `0x2080a0a4` and `0x2080a0a6`. The rated and the boost clock
  come from the VBIOS. Max Clocks and Max Customer Boost show the boost clock, and the maximum video clock is a
  constant (1372 MHz). `0x800` gives the clock of `0x200`: the same on all GM107 and GM108 images looked at, different
  on 5 of 289 GM20x images.
- **Why:** the controls depend on each other. They must change together.
- **Stock's likely reason:** guess: the P-state table of these boards (4.0) has no clock ranges.
- **Suspect it when:** `nvidia-smi -q` shows other Max Clocks or a Max Customer Boost on a Maxwell board.
- **Code:** `prom_vpstate_v10_khz` and `perf_pstates_info` in `src/nvidia/src/rmapi/nvml_ctrl.rs`,
  `CMD_PERF_GET_VIRTUAL_PSTATE_INFO` in `src/nvidia/src/rmapi/gpu.rs`.
- **Status:** open.

### SD-137: the boost query `0x2080a084` reports auto boost when no VBIOS data was read
- **Stock:** `_nv058403rm` returns what the start of the GPU took from the VBIOS (`_nv000268rm`, `_nv000208rm`, and a
  board list on GM107 and GP102). A client's own setting can change byte 2, and the registry key
  `RMForceLockedClocksMode` bytes 1 and 2.
- **nvdriver:** Maxwell, Pascal and GV100 return the same VBIOS data, read at activation. Before that, or when the read
  gave no such data, the answer is `0x01000001`: auto boost supported and on. The client's setting (`0x2080a085`) is
  refused, and the registry key is not read.
- **Why:** `0x01000001` was the answer for every board before.
- **Stock's likely reason:** not applicable: stock does not start a GPU without its VBIOS.
- **Suspect it when:** `nvidia-smi -q` shows Auto Boost or Applications Clocks on a board where stock shows N/A.
- **Code:** `read_prom_boost_caps` in `src/nvidia/src/rmapi/nvml_ctrl.rs`, `read_vbios_facts` in
  `src/nvidia/kernel/rmapi_node.rs`, `CMD_PERF_GET_CAPS` in `src/nvidia/src/rmapi/gpu.rs`.
- **Status:** open.

### SD-158: the clock steps of GV100 are fixed values, and an application clock is refused
- **Stock:** `_nv057526rm` (`0x2080901a`) takes the top clock of each domain from the clock programs of the VBIOS
  (`_nv012515rm`, `_nv012729rm`). `_nv058556rm` (`0x2080e0a6`) sets the clocks of a virtual P-state, which
  `nvidia-smi -ac` and `-rac` use.
- **nvdriver:** on GV100 the top is 1912 MHz for GPC, and 95, 93 and 90 % of it for XBAR, SYS and NVD. Only the memory
  clock comes from the VBIOS of the board, with the factory offset if the VBIOS has one. Without VBIOS clocks the
  answer is `NOT_SUPPORTED`. The domain at position 8 has steps on a Titan V (1, 2 and 3), but gets `NOT_SUPPORTED` on
  every board. `0x2080e0a6` always gives `NOT_SUPPORTED`.
- **Why:** all nine GV100 images that we have (V100, Titan V, Quadro GV100) hold the same four values. `0x20809019`
  gives the clock domains of a V100 on every GV100 board, so position 8 has the V100 answer too. No program was found
  that asks for it. Nothing in nvdriver applies an application clock, so OK would be false.
- **Stock's likely reason:** not applicable.
- **Suspect it when:** `nvidia-smi -q -d SUPPORTED_CLOCKS` differs from stock on a GV100 board with other clock
  programs, or `nvidia-smi -ac` or `-rac` says that this is not supported on a V100.
- **Code:** `src/nvidia/src/rmapi/gv100_clock_steps.rs`, `CMD_PERF_E0_E0A6` in `src/nvidia/src/rmapi/gpu.rs`.
- **Status:** open.

### SD-151: the PMU table walk checks only the rows of the application it looks for

- **Stock:** 580.178.04 `_nv037435rm` checks the descriptor header of every row of an application it knows, whatever the
  target (`0x262178`, `0x2621c8`): the first word must be readable; a header with bit 0 clear needs a descriptor size of
  0x30 in the table header; one with bit 0 set needs a version from 1 to 6 and a size that fits it. For target 1 it then
  reads the descriptor, of devinit only in version 1 (`0x26394d`, `0x263ae1`). Any failure ends the walk with an error.
  It does not check the sizes in the descriptor.
- **nvdriver:** reads the image behind every row of the application it looks for with target 1 and returns the first
  error. It does not read other rows or the table's descriptor size. It refuses three things stock lets pass: a stored
  size of 0, an odd first word (stock's versioned header), and code or data that ends past the ROM.
- **Why:** each lookup needs one application, and a bad size would read past the ROM. The eight GV100 ROMs we have list
  each application once, and both images parse in all of them.
- **Stock's likely reason:** guess: it fills one record for all applications while it walks.
- **Suspect it when:** a cold start works here with a ROM that stock refuses, or fails here with one that stock takes.
- **Code:** `src/nvidia/src/gpu/vbios_devinit.rs` (`find_pmu_ucode`), comment `stock divergence SD-151`.
- **Status:** open.

## System memory allocation

### SD-162: the RM API holds system memory up to 7/8 of RAM
- **Stock:** 580.178.04 has no budget for `NV01_MEMORY_SYSTEM` (0x3e) pages. `nv_alloc_pages` (`kernel-open/nvidia/nv.c`)
  calls `nv_alloc_system_pages` (`nv-vm.c:482-537`), which asks the page allocator for one page or chunk after another
  with `NV_GFP_KERNEL | __GFP_RETRY_MAYFAIL` (`nv_compute_gfp_mask`, `nv-vm.c:231-276`) and returns `NV_ERR_NO_MEMORY`
  only when the page allocator fails. Pinned user memory (0x71) has no budget either.
- **nvdriver:** one ceiling for everything `rmapi_node.c` holds, allocations, their page arrays and DMA maps, the
  retained pools and pinned user pages together: 7/8 of `totalram_pages()` (`nv_rs_rmapi_total_max_pages`). With
  `runtime_engines=1` (the default) the driver's own pages may take all of it (`nv_rs_rmapi_memory_max_pages`); with
  `runtime_engines=0`, 256 MiB per live GPU. Past it the allocation is `NV_ERR_NO_MEMORY` (0x51) before a page is
  allocated. The page allocation itself uses stock's flags.
  - Before this entry the driver's pages had a ceiling of their own, half of RAM. A 32 GiB host then refused the 18 GiB
    host-visible buffer of `dEQP-VK.ssbo.unsized_array_length.float_offset_explicit_size_64b_length64_2` (and `_varptr`):
    `NV_ESC_RM_VID_HEAP_CONTROL` `ALLOC_SIZE`, flags `0x400d`, attr `0x4a000000` (LOCATION PCI, NONCONTIGUOUS,
    WRITE_COMBINE), 0x51 five times, and the CTS reported NotSupported. Stock 620.85.02 grants it on the same host.
- **Why:** an allocation of all free memory with `__GFP_RETRY_MAYFAIL` reclaims the host's page cache and swaps its
  programs out before it fails; the ceiling keeps an eighth of RAM for the host. It was there before this entry; only
  the half-of-RAM split for the driver's own pages is gone.
- **Stock's likely reason:** the page allocator is the budget, and `__GFP_RETRY_MAYFAIL` keeps the OOM killer out.
- **Suspect it when:** a system-memory (or host-visible Vulkan) allocation of more than 7/8 of RAM, or one that with the
  driver's other pages and pinned user memory passes 7/8 of RAM, fails with 0x51 where stock allocates it; Vulkan reports
  `VK_ERROR_OUT_OF_DEVICE_MEMORY`, the CTS NotSupported "Out of memory" for a buffer of 4 GiB or more.
- **Code:** `kernel-open/nvidia/rmapi_node.c` (`nv_rs_rmapi_total_max_pages`, `nv_rs_rmapi_memory_max_pages`, comments
  `stock divergence SD-162`), `src/nvidia/src/rmapi/alloc_registry.rs` (`AllocLedger::can_admit`, which applies them),
  `tests/offline/test_rmapi_sysmem_budget.py`.
- **Status:** open, to stay.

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

## InfoROM

### SD-97: the `RI` InfoROM locator and the Pascal mount refuse some states that stock may accept, and the mount has no SPI object
- **Stock:** 580.178.04 `_nv037083rm` finds the InfoROM of GM107 to GV100 through an `RI` record in the VBIOS. A `0xbad`
  read of `NV_PMC_BOOT_1` is only logged. When bits 17:16 of that register are 1, `_nv031028rm` reads a VF register
  (`0x8f020` or `0xf020`) to decide if this path is open. `_nv051772rm` masks the `0xe208` word for the image offset and
  does not check it for a fault. `_nv000059rm` sets up the SPI path for DCB version 0x40 or higher, and reads the
  version from stock's own copy of the VBIOS. What it does with a DCB pointer that is absent or too low is not
  established. `_nv037083rm` answers `NOT_SUPPORTED` (0x56) and mounts nothing when `inforom+0x670` is clear or the Spi
  object (`+0x200`) gives no device. `_nv037150rm` sets the flag and `_nv051519rm` constructs the device at adapter
  bring-up; an allocation or a construction can fail there. `_nv051772rm` refuses while a reset-in-progress flag is set
  (`gpu+0x917`, `+0x918`, `+0x926`). The PROM reads toggle bit 0 of `0xe208`.
- **nvdriver:** the locator refuses when `NV_PMC_BOOT_1` is a PRI-fault or all-ones word, and when its bits 17:16 are 1
  (the VF register is not read). It refuses a PRI-fault or all-ones `0xe208` word with status 0x40, the status of an
  unaligned offset. The DCB check gives no version when the word with the DCB pointer or the word with the version is a
  PRI-fault or all-ones word, or when the pointer is below 0x40. The Pascal mount applies all these
  checks. It also refuses a VBIOS image that does not start at PROM offset 0 (an image with an NVGI prefix), before it
  looks for the `RI` record. It reads the PROM window without an SPI object, so the flag and the device count as present
  (`Gates { spi_flag: true, spi_device: true }`) and their allocation or construction can't fail. The reset flags have
  no counterpart, and `0xe208` is only read. After a refusal the three InfoROM controls answer as on a board without an
  `RI` record.
- **Why:** these words are the only input for each decision, and the reader takes them from the card and not from a
  checked copy. A fault word can look like an aligned offset or a valid version. Where stock's answer is not known or
  needs a register that is not modelled, "no InfoROM" is the safe answer. Only the zero-based view has evidence (a Tesla
  P40 dump and the trace of #1454): the offsets are not translated for another base, and stock's answer for such an
  image is not established. This driver has no SPI object and does no
  such reset.
- **Stock's likely reason:** guess: a card that returns fault words this early fails elsewhere in stock's bring-up, so
  this path does not check again. Also a guess: stock shares one SPI device object with the firmware update path, which
  also writes.
- **Suspect it when:** nvdriver reports no InfoROM on a Pascal board where stock reports one, most of all when bits 17:16
  of `NV_PMC_BOOT_1` are 1 or the VBIOS image has an NVGI prefix; or stock reports none and nvdriver reports one.
- **Code:** `src/nvidia/src/gpu/inforom_locate.rs` (`boot1_admits_vbios_path`, `admits_mount`, `flash_offset_on_card`),
  `src/nvidia/src/gpu/rom_dcb.rs` (`inforom_version`), `src/nvidia/kernel/rmapi_inforom.rs` (`mount_ri_block_fs`).
- **Status:** open.

### SD-104: the InfoROM flash file system is found by its magic, and a damaged image version reads as absent
- **Stock:** `_nv037083rm` takes the area's flash offset and size from an `RI` record in the VBIOS and clears bit 0 of
  `0xe208` around its reads. `_nv037086rm` (`0x20800156`) turns only a missing `IMG` object (0x57) into `NOT_SUPPORTED`
  and returns the reader's status for a damaged one (0x25, or 0x1f when it is too short). It copies all 16 version bytes.
  `_nv037095rm` (`0x2080014b`) reads the whole object unless it is already loaded, and returns the same statuses: 0x25
  for a failed block checksum or a missing first block, 0x1f when a later block is missing. When two current blocks
  hold the same part of an object, `_nv013795rm` checks the header fields and checksum of both. It keeps the good one,
  or the one with the higher sequence byte; if neither is good, nothing is mounted and all queries say `NOT_SUPPORTED`.
  It compares only for an object whose first current block has state bit 2 set (`7708f4`). For the others (`IMG`,
  `OBD`, `OEM`, `ROM` on the boards seen) the first of the two in flash is read, good or not. The same goes for current
  blocks at different offsets that overlap, in every object: `_nv013754rm` (`76ec48` to `76ec64`) takes the first one
  in flash that covers the wanted byte, whatever the sequence bytes say, and a bad checksum there is the answer 0x25.
- **nvdriver:** on the Tesla P100 PCIe 16 GB and GV100, and for `PBL` on every Pascal board (SD-128), it scans the
  PROM window for the `JFFS` block and writes no register. A missing and a damaged `IMG` both answer `NOT_SUPPORTED`,
  and so does an empty version string; the 16th version byte is always 0. The bytes of `0x2080013f` past `board699PartNumber`, which stock leaves alone, are zeroed.
  It compares two current blocks for the same part in every object, whatever state bit 2 says. Of overlapping blocks at
  different offsets, `PBL` takes the good one with the higher sequence byte at each point where the block before it
  ended; `IMG` and `OBD` take the one whose offset had its first good block later in flash. A newer block for the same
  offset replaces that block, but keeps its place in this order.
  `0x2080014b` answers `NOT_SUPPORTED` until an activation has read this file system. On a Maxwell board none does,
  so the answer stays `NOT_SUPPORTED`, also where stock finds an InfoROM and gives the version.
  `0x2080014b` takes the version from the object's first block alone: it answers when only a later block is damaged or
  missing, and answers `OBJECT_NOT_FOUND` when the first one is. Of two current blocks for the same part it checks that
  header bytes 9 to 15 are zero and the checksum (waived by state bit 3), but not every header field that stock checks.
  It compares sequence bytes modulo 256, and skips both when neither is good.
  `0x20803404` (repair status) answers `NOT_SUPPORTED` until nvdriver has read an InfoROM, also on a board whose
  InfoROM only stock finds; stock answers OK and two zero bytes there.
  `0x20801322` on GV100 reports the list in force (SD-111), or why the last activation read none. Stock
  (`_nv037253rm`) also keeps a list that it loaded, but after a failed read every call tries again, unless the object
  was found missing. Without an activation the
  answer is 0x56: with `runtime_engines=0` a device node opens all the same, where stock starts the GPU or fails the
  open. It is 0x56 too when the page allocator refuses the list, which fails the activation; stock's control asks only
  the InfoROM. For a list whose size word is too small, nvdriver answers 0x25 also when the flash lacks the rest of
  the list (stock: the reader's status, which can be 0x1f) or the size is below 8 and the version unknown (stock:
  0x56). With a known version it answers 0x56, and stock 0x25, for a size word from 1,537 to 32,768 when the flash
  holds that much, and for one from 1,426 to 1,536 when the last block reaches past byte 1,536. Above 32,768 both
  answer 0x56. A list with pages in a flat `ROM` directory is used first; stock reads none.
  Every other GPU without GSP-RM answers `0x20801322` as GV100 does, except that a virtual GPU without a list answers
  OK with 0 pages. For a Maxwell board an activation does not read the list from this file system (SD-128 names the
  boards where it does), so it answers 0x56, also where stock finds a list.
- **Why:** the scan needs no VBIOS walk and no register write, and the existing P100 answers stay as they are. The
  retired pages are read when the page allocator needs them, into a buffer larger than any known list (1,292 bytes).
  The rules for two copies and for overlapping blocks were written with the scan, not taken from stock. No flash image
  seen has either, so nothing has needed stock's rules yet.
- **Stock's likely reason:** guess: the record is authoritative when the flash holds more than one image. For the
  objects without a comparison: stock's own code makes no second copy of them. Its update refuses them (`_nv013803rm`,
  `770dbf`, 0x56). Its sweep takes only sectors without a block of state bit 2 clear (`76eef0`, `770bdd`) and moves only
  blocks with that bit set (`76f29f`, `770c04`). The update goes by object and the sweep by block; no object seen mixes
  current blocks with and without the bit.
- **Suspect it when:** `nvidia-smi -q` shows no serial number or image version, or N/A for "OEM Object" or "ECC
  Object", on a board where stock shows them, shows
  another image's data, or shows N/A for the image version or a version for an object where stock reports an error, or
  the retired pages of a GV100 stay unknown until the next activation after one failed read, or with
  `runtime_engines=0`, or the retired pages differ from stock's on a flash where two current `PBL` blocks overlap
  (likewise image version and board data with two current `IMG` or `OBD` blocks), or the retired pages of a Maxwell or
  Pascal board are N/A where stock shows a number.
- **Code:** `src/nvidia/src/gpu/gp100_inforom.rs` (`find_area`, `newer`, `pick_chunks_in_range`, `collect_versions`,
  `pick_chunk_covering`, `read_pbl_into`),
  `src/nvidia/kernel/rmapi_node.rs` (`apply_live_inforom_retired_pages`),
  `src/nvidia/src/rmapi/nvml_ctrl.rs` (`gp100_inforom_image_version`, `gp100_oem_board_info`),
  `src/nvidia/src/rmapi/gpu.rs` (`CMD_ECC_GET_REPAIR_STATUS`).
- **Status:** open.

### SD-111: the first list of retired pages that has any stays in force until the GPU is removed
- **Stock:** reads the list again at the first open after a last close, when it builds a new heap (`_nv044120rm`,
  `_nv043851rm`). In persistence mode a last close keeps both. A system resume only unloads and loads the GPU
  (`_nv000817rm`), so the heap and its list stay. There is no PCIe error handler (`nv-pci.c`), and no start while a file
  is open (`nv.c`).
- **nvdriver:** the runtime keeps running after the last close, so only an activation reads the list: at the first open,
  at a resume, and at the open after a PCIe error. The last two can find clients that still hold memory. The first list
  with pages then stays, whether a later read fails, finds no pages or finds others. Each page has one address for ECC
  on and one for ECC off. Which of the two is kept back is chosen when the list is applied, and stays with it even if a
  later activation reads another ECC state. A list without pages stays against a failed read, but a later list with
  pages replaces it, also after a resume, where stock keeps its empty one: this only takes more pages out of use.
  `0x20801322` always describes the list in force. A GPU that is added again after a removal starts without a list. All
  Pascal boards and older GPUs use the same code.
- **Why:** dropping a page from the list lets the allocator hand out memory that is known to be bad.
- **Stock's likely reason:** guess: its list lives as long as the heap that was built from it.
- **Suspect it when:** a page added to the flash while the GPU is bound is still used, or missing from
  `nvidia-smi -q -d PAGE_RETIREMENT`, after all files were closed, or old pages are listed after the flash changed. Or
  a retired page is handed out, or the wrong one kept back, after a later activation read the ECC state differently.
- **Code:** `src/nvidia/kernel/rmapi_node.rs` (`apply_live_inforom_retired_pages`, `nv_rs_rmapi_gpu_add`).
- **Status:** open.

### SD-128: a GeForce with a list of retired pages would keep them out of use
- **Stock:** `_nv043894rm` asks for the list when it builds the heap only on a Tesla and on some Quadro boards
  (`_nv030208rm`, GPU slot `0x3b8`). The query `0x20801322` has no such test, and no test of the chip (`_nv037253rm`).
- **nvdriver:** the page allocator gets the list of every Pascal board and of GV100. It keeps back what the query reports.
- **Why:** a page that the board marks as bad is not good on a GeForce. No GeForce image seen has a list, so today
  nothing changes there.
- **Stock's likely reason:** guess: page retirement is a feature of the products with ECC memory.
- **Suspect it when:** a GeForce, or a Quadro that stock leaves out, has a little less free memory than with stock and
  `0x20801322` lists pages.
- **Code:** `has_flash_page_list` in `src/nvidia/src/rmapi/gpu.rs`, `activate_legacy_runtime` in
  `src/nvidia/kernel/rmapi_node.rs`.
- **Status:** open.

## RM control translation

### SD-133: the revision in the GPU part number comes from `PMC_BOOT_0`, not `PMC_BOOT_42`
- **Stock:** `_nv030823rm` takes the major and minor revision from `PMC_BOOT_42` (`0xa00`, bits 19:16 and 15:12) when
  the adapter is initialised. `0x208001a4` (`_nv030456rm`) returns them.
- **nvdriver:** without GSP-RM it takes them from `PMC_BOOT_0` bits 7:4 and 3:0, which it already has.
- **Why:** no second register read is needed. Both registers have the same revision in every register trace that has
  them: GK208B B1 (`0xb060b0b1`, `0x106b100b`), GM107 A2, GP102 A1 and GV100 A1. Other chips were not compared.
- **Stock's likely reason:** guess: `PMC_BOOT_42` is where it takes the whole chip id from.
- **Suspect it when:** the last part of the GPU part number in `nvidia-smi -q` differs from stock.
- **Code:** `part_revision` in `src/nvidia/src/rmapi/gpu.rs`.
- **Status:** open.

### SD-122: the L2 layout query `0x20801328` is refused before activation, and is 0 for a partition that does not exist
- **Stock:** `_nv057670rm` reads the registers during the query and always answers OK. On Pascal and Volta it gives LTC
  mask 0 from the chip's largest partition count on (GPU slot `0x420`: 8 on GP100 and GV100, 6 on GP102 and GP104; not
  established for GP106 to GP108). Below that count, and on GM20x for every number, it uses the fuse word
  `0x21d70 + 4 * partition`, also when the board has no such partition.
- **nvdriver:** reads the registers once, at activation. Before that, or when a read fails or gives no answer, GM20x,
  Pascal and Volta get NOT_SUPPORTED. From the board's own partition count (`0x22438`) on, both masks are 0.
  `0x20801346` uses the same layout: it is refused in the same cases, and its types 2, 3 and 5 have the same masks.
  Its type 4 alone gets NOT_SUPPORTED when a read of an FBPA register (`0x2243c`, `0x22458`, `0x21c14`) fails,
  gives no answer, or shows no FBPA.
- **Why:** the control has no register access, and the fuse word of a partition that does not exist is no layout.
- **Stock's likely reason:** guess: its clients ask only for the partitions that exist.
- **Suspect it when:** a client gets NOT_SUPPORTED from `0x20801328` on a GPU that is not activated, or a trace shows an
  LTC mask of stock for a partition above the count.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`CMD_FB_1328`), `src/nvidia/src/rmapi/l2_layout.rs` (`L2Layout::partition`),
  comments `stock divergence SD-122`.
- **Status:** open.

### SD-123: `0x20801346` refuses some query types that stock answers
- **Stock:** `_nv057664rm` answers types `0xd` and `0x11` from memory state at MemorySystem `+0x8d2c` to `+0x8d38`. Type
  `0xe` gets status 0 and the error code `0x56` as its mask (slot `0xe40`, `_nv044905rm`). On GV100 stock also computes
  types `0xa` and `0xc`; on older chips it gives them the status `0x40`, as we do.
- **nvdriver:** gives these queries the status NOT_SUPPORTED (`0x56`), as for an unknown type. The other queries of the
  same call are answered.
- **Why:** the memory state is not known, no stock run shows its values, and an error code is not a mask.
- **Stock's likely reason:** not applicable.
- **Suspect it when:** a profiler on Maxwell, Pascal or Volta reports no memory subpartition or slice counters.
- **Code:** `src/nvidia/src/rmapi/l2_layout.rs` (`fs_info`, comment `stock divergence SD-123`).
- **Status:** open.

### SD-138: the GPU PDI is refused when its fuse words were not read
- **Stock:** `0x20800102` reads the two words of index `0x23` and `0x24` from the fuse block at each call
  (`_nv029324rm`) and returns them unchecked. It answers `NOT_SUPPORTED` only on a chip without these words (Maxwell).
- **nvdriver:** the activation of a Pascal or GV100 board reads the words. Before it, with `runtime_engines=0`, or when
  a word is a PRI error or `0xffffffff`, the answer is `NOT_SUPPORTED`, as on Maxwell.
- **Why:** the PDI names one board, so an error word or another number must not take its place.
- **Stock's likely reason:** guess: the fuse block can always be read once the GPU has started.
- **Suspect it when:** `nvidia-smi -q` shows N/A for "GPU PDI" on a Pascal or GV100 board.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`gpu_info_v2_for_gpu`, `gp100_pdi_from_fuses`),
  `src/nvidia/kernel/rmapi_node.rs` (`refresh_live_pdi_from_fuses`).
- **Status:** open.

### SD-100: the 595/610 clock and power replies are rebuilt from the 580 ones
- **Stock:** its own driver answers `0x2080_9019` (12,336 B), `0x2080_a0a7` (17,676 B), `0x2080_a613`
  (79,936 B), `0x2080_90b0` (1,056 B) and `0x2080_a0a8` (23,180 B) in the caller's layout (recorded from 595.112.07 on a Quadro RTX 6000).
- **nvdriver:** asks 580 GSP-RM and copies each record to its place at the wider stride. Only the part of a record
  (and of the `0x2080_a613` tail) seen populated in both layouts is copied: bytes past it are left zero and the
  reply is still `OK`. In `0x2080_a613`, if channel 9 is empty, `+0x1558` holds the board total from the header.
- **Why:** the layouts are not in the open headers, and only one card's replies are recorded.
- **Stock's likely reason:** not applicable.
- **Suspect it when:** `nvidia-smi` of 595 or 610 shows N/A or an error for power, energy or clocks on a card
  other than a TU102, or a different board power than 580 on the same card. A field missing on another card is
  the first thing to suspect: check the 580 reply for non-zero bytes past the copied part.
- **Code:** `src/nvidia/src/rmapi/r620_translate.rs` (`widen_records`, `decode_single_reply`).

- **Status:** open.

### SD-165: without GSP-RM, `0x800294` follows the Tesla fuse alone, and an unreadable fuse word gives no brand

- **Stock:** 580.178.04 `_nv030821rm` leaves a board with the Tesla fuse (`0x21510` bit 0) without the Quadro and NVS
  bits only if bit 1 of OBJVBIOS+0x534 is also set (`_nv037435rm`: BIT `'i'` data byte 0x25). Without that bit it goes on
  as for a Quadro. The boards of `_nv038618rm` (most Tesla V100, the Tesla M10) skip this step. A word that could not be
  read is used as it is. `_nv022200rm` also clears both bits for a virtual workstation licence (`_nv030593rm` = 3) and
  when `_nv030607rm` is true (meaning not established).
- **nvdriver:** the fuse alone decides, with the same list of boards. A word that could not be read gives no brand: an
  unreadable `0x214f8` gives neither NVS nor Quadro, `0x22400` no Quadro, `0x21ed4` no Titan, and `0x21510` neither NVS
  nor Quadro on a board that is not in the list. There is no licence state.
- **Why:** the attach reads registers, not the VBIOS. The bit is set in the VBIOS files of the Tesla P4, P40, P100 and
  V100 that we have (8 files), and clear in the 693 other files of Maxwell, Pascal and GV100 that have the byte. An
  unreadable word says nothing about the board.
- **Stock's likely reason:** guess: a board with the fuse can also be sold with a VBIOS for workstations.
- **Suspect it when:** a program that asks for the brand itself gets 0 where stock gives 1, on a Tesla that is not in the
  list and whose VBIOS does not have the bit. A Tesla M4, M6, M40 or M60 is perhaps such a board: we have no VBIOS of
  them. `nvidia-smi` shows `Tesla` on both.
- **Code:** `src/nvidia/src/rmapi/brand_caps.rs` (`from_attach`), comment `stock divergence SD-165`.
- **Status:** open.

### SD-136: the clock event reasons come from nvdriver's own clock governor, without times
- **Stock:** `0x2080a081` (`_nv058499rm`) asks a policy object of `Perf` (`+0x881b0`). The reply has the active reasons
  at `+0x4c`, and times from `+0x1c` on. Which limit sets a reason, and when, was not established. A recording of a
  Tesla P100 with no compute job has bit 0 (SW Power Cap) set; one of a Tesla V100 up to 206 W has no reason.
- **nvdriver:** on GV100 bit 0 is set while `PowerCapGovernor` holds the GPC clock below its target, from the first
  power reading above the limit until the cap is at the target again. After a thermal step it is also set while the
  power is at most 10 W below the limit, because the cap does not rise then. Without a power sensor it is set while
  the limit is low enough to lower the clock. Bit 1 (SW Thermal Slowdown) is set while the thermal tier (75 C, 81 C)
  is the lower cap. An idle GPU has no reason. The times stay 0. Other chips without GSP-RM have no governor here, and
  always show no reason.
- **Why:** the reasons must name what lowers the clock, and in nvdriver that is this governor, not a PMU policy.
- **Stock's likely reason:** not applicable.
- **Suspect it when:** `nvidia-smi -q -d PERFORMANCE` shows other clock event reasons than stock under the same load, or
  `nvidia-smi dmon -s v` shows 0 for power and thermal violations while a reason is active.
- **Code:** `src/nvidia/src/gpu/thermal_power.rs` (`PowerCapGovernor::clock_reasons`), `src/nvidia/kernel/pmu_bringup.rs`
  (runtime tick), `src/nvidia/src/rmapi/nvml_ctrl.rs` (`perf_clocks_throttle_reasons_counters`).
- **Status:** open.

### SD-147: Maxwell answers a temperature limit only without the sensor offset

- **Stock:** 580.178.04 `_nv016237rm` (control `0x20808546`) adds or takes off a sensor offset (thermal object
  `+0x7044` or `+0x7320`) when byte `0x8` (add the offset) and byte `0x14` (the temperature has the offset) of the
  request ask for it. On Maxwell the first value comes from the VBIOS thermal table or from `_nv059296rm`. A GTX 750 Ti
  has 9 C: executed offline, event 6 gives 96 C without the offset and 105 C with it.
  Stock keeps a copy of the enable word `0x20798` from the start of the GPU (`_nv059382rm`), but reads the register of
  the event for each request (`_nv059340rm`, `_nv059330rm`). It answers event 9 with the low byte of `0x20724` minus
  64 C when that event is enabled and a PMU flag (`+0x99f`) is 0 (`_nv059384rm`). For an enabled event 0, 1 or 2 it
  answers `OK` with the temperature `0x7fffffff`. Both were executed offline with the bits set by hand; with the
  registers of a GTX 750 Ti stock refuses these four events.
- **nvdriver:** answers only a request with both bytes 0, and `NOT_SUPPORTED` for the others. An event register with 0 C
  is also `NOT_SUPPORTED`; stock answers 0. Events 0, 1, 2 and 9 are always `NOT_SUPPORTED`. The enable word and the
  registers of events 3 to 8 are read once, each time the GPU is activated, and not for each request.
- **Why:** nvdriver does not read this offset. Without it, the answer would be a wrong limit. 0 C is an event register
  that nothing has set. NVML asks only for events 3 to 8. A request does not have to read the GPU.
- **Stock's likely reason:** guess: the limits of some sensors are for the hottest place of the chip, and a client can
  ask for the limit at the sensor or at that place.
- **Suspect it when:** a client other than `nvidia-smi` finds no slowdown or shutdown limit on Maxwell, or a trace shows
  `0x20808546` with byte `0x8` or byte `0x14` set, or with event 0, 1, 2 or 9. Also when a limit does not change after
  something wrote `0x2070c` to `0x20720` on a running GPU.
- **Code:** `src/nvidia/src/rmapi/maxwell_therm.rs` (`event_temperature`, `MaxwellThermalLimits`), comment
  `stock divergence SD-147`; read in `activate_legacy_runtime` in `src/nvidia/kernel/rmapi_node.rs`.
- **Status:** open, until the offset is read from the VBIOS. No client is known that needs the other differences.

### SD-167: the VBIOS load record `0x2080880a` is all zeros on Maxwell, Pascal and Volta

- **Stock:** 580.178.04 `_nv057392rm` (flags `0x48`, 624 bytes) copies `OBJVBIOS+0xfdc..+0x124c` and returns `OK`, or
  `NOT_SUPPORTED` when the GPU has no OBJVBIOS (`GPU+0x20c8` is NULL). The VBIOS constructor `_nv059933rm` fills that
  block while it loads the image: byte 0 is the source it used (3 supplied, 4 cache, 6 ACPI, 7 PROM; 2, 8 and 9 for the
  registry, legacy `0xc0000` and callback paths), then eight 0x58-byte records, one for each source, whose first byte is
  0x34 until that source is tried and then 0 or an error code; the record of an image check also lists the images it
  walked. The last record starts at `+0x1248`, the descriptor-parse diagnostic. On a GPU run by GSP-RM the control is
  `ROUTE_TO_PHYSICAL`, so GSP-RM answers it from its own OBJVBIOS (580 `gsp_ga10x.bin` task VA `0x1445054`, copy from
  `+0xf5c`; 620 `0x134ca34`, from `+0xfc4`), or refuses it with `NOT_SUPPORTED`.
- **nvdriver:** a GPU keeps the block in `GpuFacts::vbios_load_record`, taken from a finished `rom_acquire` run with
  `LoadRecord::capture`, and the control copies it. The activation of a Maxwell, Pascal or Volta GPU does not run
  `rom_acquire`: it reads the VBIOS facts from the PROM, then from ACPI `_ROM`, and keeps no record. The control then
  answers `OK` with 624 zero bytes, as before. A GSP GPU sends the control to GSP-RM, and GSP-RM's `NOT_SUPPORTED` is
  the answer (`gsp_not_supported_is_final`).
- **Why:** nvdriver's own read does not follow stock's source sequence: it has no image cache, does not check the image
  with `_nv059839rm`, and reads single words instead of the whole image. A record built from it would describe checks
  that were never made.
- **Stock's likely reason:** a diagnosis of why a board's VBIOS came from a given source (for example ACPI after a bad
  PROM checksum).
- **Suspect it when:** a tool on a pre-GSP GPU reads `0x2080880a` and reports source 0 or every source as succeeded.
  Only `libnvidia-api.so.1` of the 580.178.04 userspace has the command number.
- **Code:** `src/nvidia/src/rmapi/ctrl_ext.rs` (`CMD_BIOS_GET_TABLE_880A`, comment `stock divergence SD-167`),
  `src/nvidia/src/rmapi/gpu.rs` (`GpuFacts::vbios_load_record`), `src/nvidia/src/gpu/rom_acquire.rs` (`LoadRecord`).
- **Status:** open, until the pre-GSP activation loads the VBIOS through `rom_acquire` and keeps its `LoadRecord`.

### SD-124: a kernel caller cannot send an engine or class list above 1 MiB
- **Stock:** `embeddedParamCopyIn` (580.178.04, `embedded_param_copy.c`) returns first for a kernel caller, so the
  lists of `0x20800123` and `0x20800124` have no size limit there. A user caller gets `INVALID_ARGUMENT`.
- **nvdriver:** `INVALID_ARGUMENT` for a kernel caller too. On Turing and later `0x20800123` also still refuses a
  count without a list and a list without a count from a kernel caller, because the GSP-RM route answers it before
  the server and does not know the caller.
- **Why:** the plan of the list copy does not know the caller. A plan for a longer list would give a user with a bad
  pointer a copy fault in place of `INVALID_ARGUMENT`.
- **Stock's likely reason:** not applicable: it trusts kernel callers.
- **Suspect it when:** a kernel client gets status `0x1f` from one of these two controls.
- **Code:** `src/nvidia/src/rmapi/server.rs` (`control_with_version`), `src/nvidia/src/rmapi/node.rs`
  (`nested_plan`), `src/nvidia/kernel/gsp_route.rs` (`gpu_get_engines_v1_gsp`).
- **Status:** open.

### SD-127: R620 userspace on 580 GSP-RM is told the 620 ZBC depth table size, not the firmware's own
- **Stock:** 620.85.02 CPU-RM forwards `NV9096_CTRL_CMD_GET_ZBC_CLEAR_TABLE_SIZE` (`0x9096_0106`, ROUTE_TO_PHYSICAL)
  to 620 GSP-RM, whose handler answers DEPTH from a per-chip size HAL (3 on every variant that is not the 0 stub, so `(1, 2)`) and an
  unknown table type with `(0, 0)` (`gsp_ga10x.bin` 620.85.02, ZbcApi export table). A GA102 capture shows
  `(1, 2)`. 580 GSP-RM answers `(1, 15)` for DEPTH and for any type other than COLOR.
- **nvdriver:** with `ga10x_gsp=1` (580 firmware) and a file that negotiated R620 or later, the 580 answer is
  rewritten to the 620 one. The 580 firmware's depth table itself still has 15 entries, so a depth clear value
  that lands at index 3 or above (a `SET_ZBC_DEPTH_CLEAR` with a new value; whether 620 firmware refuses that
  third value is not established) is in the table but not in the range R620 userspace reads.
- **Why:** 620 userspace walks every entry of the reported range with `0x9096_0107`; the 580 range cost 13 extra
  controls per table walk (156 in one Vulkan CTS case) and differed from stock.
- **Stock's likely reason:** not applicable (the 620 firmware has the smaller table).
- **Suspect it when:** a Vulkan/GL depth fast clear with a non-default depth value behaves differently from stock
  under 620 userspace on the 580 firmware, or `0x9096_0102` succeeds where stock refuses it.
- **Code:** `src/nvidia/src/rmapi/r620_translate.rs` (`zbc_table_size_reply_r620`),
  `src/nvidia/kernel/gsp_route.rs` (`r620_reply_on_580`).
- **Status:** open.

### SD-146: `vaRangeLo` of `0x801806` after a device's default space was set is GSP-RM's
- **Stock:** CPU-RM answers `NV0080_CTRL_CMD_DMA_ADV_SCHED_GET_VA_CAPS` itself (no ROUTE_TO_PHYSICAL;
  `deviceCtrlCmdDmaAdvSchedGetVaCaps_IMPL`, `dma.c:603`). With `hVASpace` 0 it describes the GPU group's global
  space, or the device's own once it has one; the global space and a device-made one start at the 1 MiB reserved
  base (`vaStart` 0), but a default set by `NV0080_CTRL_CMD_DMA_SET_DEFAULT_VASPACE` (`0x801812`, privileged) is a
  0x90f1 object's space and starts at that object's `vaBase`.
- **nvdriver:** on the GSP-RM route `vaRangeLo` for `hVASpace` 0 is 1 MiB, except on a device that has had a
  `0x801812` that may have applied (GSP-RM accepted it, or its outcome was lost after the request was posted) and
  on a duplicate of such a device made afterwards: there GSP-RM's answer stays. GSP-RM starts a space made without
  a base at 64 MiB, so when the default was set from a 0x90f1 made without `vaBase` and without
  `NV_VASPACE_ALLOCATION_FLAGS_ALLOW_ZERO_ADDRESS`, ours says 64 MiB where stock says 1 MiB (with that flag stock
  starts the space at 0, `gpu_vaspace.c:1029`; GSP-RM's answer for that case is not established). A device that shares (`hClientShare`) another client's device whose default was set, and a duplicate
  made before a set through its source (or the source after a set through the duplicate), is answered 1 MiB.
- **Why:** the kernel side does not follow which 0x90f1 a `0x801812` names, share chains, or which mirrors are
  duplicates of one device, on this route.
- **Stock's likely reason:** not applicable (CPU-RM owns these objects).
- **Suspect it when:** a kernel client (UVM) that sets a device default space sees a different `vaRangeLo` than
  under stock, or allocates VA below 64 MiB on stock and not on ours.
- **Code:** `src/nvidia/kernel/gsp_route.rs` (`answer_cpu_rm_device_dma`, `mark_default_vaspace_set`,
  `Mirror::default_vaspace_set`, `post_dup_object`).
- **Status:** open.

### SD-132: only the fan policy's thermal channel comes from the ROM

- **Stock:** 580.178.04 sends the group (unit `0x14`, class `0x23`) once per open with every ROM channel. On two
  Quadro GV100 that is 24 rows, mask `0x1f7c3fff`, tag byte 1 (`_nv000263rm` `0x2a4272`); a Tesla V100 ROM holds the
  same 24 rows. `_nv000263rm` parses the rows, `_nv000261rm` applies the adjustment table, `_nv016161rm`
  (`0xa779a7..0xa77a25`) sets the valid range, `_nv058885rm` (`0xa74148..0xa7419c`) and `_nv016153rm`
  (`0xa77b49..0xa77b5c`) write them.
- **nvdriver:** the group has 16 rows, mask `0xffff`, tag byte `0xff`. The row of the channel that the type-1 fan
  policies name is stock's. The other 15 are a startup row: device 0, provider 0, no valid range, 125 C maximum. All
  16 are startup rows if no policy names a channel, two policies name different ones, the channel is above 15 or not
  on device 0, or the VBIOS is not available or not valid.
- **Why:** channel 0 has to exist: the PMU's leakage equation names it (entry byte `+0x1d`, PMU `0x11cc4`, `0x19b6b`)
  and halts if it is missing (`0x19b80`). Most other ROM rows belong to thermal devices that the driver does not send
  yet. Slots 14 and 15, which stock leaves empty, stay filled as before.
- **Leakage input:** with a type-1 fan policy on channel 0, the leakage equation reads stock's row: provider 5, clamped
  to -40..150 C. Without one (Tesla V100) it still reads the startup row, provider 0 without a clamp, where stock reads
  provider 5.
- **Stock's likely reason:** not applicable: it sends all devices first.
- **Suspect it when:** a fan does not follow the GPU temperature, PMU leakage power differs from stock, or it differs
  between a card with a fan policy and one without.
- **Code:** `src/nvidia/kernel/pmu_bringup.rs` (`runtime_pmu_therm_load`), `src/nvidia/src/gpu/gv100_pmu_tables.rs`
  (`gv100_fan_policy_channel_row`), comments `stock divergence SD-132`.
- **Status:** open.

### SD-142: a THERM or FAN group is not written again while an earlier SET of it has no answer

- **Stock:** 580.178.04 has no lock on a group's super-surface area after a timeout. `_nv017944rm` refuses only
  re-entry (`+0xa8`, `0x9423d2`, `0x9424b0`) and clears that flag on every exit (`0x9424a0`). It clears the staging
  copy before each SET (`0x942430..0x942444`) and marks the group as sent only after status 0 (`0x942499`). The send
  goes through `_nv012207rm` to `_nv052461rm` (`0x941d5d`). A timeout parks the sequence in phase 3 (`_nv028625rm`
  `0x5726f2`). The status does not say whether the reply was short or badly framed.
- **nvdriver:** a SET of THERM class `0x22` or `0x23`, or FAN class `0x16` or `0x17`, that was posted and got no
  reply keeps its area. `runtime_pmu_therm_load` asks for both THERM areas before it writes anything and otherwise
  returns `0x63`. Only a late reply with a good checksum and the expected message number frees the area, or the end
  of the PMU session. A damaged late reply is consumed, so no clean one can follow it: the area stays held, and so do
  the command's queue element, its memory and its sequence number. After 14 more low-priority commands that queue is
  full and each later one returns `0x65`. Before, such a reply gave the slot back; the voltage rail SET works this way
  since SD-36. A reply counts as accepted only by the SD-28 rule. The voltage load still goes on after an unclean OK
  reply, but log stage 11 is then missing.
- **Why:** the PMU may read the area at any time until it answers, so a second write could give it a mixed table.
- **Stock's likely reason:** guess, for the THERM groups only: it sends each once per open, so a second write does not
  happen. The FAN groups are written twice without a lock, at open and at close, each time by another group object
  (`_nv027043rm` `0x4631ee`, `0x46324a`; `_nv027079rm` `0x467ec0`, `0x467f1d`).
- **Suspect it when:** a voltage load returns `(0x63, 0x08000063)` or `(0xc0, 0x080000c0)` after a THERM timeout, or
  a fan SET returns `0x63`, or every low-priority PMU command returns `0x65` after a THERM or FAN timeout.
- **Code:** `src/nvidia/src/gpu/pmu_fbq.rs` (`FixedSurface::of_group_set`, `THERM_AND_FAN_SETS`, `receive`),
  `src/nvidia/kernel/pmu_bringup.rs` (`pmu_exec_unit_grp_rpc`, `runtime_pmu_therm_load`), comments `stock divergence
  SD-142`.
- **Status:** open.

### SD-135: the fan of a GV100 belongs to one PMU session, and no later open knows what that session sent

- **Stock:** 580.178.04 builds its cooler and policy objects once from the ROM (`_nv027043rm`, `_nv027079rm`) and
  makes the closing groups from them, so it needs no ROM image at close. It keeps no record of posted fan commands or
  missing answers. The fan client runs if the PMU is in mode 0 (`_nv052305rm`, PMU+0xd8c) and the setup flag
  `OBJFAN+0x139` is set (`_nv027063rm` `0x45e7fb`, `0x45e804`).
  The close `_nv027074rm` (`0x45dc70`) sends FAN_LOAD(0) and looks only at its status. A failure skips the closing
  SETs (`0x45dcc3`). A failed cooler SET (`0x45df8a`) does not stop the policy SET (`0x45dfea`), and no failure stops
  the unload. A third group (class 0x18, `0x45debe`) needs `OBJPMU+0x91b`, which GV100's `_nv052503rm` does not set.
  After a first open that failed, stock skips the unload pass. Whether its object cleanup still reaches the fan close
  is not known. Its open stops at the first failed SET (`0x45d9a3`), so it sends no policies after refused coolers.
- **nvdriver:** a fan session holds the two register words read at open and whether a fan command was sent. It keeps
  the VBIOS image (1 MiB) in memory until `cleanup`, not only during start-up. `cleanup` forgets the session only if
  the ACR unload confirmed the PMU stop. A board whose ROM tables rule out a fan that we can drive gets no session
  and no register read.
  `teardown_gv100_pmu_fan` sends stock's three commands before the PMU detach if a fan group or FAN_LOAD(1) was sent,
  accepted or not, also after a GPU open that failed later. An unclean reply to FAN_LOAD(0) is a failure (SD-28): no SET
  follows. A closing SET whose area the PMU may still read (SD-142) is not sent, nor is the policy SET if the PMU
  accepted no cooler SET; stock's close has no such check. No failure stops the detach or the PMU stop.
  The record ends with the bring-up in any case. A later open with a region still set only runs the ACR unload (SD-116).
- **A failed FAN_LOAD(0) keeps no memory:** the PMU mappings go by the confirmed stop alone (SD-116). That stop means
  that the engine reset was seen on both edges and that the ACR image, loaded after it, halted (`wait_acr_stop`). The
  firmware that ran the fan loop and read the mappings is gone then, whatever it answered.
- **Not sent:** three THERM commands of stock's unload, which are not part of its fan close. The THERM client sends
  them in its own unload `_nv059143rm` (`0xa68fe0`): function 4 (`_nv016256rm` `0xa67870`), function `0x0a`
  (`_nv016253rm` `0xa67740`) and function 3 (`_nv016358rm` `0xa6a940`). This driver has never sent them.
- **Why:** both groups are staged from the ROM rows each time. A PMU that did not stop may still drive the fan.
  A failed open may leave the PMU fan loop running, and its card must get its fan settings back. What the PMU does
  with policies for coolers that it does not have is not known.
- **Stock's likely reason:** guess: its objects also serve fan queries and settings while the driver runs.
- **Suspect it when:** a GV100 with a fan uses 1 MiB more kernel memory than one without. The fan of a GV100
  keeps its last speed after an unload, and the stage 12 line of the PMU power log has a value other than 0.
- **Code:** `src/nvidia/kernel/pmu_bringup.rs` (`FanSession`, `pmu_fan_group_set`, `teardown_gv100_pmu_fan`,
  `cleanup`), comments `stock divergence SD-135`.
- **Status:** open. Nothing starts a fan session yet.

### SD-161: a GA10x GPU's BAR1 availability leaves out the static BAR1 prefix, and RUSD's memory sections follow the escape

- **Stock:** the CPU-RM writes RUSD's `bar1MemoryInfo` in `kbusUpdateRusdStatistics_IMPL` (`kern_bus.c`, 580.178.04
  1221-1285, 620.85.02 1223-1296): `bar1Size` is the BAR1 VA space's length and `bar1AvailSize` what its heap has
  free (`eheapInfoForRange`), both in KiB. It runs at the end of every BAR1 map and unmap, failed ones included
  (`kern_bus_gm107.c` 580.178.04 3208, 3301), and at the end of `kbusStatePostLoad_GM107` (730).
  `memmgrGetBAR1InfoForDevice` answers `FB_GET_INFO` `BAR1_SIZE` (`0x05`), `BAR1_AVAIL_SIZE` (`0x1d`) and
  `BAR1_MAX_CONTIGUOUS_AVAIL_SIZE` (`0x1f`) from the same heap. `pmaMemoryInfo` is written by
  `_memmgrInitRUSDHeapSize` at `memmgrStatePostLoad` (total `pmaGetTotalMemory` less `fbOverrideStartKb`, free the
  same) and then by `_memmgrPmaStatsUpdateCb` on every PMA allocation and free (free frames << 16), the values of
  `HEAP_SIZE` and `HEAP_FREE`. Both use the non-polled sequence protocol (`gpushareddataWriteStart/Finish`). GSP-RM
  writes neither. On an idle 256 MiB BAR1 Turing board stock reports 2688 KiB of BAR1 in use.
- **nvdriver:** on the GA10x GSP-RM route with a dynamic BAR1 window (`plan_gsp_dynamic_bar1`), BAR1 VA
  `[0, static_end)` is a permanent 1:1 map of the bottom of VRAM (106 MiB on a GA102 with a 256 MiB BAR1: GSP-RM's
  reserved heap, the internal pool and an 8 MiB client prefix), which stock does not have. `0x1d`, `0x1f` and RUSD's
  `bar1AvailSize` are the aperture less stock's idle 2688 KiB less what the dynamic window maps (`0x1f` also less
  64 KiB and the window's free space outside its largest block); RUSD's `bar1Size` is the aperture
  (`gpu::bar1_stats`). Before, `0x1d` was the window's free space, so the prefix counted as used. The 2688 KiB is
  stock's Turing value; GA102's own idle value has not been recorded. The kernel side writes both RUSD sections:
  `bar1MemoryInfo` at the link and after every dynamic-window map, unmap and retried unmap, as stock does, and
  `pmaMemoryInfo` (from `HEAP_SIZE` and `HEAP_FREE`) at the link with what is already free (stock writes
  free = total first), then at the end of each escape, close or GPU release that changed video memory, and of each
  allocation and free the kernel side makes for itself outside an escape (a modeset scanout buffer, an HMM root),
  instead of inside each allocation and free. A section already published with the same values is not written again.
  A GPU without a dynamic window (a ReBAR GPU on 1:1 static BAR1) gets no `bar1MemoryInfo`: stock's static-BAR1
  formula (VA free plus the static map's size less the PMA memory in use) is not modelled, the section keeps
  timestamp 0, and 620 userspace tries its read 100,000 times before it falls back to `FB_GET_INFO`.
- **Why:** 620.85.02's Vulkan budget (`libnvidia-glcore`, the function at `0xac1860`) counts `bar1Size -
  bar1AvailSize` as the BAR1 heap's usage and gives it a budget of the heap size less that usage less a reserve.
  With the prefix counted, usage started at 106 MiB, and after a second device's mappings the budget fell to the
  usage (`dEQP-VK.info.device_memory_budget_multi_instance`). Without the RUSD sections, every budget query cost two
  `FB_GET_INFO` controls and 100,000 reads of an unwritten timestamp.
- **Stock's likely reason:** not applicable (stock has no static prefix, and its heap is the CPU-RM's own PMA).
- **Suspect it when:** a program maps more device-local host-visible memory than the window has room for while
  `BAR1_AVAIL_SIZE` or the Vulkan budget still shows space (the values can claim up to `static_end` - 2688 KiB more
  than the window can map; the map then fails with `NV_ERR_NO_MEMORY`, as a full BAR1 does on stock); nvidia-smi's
  BAR1 use differs from stock on a GA10x GPU; a ReBAR GPU's BAR1 budget queries are slow.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`bar1_stats`), `src/nvidia/src/rmapi/rusd.rs` (`write_section`),
  `src/nvidia/kernel/gsp_route.rs` (`bar1_stats`, `rusd_write_bar1`, `rusd_write_pma`, `rusd_mem_refresh`),
  comments `stock divergence SD-161`.

### SD-164: a link of a GV100 whose peer has stopped is reported as down without reading its register

- **Stock:** when a GPU is unloaded, `_nv042086rm` marks the other end of each of its links as disconnected. The next
  `0x20803002` on the other GPU then says that the link is not connected. The link state in the same answer still comes
  from the hardware through `0x20800a93` (`_nv057433rm`).
- **nvdriver:** the link state comes from the facts that were stored when the links were trained. The end of a runtime
  removes the links of that GPU at both ends, so `0x20803002` says not connected, link state INIT and sublinks off.
- **Why:** the answer has no register read of its own, and a link without a peer cannot carry traffic.
- **Stock's likely reason:** guess: the control shows the link hardware as it is, for diagnosis.
- **Suspect it when:** a tool shows a link as inactive here and in another state on stock after one GPU of a pair was
  unbound.
- **Code:** `src/nvidia/src/rmapi/system.rs` (`GpuTable::drop_nvlinks_of`, comment `stock divergence SD-164`).
- **Status:** open.

### SD-166: a power-gating parameter list that stock accepts is NOT_SUPPORTED on Maxwell, Pascal and GV100

- **Stock:** 580.178.04 `nv-kernel.o_binary` (proprietary flavour, monolithic RM). `0x20801706`
  QUERY_POWERGATING_PARAMETER (`_nv058223rm`) and `0x20801707` SET_POWERGATING_PARAMETER (`_nv058225rm`) take a list
  of 12-byte entries (`parameter`, `parameterExtended`, `parameterValue`). `embeddedParamCopyIn` (`_nv026822rm`) copies
  the list in first, before the handle lookup, for a user caller only. A list that passes goes to `_nv043115rm` /
  `_nv043147rm`. Both skip an entry whose engine (`parameterExtended`) is above `0x14` or not in the mask at `+0xe0` of
  the power-gating controller (`Lpwr+0x11c0`, `_nv042890rm`). For the other entries the query reads the controller's
  per-engine state and the PMU (parameters 1, 2, 5..8, `0xe`, `0x13`, `0x15`, `0x21`, `0x22`, `0x26`..`0x2b`,
  `0x200`, `0x202`, `0x303`, `0x304`; another one gives NOT_SUPPORTED). The set (parameters 1, 2, `0xe`, `0x303`,
  `0x304`; another one gives INVALID_ARGUMENT) disallows or allows power gating of the engine (`0xe`,
  `_nv042924rm` / `_nv042925rm`) or changes its thresholds. A set without a controller gives NOT_SUPPORTED, and a
  query without one gives OK with the list unchanged.
- **nvdriver:** gives NOT_SUPPORTED, with the parameters unchanged, to every list that stock's copy and handler
  accept. It refuses a NULL list, a zero count and a list the copy refuses with INVALID_ARGUMENT, as stock does, but
  only after the handle lookup. It also applies the copy's 1 MiB limit to kernel callers. A serialized request with
  valid handles and the expected parameter size gets LIB_RM_VERSION_MISMATCH before the list check.
- **Why:** nvdriver has no model of the power-gating controller. Its supported-engine mask starts as `0x1ffff7` in
  `_nv021616rm` and loses bits through Lpwr and PMU state that is not settled
  (`reports/gpu-graphics-zbc-validation.json`). A guessed answer would be worse than a refusal, and a set would change
  power gating on the hardware. The only user found is `libcuda.so.580.178.04` (set, parameter `0xe`, one entry),
  and it sends that only after `0x20801704` succeeds, which stock 580 does not export.
- **Stock's likely reason:** not applicable.
- **Suspect it when:** a tool on Maxwell, Pascal or Volta reports that ELPG, MSCG or another power-gating feature
  cannot be queried or changed, or a kernel client gets INVALID_ARGUMENT from one of these two controls for a list of
  more than 87381 entries.
- **Code:** `src/nvidia/src/rmapi/gpu.rs` (`powergating_parameter_list`, comment `stock divergence SD-166`).
- **Status:** open.
