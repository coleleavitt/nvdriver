# Milestones for Targets

Issue #998 asks for a forward direction: which targets are in progress, what counts as done, and where a new
contribution fits. This page defines that. It does not replace [docs/PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md)
(per-device verification status) or [docs/PARITY_LEDGER.md](PARITY_LEDGER.md) (operation-level parity inventory);
each milestone names the evidence document that decides when it is met.

```mermaid
flowchart LR
    M1["M1 Pre-GSP parity<br/>Maxwell, Pascal, Volta"] --> M5
    M2["M2 Turing/Ampere<br/>GSP parity"] --> M5
    M3["M3 Ada parity"] --> M5
    M4["M4 Blackwell 2<br/>bring-up"] --> M5
    M5["M5 Desktop<br/>daily driver"] --> M6["M6 Validation and<br/>release hygiene"]
```

## How a milestone is defined

- One milestone per **target**, not per subsystem. A subsystem PR belongs to the milestone of the architecture it
  unblocks; a change that unblocks several targets carries the label of each.
- A milestone is **met** only with the evidence named in its exit criteria, recorded in the linked document.
  Offline oracles are `[A]`/`[D]` evidence and never close a silicon gap on their own (AGENTS.md §1.3).
- GitHub milestones carry the same names, so an issue or PR can be assigned without ambiguity.

## M1 - Pre-GSP parity blockers (Maxwell 1/2, Pascal, Volta)

**Target.** Every pre-GSP chip tuple in `src/nvidia/src/gpu/chip_arch.rs` completes a stock-equivalent bring-up
(`[O]` on physical silicon) and every open pre-GSP issue either lands a fix or documents a stock-equivalent
explanation.

**Exit criteria.** `tools/validate_all.sh` on a quiet tree reports PASS for every step it currently runs (the
script prints one PASS/FAIL/SKIP line per step and no aggregate summary; the documented SKIP reasons for the
stock-binary parity ledger and for `--offline` do not count as failures, and a step added to the script must be
added here and to AGENTS.md §1.5 together); the field reports for every enabled pre-GSP tuple reach `nvidia-smi`
and a CUDA round trip with stock parity digests; GPU support matrix rows for Maxwell 1/2, Pascal and Volta show
"verified" in every column cell the matrix defines for the tuple (boot, MMU mapping, CUDA, UVM, hwmon, display where
applicable), not "partial" in any of them; and every open pre-GSP issue named in the target is either fixed with a field report or
carries a stock-equivalent explanation.

## M2 - Turing/Ampere GSP parity

**Target.** GSP-RM boot, unload, CUDA, UVM and hwmon on TU10x and GA10x match stock 580.178.04 byte-for-byte on
the documented workloads.

**Exit criteria.** For each named workload (GSP-RM boot, unload, CUDA, UVM, hwmon), on both Turing and Ampere, a
stock-comparison run is recorded with field-for-field matching digests (a subset match or a digest computed from
different fields does not count) and no unexplained field difference; a workload
that was never compared, including UVM or hwmon left untested on one of the two architectures, does not count;
`docs/PARITY_AND_UNLOCKS.md` rows for Turing and Ampere lose their remaining caveats.

## M3 - Ada parity

**Target.** Ada (AD10x) keeps the RTX 4060/4090 results while the known gaps close: display class `0x73`, the
615 hwmon mirror, and the `total_mem`/`pageable_memory_access` differences named in the matrix.

**Exit criteria.** Each named gap (display class `0x73`, the 615 hwmon mirror, the `total_mem`/`pageable_memory_access`
differences) is either fixed with a recorded stock comparison or listed in the matrix as hardware that was never
tested; no other caveat remains on the Ada row; the 615 profile reaches the same parity as 580.

## M4 - Blackwell 2 (GB20x) bring-up

**Target.** GB202/GB203/GB205 reach GSP-RM boot, MMU format 3 mappings and a CUDA round trip (see #988, #895,
#1136, #1178).

**Exit criteria.** Each of GB202, GB203 and GB205 has its own recorded evidence for GSP-RM boot, MMU format 3
mappings, `vkCreateDevice` and a CUDA round trip without the format-2 page-table fault; a single chip's report does
not satisfy the family row, and the matrix row stops saying "partial" only when all three are recorded.

## M5 - Display/desktop daily driver

**Target.** `nvidia_rs_modeset` + `nvidia_rs_drm` drive a consumer card as a daily desktop: KMS modes, vblank,
PRIME, fbcon handover, suspend/resume, without Xid.

**Exit criteria.** The display column of the field reports shows KMS modes, vblank, PRIME, fbcon handover and
suspend/resume, plus a full session (compositor + game/video) with no Xid, on at least two architectures, with no
stock-driver fallback. The evidence is recorded in the field-report issue (captures and kernel lines) and the
corresponding rows of `docs/PARITY_AND_UNLOCKS.md` are updated from the report.

## M6 - Validation and release hygiene

**Target.** The 36-step gate, the kernel-object gate and the VM tests are the only release gate; no merge lands
without an automated review on the head.

**Exit criteria.** `tools/validate_all.sh` runs green on CI-equivalent hardware for every release candidate, not
just once in the milestone; the AGENTS.md §3 merge gate is followed for every merge in a milestone, including
documentation-only merges (an automated review on the head, findings resolved). The only SKIP a release candidate may
carry is the stock-binary parity ledger when the closed binaries are absent; a VM step is not skipped for a release
(the harness is built with `tools/vm/build_guest_test.sh` and the step runs), and the kernel-object gate is never
skipped. The kernel-object gate runs its IBT case with `NV_RS_KERNEL_IBT=1` and the release record quotes that
evidence: a green run where IBT was not enforced is a skipped rule, not a pass. The release record names the SKIP and
its reason; "green" means no FAIL on any step that ran, with every
SKIP accounted for in the record.

## Current status

Status is the per-device table in the "Per-device status" section of [docs/PARITY_AND_UNLOCKS.md](PARITY_AND_UNLOCKS.md),
not this page. This page is
the index: pick the milestone row that matches the target, read the named evidence document, and only then claim
progress.
