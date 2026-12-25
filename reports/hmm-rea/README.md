# HMM for the 6xx driver profiles: architecture map (step 1 of the REA loop)

Status: **analysis only, no code yet.** Written 2026-12-09 for the AD10x (RTX 4090) path under the 615.71.09 profile.

**Update 2026-12-22 (re-cut on master):** this file comes from the first HMM series (`review/uvm-hmm-h4`). Its H0
(§4 as written, §8) is superseded: master now has the UVM kernel channel (#2021) and replayable-fault servicing through
`r620_service` (#2071), and the re-cut series builds on those instead. §4 describes the tree at `980e5454`, not
today's master. §2, §3, §5, §6 and §9 (H1) still hold.

Evidence classes, as AGENTS.md §1.3 asks:

- **[OGKM]**: the open kernel modules source of the release, here `open-gpu-kernel-modules` 615.71.09
  (`kernel-open/nvidia-uvm/`, `src/nvidia/src/kernel/gpu/mmu/`, `src/nvidia/src/kernel/rmapi/nv_gpu_ops.c`). Stock 615
  on the user's machine *is* this open module, so its source is the behaviour to match. The REA MCP tools were not
  available in the session that wrote this; every function named below still needs the REA pass against the
  615.71.09 `nvidia-uvm.ko`/`nv-kernel.o_binary` before its port (step 2).
- **[HW]**: trial `run-20261209-135225` on the 4090 (stock 615 reference and nvidia_rs, same userspace).
- **[CODE]**: the nvidia_rs tree at `upstream/master` `980e5454`.

## 1. What differs today

[HW] Stock 615 answers `UVM_PAGEABLE_MEM_ACCESS` with 1 and `UVM_MM_INITIALIZE` with `NV_OK`. nvidia_rs answers 0 and
`NV_WARN_NOTHING_TO_DO` (0x10006).

[CODE] `kernel/uvm_node.rs` passes `Environment::PROPRIETARY_BUILD` (`va_space_mm: false`, `pageable_memory: false`)
to every ioctl and mmap (`uvm/va_space.rs`), i.e. the closed 580 package's `nvidia-uvm.ko`, whose `uvm_linux.h` has
`UVM_CAN_USE_MMU_NOTIFIERS() == 0`.

## 2. When stock enables HMM [OGKM 615]

| Function | Condition |
|---|---|
| `UVM_IS_CONFIG_HMM()` (`uvm_linux.h:90`) | `CONFIG_HMM_MIRROR && CONFIG_DEVICE_PRIVATE && NV_MIGRATE_DEVICE_RANGE_PRESENT` |
| `UVM_CAN_USE_MMU_NOTIFIERS()` (`uvm_linux.h:121-125`) | `CONFIG_MMU_NOTIFIER` (`CONFIG_HMM_MIRROR && NV_MMU_INTERVAL_NOTIFIER` is `UVM_HMM_RANGE_FAULT_SUPPORTED()`, lines 100-104; this row said so before 2026-12-12) |
| `uvm_va_space_mm_enabled_system()` (`uvm_va_space_mm.c:167`) | `UVM_CAN_USE_MMU_NOTIFIERS() && uvm_enable_va_space_mm` (module parameter, default 1) |
| `uvm_va_space_mm_enabled(va_space)` | the above, and not `UVM_INIT_FLAGS_MULTI_PROCESS_SHARING_MODE` |
| `uvm_hmm_is_enabled_system_wide()` (`uvm_hmm.c:130`) | not `uvm_disable_hmm` (module parameter, default false), not Confidential Computing, `uvm_va_space_mm_enabled_system()` |
| `uvm_va_space_init_pageable_access` (`uvm_va_space.c:201`) | `pageable.access_enabled` = ATS enabled **or** `uvm_hmm_is_enabled_system_wide()` |
| `uvm_hmm_is_enabled(va_space)` (`uvm_hmm.c:147`) | system-wide, `va_space_mm` enabled, `pageable.access_enabled`, `pageable.cdmm_enabled` |
| `uvm_api_pageable_mem_access` (`uvm.c:989`) | returns `pageable.access_enabled` |

The user's kernel (Void 7.3.1) has `CONFIG_MMU_NOTIFIER=y`, `CONFIG_HMM_MIRROR=y`, `CONFIG_DEVICE_PRIVATE=y`.

Which GPUs: NVIDIA documents HMM for Turing and newer with the open module [ANN]. That has to be found in the code
(fault-buffer and devmem support per `parent_gpu`), not copied from the documentation.

## 3. What HMM is built on [OGKM 615]

`uvm_hmm.c` (4045 lines) does not stand alone. It works on the same `uvm_va_block_t` as managed memory:

- **Populate on GPU fault.** A kernel touching `malloc()` memory raises a replayable GPU fault. The fault service
  (`uvm_gpu_replayable_faults.c` → `uvm_hmm_va_block_service_locked`) makes the pages CPU-resident with
  `hmm_range_fault()` (`uvm_hmm.c:2477-2540`) and maps them into the GPU page tables of the VA space.
- **Invalidation.** Every HMM `va_block` has an `mmu_interval_notifier` (`mmu_interval_notifier_insert`,
  `uvm_hmm.c:663`). A CPU-side unmap, `munmap`, `fork` COW etc. invalidates the GPU mappings.
- **Migration to vidmem.** Device-private pages (`uvm_devmem.c`, `memremap_pages`) and `migrate_vma_setup()`
  (`uvm_hmm.c:557`), with copy-engine pushes, for `cudaMemPrefetchAsync`/`UVM_MIGRATE` and access-counter or
  fault-driven migration.
- **The mm.** `UVM_MM_INITIALIZE` and `uvm_va_space_mm_register` (`uvm_va_space_mm.c:182`) bind the VA space to
  `current->mm` (`mmgrab`) and tear it down on close.

There is no ioctl that announces a `malloc()` range in advance. **Without GPU fault servicing, HMM cannot work.**

## 4. What nvidia_rs has on AD10x [CODE]

- **No UVM GPU fault servicing on the GA10x/AD10x path.**
  - `uvm/replayable_faults.rs` and `kernel/fault_ring.rs` / `fault_owner.rs` drive the GV100 replayable fault buffer
    directly (`NV_PFB_PRI_MMU_FAULT_BUFFER_*(1)`, `0x100e38..`), polled by `nv_rs_uvm_fault_work_fn`
    (`kernel-open/nvidia/uvm_node.c`). That is the pre-GSP path.
  - On the GSP path `ga10x_gsp.rs` logs `MMU_FAULT_QUEUED` and does nothing: "nvidia_rs registers no UVM interrupt
    callback on this path; the fault stays in GSP-RM's buffer".
  - The `nvUvmInterfaceInitFaultInfo` export (`uvm_interface_ffi.rs` / `interface_dispatch.rs::init_fault_info`) hands
    out the GV100 ring; on AD10x there is none.
- **Managed memory is populated eagerly, not on fault.** `va_space.rs` "Not modelled: … managed memory (a range created
  by `mmap` is tracked but never populated)"; the backend hooks `managed_map_cpu_gpu` / `managed_prefetch_gpu` /
  `managed_unmap_gpu` map whole ranges up front. That is probably why the CUDA parity suite's managed-memory key
  passes without faults (not checked).
- `uvm/hmm.rs` (192 lines) is a state skeleton with no kernel side.

## 5. How stock gets replayable faults on a GSP client [OGKM 615]

1. UVM's `nvUvmInterfaceInitFaultInfo` → `nvGpuOpsInitFaultInfo` (`nv_gpu_ops.c:~9420`):
   - allocates the `MMU_FAULT_BUFFER` class (`NVB069_ALLOCATION_PARAMETERS`);
   - `NVB069_CTRL_CMD_FAULTBUFFER_GET_SIZE`, maps the buffer to the CPU;
   - `NVB069_CTRL_CMD_FAULTBUFFER_GET_REGISTER_MAPPINGS` for GET/PUT/INFO and the hub interrupt registers.
   - With Hopper CC and GSP-owned fault buffers a shadow buffer is used instead; not on AD10x.
2. The class constructor → `kgmmuFaultBufferReplayableAllocate` (`kern_gmmu.c:~1225`):
   - allocates `replayableFaultBufferSize` (from `NV2080_CTRL_INTERNAL_GMMU_GET_STATIC_INFO`) in CPU-RM;
   - as a GSP client, sends `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` with the buffer's PTE array
     (`faultBufferPteArray`, `faultBufferSize`, `hClient`, `hObject`) to GSP-RM, which programs the HW buffer.
3. `kgmmuGetFaultRegisterMappings_TU102` (`arch/turing/kern_gmmu_tu102.c:~190`): GET/PUT/INFO are
   `NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_{GET,PUT,INFO}(index)` in the BAR0 VF window; the interrupt is the
   `MC_ENGINE_IDX_REPLAYABLE_FAULT` vector. UVM then reads and replays the buffer itself (Ampere/Ada fault buffer
   HALs), as on Volta.

## 6. Plan (replaces H1–H5 in `WIP_STUFF_HANDOFF.md`)

Each step is a PR from `upstream/master`, REA-first (AGENTS.md §1), and only enabled when the step before it works.

| Step | Content | Depends on |
|---|---|---|
| **H0** | **Replayable GPU faults on AD10x.** Allocate the replayable buffer in the kernel side, `INTERNAL_GMMU_REGISTER_FAULT_BUFFER` to GSP-RM (615 and 580 layouts), read/replay through the VF window, AD10x fault-packet format, poll (as today on GV100) before an interrupt path; `nvUvmInterfaceInitFaultInfo` hands it to a stock `nvidia-uvm.ko` too. Test: a fault on an unmapped managed page is serviced instead of hanging. | — |
| **H1** | `Environment` from profile and kernel: 580 keeps the closed module's behaviour, a 6xx profile on a kernel with HMM support behaves like the open module (`uvm_disable_hmm`, `uvm_enable_va_space_mm`). Lands together with H2/H3, never alone. | H0 |
| **H2** | `va_space_mm`: `UVM_MM_INITIALIZE`, `mmgrab`, teardown, `mmu_interval_notifier` in a new `hmm_adapter.c` + Rust module + `tests/hmm-mock/`. | H1 |
| **H3** | Fault service for pageable addresses: `hmm_range_fault()`, GPU PTEs to the system pages, invalidation from the notifier. **First point at which `malloc()` memory works on the GPU.** | H0, H2 |
| **H4** | Migration: device-private pages, `migrate_vma_*`, `UVM_MIGRATE` on HMM ranges. | H3 |
| **H5** | Tests: mocks, QEMU guest, then a trial with a CUDA kernel on `malloc()` memory, against stock 615. | each step |

H0 also lets managed memory work on demand (faults) instead of only through eager population, which is how stock runs
it on Pascal and newer. Whether the 615 libcuda changes behaviour when `concurrentManagedAccess` changes has to be
checked in a capture before H0 is enabled.

## 7. Open questions

- The exact `NV2080_CTRL_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` params layout in 580.178.04 and 615.71.09 (REA, and the
  profile tables).
- The AD10x fault packet (`clc369.h`): same 32-byte `NVC369_BUF_ENTRY` as Volta?
- Whether GSP-RM forwards the replayable-fault interrupt vector to CPU-RM on AD10x, or CPU-RM owns it (`intrGetVectorFromEngineId`).
- What the 615 libcuda queries additionally once `pageableMemAccess` is 1 (stock 615 capture with an HMM workload).

## 8. H0 notes (step 2 groundwork, [OGKM 615] unless marked)

- **Registration control.** `NV2080_CTRL_CMD_INTERNAL_GMMU_REGISTER_FAULT_BUFFER` = `0x20800a9b`, params
  `{ NvHandle hClient; NvHandle hObject; NvU32 faultBufferSize; NvU64 faultBufferPteArray[256] (8-aligned) }`, the same
  in the 580.178.04 and 615.71.09 headers. The control tables decoded from the binaries agree on 2064 bytes
  (`profile/v615_71_09/tables.rs:745`, flags `0x400c0`). Unregister is `0x20800a9c`. CPU-RM sends one PTE per 4 KiB
  page (`memdescGetPtePhysAddrs(..., AT_GPU, ...)`), at most 256 pages, size from `replayableFaultBufferSize` of
  `NV2080_CTRL_INTERNAL_GMMU_GET_STATIC_INFO`.
- **Registers.** `NV_VIRTUAL_FUNCTION_PRIV_MMU_FAULT_BUFFER_{LO,HI,GET,PUT,SIZE}(i)` at `0x3000 + i*32` (+0, +4, +8,
  +0xC, +0x10) in the VF window; the replayable buffer is index 1 (`NV_VIRTUAL_FUNCTION_PRIV_MMU_REPLAY_FAULT_BUFFER`).
  On a PF the window starts at BAR0 `0xB80000` (`gpuGetVirtRegPhysOffset_TU102`: `DRF_BASE(NV_VIRTUAL_FUNCTION_FULL_PHYS_OFFSET)`).
  GET: `PTR` 19:0, `GETPTR_CORRUPTED` 30 (write 1 to clear), `OVERFLOW` 31 (write 1 to clear); PUT: `PTR` 19:0 and the
  same two flags read-only. Source: `turing/tu102/dev_vm.h`. nvidia_rs already drives this window for TLB invalidates
  (`ga10x_mem.rs::tlb_invalidate`, `VfTlbInvalidate`).
- **Packet format.** Ada's UVM fault-buffer HAL is Ampere's (`uvm_hal.c`: AD100 → parent GA100, no own ops), which
  parses the Volta/Turing `NVC369_BUF_ENTRY`. So `uvm/fault_packet.rs` should apply unchanged; the Ampere
  `get_mmu_engine_type` override is the one difference to check.
- **Replay.** Stock UVM replays with a host method push on one of its own channels (`uvm_hal_turing_replay_faults`:
  `MEM_OP_A..D`, `TLB_INVALIDATE_REPLAY_START`/`START_ACK_ALL`, `MMU_TLB_INVALIDATE_TARGETED` on a dummy PDB). The VF
  register `NV_VIRTUAL_FUNCTION_PRIV_MMU_INVALIDATE` (`0x30B0`) also has a `REPLAY` field (5:3: `START` 1,
  `START_ACK_ALL` 2, `CANCEL_TARGETED` 3, `CANCEL_GLOBAL` 4, `CANCEL_VA_GLOBAL` 5). Using the register would avoid a
  kernel-owned channel on AD10x, but it is not what stock UVM does; decide after the REA pass whether the difference is
  observable (it is not visible to userspace, only in timing and in which engine carries the replay).
- **Interrupt.** Stock maps the `MC_ENGINE_IDX_REPLAYABLE_FAULT` vector (`intrGetVectorFromEngineId`); H0 can poll first,
  as `nv_rs_uvm_fault_work_fn` does on GV100.

### 8.1 H0 implementation state (offline; first hardware trial in 8.2)

- Core: `uvm/replayable_faults.rs` consumes a GSP-RM-owned buffer (`RingRegs::Vf`, `attach_gsp_owned`,
  `issue_vf_replay`). Unit tests 15/15 on the user's machine. Since the re-cut onto `master` the VF `GET`/`PUT`
  registers come from `uvm/r620_faults.rs` (#1231, derived from `FaultBufferRegMap::gh100`), the invalidate register
  from `gpu/ga10x_gsp.rs` (`VF_MMU_INVALIDATE`), and the kernel takes the control numbers, parameter sizes and the
  buffer geometry (`GmmuStaticInfo::replayable`) from `r620_faults` too; H0 adds no second copy of them.
- Kernel: `src/nvidia/kernel/ga10x_faults.rs`, behind `ga10x_replayable_faults=1` (default 0), Ampere GA10x and Ada
  only (`!mem.v3`).
  - `link` (from `ga10x::publish_facts`, after `rusd_link`): `0x20800a59` -> size; coherent sysmem buffer
    (`nv_rs_uvm_alloc_fault_buffer`); `0x20800a9b` with GSP-RM's internal client/subdevice and one address per 4 KiB
    page; ring attached to the VF window; poll worker started. A lost register answer leaves the buffer to GSP-RM.
  - `unlink` (in `Ga10xGpu::teardown`, before `gsp.fini`): stop consuming, `0x20800a9c`. `release` after `gsp.fini`:
    free only when GSP-RM's DMA is confirmed stopped; a quarantined GPU keeps the buffer.
  - Service: the GV100 poll worker (`nv_rs_uvm_fault_work_fn`) now also walks the GA10x buffers
    (`rmapi_node::service_replayable_faults`), with the existing `ManagedFaultMapper`.
- Deviations from stock, all on purpose: registration at GSP-RM boot instead of at UVM's first GPU retain, internal
  handles instead of the `MMU_FAULT_BUFFER` object's, polling instead of the replayable-fault interrupt, replay by
  register instead of a host push.
- Open for the trial: whether CUDA's VA spaces on AD10x fault replayably at all (the faulting flag of the VA space
  UVM registers); what GSP-RM logs on register/unregister; the Xid 31 print for a cancelled fault shows channel 0
  on GA10x (`nv_rs_rmapi_rc_recover_fault` knows only native GPUs).

### 8.2 H0 hardware trial (2026-12-09, RTX 4090 AD102, 615.71.09 GSP-RM, [HW])

Run `run-20261209-155907` of `tools/ada_single_gpu_trial.sh` with `ga10x_replayable_faults=1` on `342ceb62`
(through `wip-stuff`).

- Registration: `fault buffer registered (DMA address, bytes, status) … 54000 0 0`. GSP-RM reported 0x54000 bytes
  (84 pages, 10 752 packets of 32 bytes), `0x20800a9b` returned `NV_OK`.
- Service: one pass during the parity suite, `UVM replayable fault batch serviced: raw=128 mapped=1 replays=1`. The
  open question from 8.1 is answered: CUDA's VA spaces on AD10x do fault replayably, packets arrive in the VF-window
  ring, and a replay through `PRIV_MMU_INVALIDATE` lets the faulting work continue.
- Result: `uvm_managed_ok` true, `uvm_managed_digest` `0x5050221f` equal to stock 615, `concurrent_managed_access` 1
  as in stock. All other parity digests equal stock. No `TLB invalidate timed out`, no `service pass failed`, no Xid,
  taint unchanged, no stuck task.
- Not covered by this run: teardown (`0x20800a9c` and `release`); the trial leaves `nvidia_rs` loaded. The cancel
  path (non-replayable outcome) did not occur.
- Still open: the REA pass against the closed 615 binaries; whether the 128 raw packets for a single mapped page are
  duplicates of one fault (the coalescing count is not logged).

## 9. H1: the environment from profile and kernel (offline, inert)

Code on `pr/uvm-hmm-h1` (stacked on `pr/uvm-hmm-v2`). Evidence [OGKM 615]; the REA pass against the closed
615.71.09 `nvidia-uvm.ko` is still owed, as for every step here.

- Core `uvm/va_space.rs`:
  - `Environment::stock(ModuleConfig)` gives what the stock module has at load. Without a driver profile it is
    `PROPRIETARY_BUILD`. With a 6xx profile:
    - `va_space_mm` = `CONFIG_MMU_NOTIFIER && uvm_enable_va_space_mm`
    - `pageable_memory` = `UVM_IS_CONFIG_HMM() && !uvm_disable_hmm && va_space_mm`
    - ATS and Confidential Computing are false: neither is supported.
  - `Environment::limited_to(HmmSupport)` keeps only what the kernel side implements. An mm needs H2; pageable
    memory needs H2 and H3.
  - Tests: `environment_follows_the_stock_module_at_load`, `module_config_bits_name_each_input`,
    `environment_is_limited_to_the_implemented_hmm_steps`.
- Kernel:
  - `uvm_node.c` reports `CONFIG_MMU_NOTIFIER`, `UVM_IS_CONFIG_HMM()` and the stock parameters
    `uvm_enable_va_space_mm` (int, default 1) and `uvm_disable_hmm` (bool, default false) once at load
    (`nv_rs_uvm_set_module_config`).
  - `migrate_device_range()` is probed in `kernel-open/compat_probes.mk` (`NV_RS_HAVE_MIGRATE_DEVICE_RANGE`).
  - `uvm_node.rs` builds every request's environment from that word and the active profile, limited to
    `HMM_SUPPORT`.
- **`HMM_SUPPORT` is `HmmSupport::NONE`**, so H1 changes no reply yet: `UVM_PAGEABLE_MEM_ACCESS` stays 0 and
  `UVM_MM_INITIALIZE` stays `NV_WARN_NOTHING_TO_DO` until H2 sets `va_space_mm` and H3 sets `pageable_faults`. This is
  the "never alone" rule of §6 in code.
- Not modelled yet (H2/H3): the per-VA-space `pageable.cdmm_enabled` (set at `UVM_REGISTER_GPU` from the GPU's NUMA
  mode, `uvm_va_space.c:845-850`) that `uvm_hmm_is_enabled(va_space)` also needs, and `migrations_enabled`
  (`uvm_disable_sam_migration`, `UVM_INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS`, the `!UVM_CAN_USE_DEVICE_PRIVATE_MEMREMAP_PAGES()` hack).


## 10. H2: the VA space's mm (offline)

Code on `pr/uvm-hmm-h2` (stacked on `pr/uvm-hmm-h1`). Evidence [OGKM 615] (`kernel-open/nvidia-uvm/uvm.c`,
`uvm_va_space_mm.c`, `uvm_va_space.c`, `uvm_user_channel.c`); the REA pass against the closed 615.71.09
`nvidia-uvm.ko` is still owed.

- `HMM_SUPPORT` (`kernel/uvm_node.rs`) now has `va_space_mm: true`, `pageable_faults: false`. Under a 6xx profile on a
  kernel with `CONFIG_MMU_NOTIFIER` and `uvm_enable_va_space_mm` (default 1), a VA space outside multi-process sharing
  mode has an mm association, as in stock. Under 580.178.04 (no profile) nothing changes.
- **References** (`kernel-open/nvidia/uvm_node.c`, per file handle):
  - `UVM_INITIALIZE` keeps the creating mm with `mmgrab` (`uvm_va_space_mm_register`, `uvm_va_space_mm.c:182-216`).
    Stock does this under the mmap write lock together with the VA space's creation; here it follows the core's
    `UVM_INITIALIZE` under the UVM lock, which is what serializes concurrent initializers. The
    `__mmu_notifier_register` stock adds for pageable access belongs to H3.
  - `UVM_MM_INITIALIZE` takes `mmget_not_zero` on that mm, and the call binds it only with that reference
    (`!mm || !mmget_not_zero(mm)` is `NV_ERR_PAGE_TABLE_NOT_AVAIL`, `uvm.c:110-114`). A bound mm file keeps the user
    reference and the VA-space file (`fget`); otherwise both are dropped after the locks.
  - Closing the mm file (`uvm_release_mm`, `uvm.c:231-247`): `nv_rs_uvm_file_mm_shutdown`, then `mmdrop`, `mmput` and
    `fput`, in stock's order and with no lock held (`mmput` can tear the mm down, which closes this module's VMAs).
  - Closing a VA-space file whose mm was never bound drops the `mmgrab` (`uvm_va_space_destroy`, `uvm_va_space.c:648-649`).
- **Core** (`uvm/va_space.rs`):
  - `VaSpace::bind_mm` is the one `uvm_api_mm_initialize` decision for the host model (`File`) and the kernel's
    `KernelFile` (the two copies of it are gone); `NV_ERR_IN_USE` is now `status::IN_USE`.
  - `VaSpace::mm_shutdown` (`uvm_va_space_mm_shutdown`, `uvm_va_space_mm.c:328-427`): `disallow_new_registers`, every
    user channel stopped and then detached, `user_channels_stopped`, the mm `RELEASED`. A GPU VA space with an
    unconfirmed stop keeps its channels mapped, as in `remove_gpu_va_space`.
  - After it, `UVM_REGISTER_GPU` answers `NV_ERR_PAGE_TABLE_NOT_AVAIL` (`uvm_va_space.c:892-896`, after the
    duplicate check, the GPU released again) and `UVM_REGISTER_CHANNEL` `NV_ERR_INVALID_STATE` (`uvm_user_channel.c:557-558`,
    before the duplicate check). `UVM_REGISTER_GPU_VASPACE` already needed an alive mm.
- **Not done in H2, and why:** the replayable fault buffers are not flushed and nothing waits for retainers, because
  no fault or worker path takes the mm before H3; `nvUvmInterfaceUnsetPageDirectory` stays with the GPU VA space's
  destruction (it has no effect on accesses outside MPS, and these VA spaces are not MPS servers). Both come with H3.
- **What changes on the card:** `UVM_MM_INITIALIZE` answers `NV_OK` as stock 615 (was `NV_WARN_NOTHING_TO_DO`), and
  `UVM_REGISTER_GPU_VASPACE` before it answers `NV_ERR_PAGE_TABLE_NOT_AVAIL`, as stock. `UVM_PAGEABLE_MEM_ACCESS`
  stays 0 until H3.
- Tests (core): `kernel_mm_initialize_needs_a_live_mm`, `mm_shutdown_stops_and_detaches_the_channels_and_closes_registration`.

## 11. H3: GPU faults on pageable addresses (plan, step 1 of the REA loop)

Status: **analysis and plan, no code yet** (2026-12-13). Evidence [OGKM 615] (`kernel-open/nvidia-uvm/uvm_hmm.c`,
`uvm_gpu_replayable_faults.c`, `uvm_va_space_mm.h`); [HW] from the nvdiag runs of 2026-12-13; [CODE] the tree at
`pr/uvm-hmm-h2`. The REA pass against the closed 615.71.09 `nvidia-uvm.ko` is still owed.

### 11.1 What stock does on a GPU fault at a `malloc()` address [OGKM 615]

1. **Dispatch** (`service_fault_batch_dispatch`, `uvm_gpu_replayable_faults.c:1940-2000`): a fault outside every UVM
   `va_range` goes to `uvm_hmm_va_block_find_create` when the VA space has an mm, else it is `NV_ERR_INVALID_ADDRESS`
   (cancelled).
2. **Locks** (`service_fault_batch`, `:2280-2300`; `uvm_va_space_mm_retain_lock`, `uvm_va_space_mm.h:155-161`): per VA
   space of the batch, the service **retains the mm and takes `mmap_lock` for read before the VA space lock**. Lock
   order: mmap_lock → VA space → VA block. Faults are fetched and translated to a VA space before any of these.
3. **HMM block** (`hmm_va_block_find_create`, `uvm_hmm.c:603-689`): `find_vma`, a `uvm_va_block_t` over the
   `UVM_VA_BLOCK_SIZE` (2 MiB) aligned interval clipped to holes between `va_range`s and other HMM blocks, and an
   `mmu_interval_notifier_insert` over exactly that interval (`uvm_hmm_notifier_ops`).
4. **Service** (`uvm_hmm_va_block_service_locked`, `:3050-3203`): with device-private memory (`gpu->parent->devmem`) the
   pages are migrated to vidmem (`migrate_vma_*`). Making them CPU-resident goes through `hmm_make_resident_cpu`
   (`:2479-2541`): `hmm_range_fault` with `HMM_PFN_REQ_FAULT` (`| HMM_PFN_REQ_WRITE` for a write fault or a writable
   VMA), the VA block lock dropped around it, `mmu_interval_read_begin` before and the block's `changed` counter after
   (retry on `-EBUSY` or a change); `VM_IO | VM_PFNMAP` VMAs go through `uvm_populate_pageable_vma` instead.
5. **Invalidation** (`hmm_invalidate`, `:416-517`): ignores `MMU_NOTIFY_SOFT_DIRTY`/`RELEASE`; returns false when
   `!mmu_notifier_range_blockable` (only the OOM reaper); otherwise takes the VA block lock, bumps `changed`,
   `mmu_interval_set_seq`, unmaps every GPU mapping of the clipped region and waits for it, `munmap` bookkeeping on
   `UNMAP`/`CLEAR`, and drops the stale `struct page` pointers. Linux handles the CPU side.

### 11.2 What nvidia_rs has [CODE]

- H0 (`kernel/ga10x_faults.rs`) fetches replayable faults on AD10x and hands each to `FaultPageMapper::map_fault_page`;
  `uvm_node.rs::ManagedFaultMapper` maps only managed ranges (pages nvidia_rs allocated) into its GPU page trees
  (`PAGE_TREES`) and answers `FaultMapResult::Cancel` for any other address.
- The worker (`nv_rs_uvm_fault_work_fn`, `uvm_node.c`) is a kworker that **trylocks the RM API node lock and then
  `nv_rs_uvm_lock`** and does fetch, map and replay under both. The mmap path takes the same locks with `mmap_lock`
  held (mmap_lock → UVM lock).
- H0 is off by default (`ga10x_replayable_faults=0`); without a registered fault buffer no GPU fault reaches nvidia_rs
  at all.
- H2: the VA-space file holds the creating mm (`mmgrab`), the mm file a user reference (`mmget`); there is no
  retain/release for other users of the mm yet.

### 11.3 The rule that shapes H3

`hmm_range_fault` takes `mmap_lock` and may sleep; the invalidate callback runs with the mm's locks held and needs ours.
So **no `mmap_lock` while holding `nv_rs_uvm_lock` or the RM API node lock**: a pageable fault is found under our
locks, serviced with our locks dropped (mm retained, `mmap_lock` read, `hmm_range_fault`), and mapped after retaking
them, guarded by the interval notifier's sequence number. This is stock's order (11.1 step 2), split in two because
our fetch needs our locks.

### 11.4 Steps (each one PR on top of the last, gate per push)

| Step | Content |
|---|---|
| **H3a** | Kernel facilities, no caller yet: `hmm_adapter.c` (one facility: HMM) with `mmu_interval_notifier_insert/remove` whose invalidate calls into Rust, one-region `hmm_range_fault` (`HMM_PFN_REQ_FAULT`/`WRITE`, `mmu_interval_read_begin`/`retry`), `dma_map_page` for the GPU, `__mmu_notifier_register` at `UVM_INITIALIZE` once pageable access is on (`uvm_va_space_mm_register`). The mm's retainer count with the wait in `mm_shutdown` (`uvm_va_space_mm_retain`/`release`, the part H2 left out). |
| **H3b** | Fault split: `ManagedFaultMapper` answers a new `FaultMapResult::Defer` for an address outside every range of a VA space whose mm is alive; the batch replays only after the deferred faults are serviced. A deferred pass with our locks dropped: retain the mm, `mmap_lock` read, `find_vma` (none or `!uvm_hmm_vma_is_valid` → cancel, as stock), HMM block (2 MiB, clipped to managed/external ranges, notifier inserted), `hmm_range_fault`; then our locks, sequence check (retry on change), PTEs for the system pages in the VA space's GPU page tree, TLB invalidate, replay. |
| **H3c** | Invalidation and teardown: the notifier unmaps the block's GPU PTEs (TLB invalidate), unmaps the DMA addresses and bumps the sequence; `mm_shutdown` and VA-space destroy remove every notifier (with our locks dropped: `mmu_interval_notifier_remove` waits for a running invalidate) and flush the fault buffer (the H2 item). |
| **H3d** | Switch on: `HMM_SUPPORT.pageable_faults`, per-VA-space `pageable.cdmm_enabled` (`uvm_va_space.c:845-850`), `UVM_PAGEABLE_MEM_ACCESS` = 1 only on a GPU whose replayable fault buffer is registered (H0), else 0 as today. |
| **H3e** | Tests: core unit tests for the block table and sequence handling; then a trial with a CUDA kernel on `malloc()` memory (nvdiag), against stock 615. |

### 11.5 Deliberate deviation until H4

Stock migrates the pages to vidmem on a GPU fault (device-private pages, `migrate_vma_*`). H3 maps the system pages
into the GPU page table where they are (CPU residency, remote GPU mapping), which stock also does when its policy keeps
pages on the CPU. Migration is H4. Until then a CUDA kernel on `malloc()` memory works but reads system memory over
PCIe.

### 11.6 H3a (code, no caller yet)

- `kernel-open/nvidia/hmm_adapter.c`/`.h` (new; facility: HMM): `nv_rs_hmm_register_mm` (`__mmu_notifier_register(NULL,
  mm)` under the mmap_lock for write), `nv_rs_hmm_notifier_insert`/`_remove` (`mmu_interval_notifier`, cookie for H3c),
  `nv_rs_hmm_vma_check` (`uvm_hmm_vma_is_valid`), `nv_rs_hmm_range_fault` (`mmu_interval_read_begin` + `hmm_range_fault`,
  `HMM_PFN_REQ_FAULT` and `WRITE` on request, no device-private owner until H4), `nv_rs_hmm_read_retry`, `nv_rs_hmm_lock`,
  `nv_rs_hmm_dma_map`/`_unmap` (no page reference: valid until the invalidation). The invalidate callback ignores
  soft-dirty/release, refuses non-blockable ranges and advances the sequence under `nv_rs_hmm_mutex`; unmapping GPU
  PTEs is H3c. Without `CONFIG_HMM_MIRROR` and `CONFIG_MMU_NOTIFIER` every entry point answers `-EOPNOTSUPP`.
- `uvm_node.c`: the mm's retainers (`nv_rs_uvm_mm_retain`/`_release`, `mm_alive` set by the bind, cleared at the mm
  file's shutdown, the release waits for the last retainer before `mmdrop`/`mmput`), `nv_rs_uvm_vma_is_managed`, and
  after `UVM_INITIALIZE`, with no lock held, `nv_rs_hmm_register_mm` when the VA space has pageable access
  (`nv_rs_uvm_file_pageable_access`, false until H3d); a failed registration leaves the VA space out of the
  pageable-fault service.

## 12. H3 on master's AD10x fault path (re-plan 2026-12-22)

The steps in §11.4 were written for the old H0 (`kernel/ga10x_faults.rs` handing faults to `ManagedFaultMapper`).
master replaced that with `uvm_r620` on `nv_rs_core::uvm::r620_service` (#2071, #2140), which services
**cancel-only** (`uvm_r620_faults=2`; mode 3 is "not implemented", no `ServiceIo::service_fault` in the kernel) and
pushes replays, cancels and invalidates on the UVM kernel channel (`uvm_kchan`). H3 therefore brings its own mode 3,
for pageable addresses only (managed ranges stay eagerly mapped, as today):

| Step | Content |
|---|---|
| **H3a** | as §11.4 (done, `hmm_adapter.c`, mm retainers). |
| **H3b-1** | Model: `Serviced::Deferred` in `r620_service` (done): neither mapped nor cancelled, replayed with the batch, the pass ends after it (`Pass::deferred`); the non-replayable servicer treats it as `NotManaged`. **Deviation:** stock services the page inside the pass under `mmap_lock`; here the GPU faults once more after the driver resolved it. |
| **H3b-2** | Kernel: `ServiceIo::service_fault` in `uvm_r620.rs` finds the faulting tree by PDB (`PAGE_TREES`), its owner's VA space; an address outside every managed and external range of a VA space with pageable access and a registered notifier is looked up in a per-GPU HMM page table: resolved and mapped -> `Mapped`, failed -> `NotManaged` (cancel), else queued -> `Deferred`. `uvm_r620_faults=3` turns `ServiceState::servicing` on. |
| **H3b-3** | The poll worker, after a pass with `Pass::deferred` and with the RM API and UVM locks dropped: per queued page retain the mm (`nv_rs_uvm_mm_retain`), `mmap_read_lock`, VMA check (`uvm_hmm_vma_is_valid`), block notifier, `hmm_range_fault`, `dma_map_page`; then the locks, the notifier sequence check, the sysmem PTE in the VA space's tree (`ga10x_kind`), the TLB invalidate (MEM_OP push on `uvm_kchan`), the page marked resolved; then the next pass. |
| **H3c** | Invalidation as §11.4, with the TLB invalidate issued without the RM API lock (the VF invalidate register under one host spinlock, as the old H3c did on the card), since the notifier can run while a thread holds that lock. |
| **H3d** | Switch on (`HMM_SUPPORT.pageable_faults` while `uvm_r620_faults=3` has the buffer registered), as §11.4. |
| **H4** | Migration on top: device-private pages and the CE copy on `uvm_kchan` instead of the old own CE channel. |

### 12.1 Status (2026-12-23)

H3a, H3b-1..3, H3c and H3d are on `review/uvm-hmm-h3`, gate-green. To try it on a GA10x/AD10x GPU: load with
`uvm_kchan=1 uvm_r620_faults=3` on a 6xx driver profile and a kernel with `CONFIG_HMM_MIRROR`, `CONFIG_DEVICE_PRIVATE`
and MMU notifiers. `UVM_PAGEABLE_MEM_ACCESS` then reports 1 (CUDA attribute 88), and a kernel on `malloc()` memory
faults, is deferred, resolved by the fault worker and replayed. Pages stay in system memory (H4: migration).

## 13. H4 on master's fault path: migration to video memory (plan, 2026-12-23)

H3 maps a pageable page where the CPU has it (§11.5). H4 adds what stock 615 does when its residency policy puts the
page on the faulting GPU: a device-private page in that GPU's video memory, `migrate_vma_*`, the copy, and the way
back on a CPU fault. What stock does is unchanged from the first plan (§12 of `review/uvm-hmm-h4`, 2026-12-14, [S]
OGKM 615.71.09 `kernel-open/nvidia-uvm/`: `uvm_devmem.c`, `uvm_hmm.c:2121-3200`, `uvm_va_block.c:11283-11485`); that
section is carried over below where a step needs it.

### 13.1 The first H4 and what it showed

`review/uvm-hmm-h4` (`64cdadf9`, H4a-H4e, gate-green on 2026-12-14) was built on the old H0 (`ga10x_faults.rs`) and
copied on a channel of its own (`hmm-ce`: `gpu/ce_copy.rs` for the CE methods, a second `ga10x_kchan` binding). On the
card [HW, 2026-12-14, PR evidence run 2, `wip-stuff2` `83b9dfe2`, nvdiag 26 with `uvm_hmm_migration=1`] that channel
never came up: its build failed in step d with status 0x63, retried 47550 times; `hmm_check` then answered 700
everywhere and `hmm_migrate_check` timed out. No oops, taint unchanged. Migration itself was never reached on the card.

### 13.2 What changes on master

- **Fault entry:** H3's deferred worker (`uvm_r620` mode 3, `nv_rs_uvm_hmm_pass`) instead of `ga10x_faults.rs`.
- **The copy:** master's UVM kernel channel (`uvm_kchan`, built as stock builds a CE channel, one push at a time through
  `uvm_kchan::push_wait`) and `nv_rs_core::gpu::uvm_push::Push::memcopy`, which already encodes stock's
  `uvm_hal_*_ce_memcopy` with physical `Address`es in either aperture. The first H4's `ce_copy.rs`, its own CE channel
  and that channel's binding are dropped. H4 is the first caller of `memcopy` in the kernel side, so its first card run
  is also the first CE copy on `uvm_kchan` (until now it only carries replays, cancels and invalidates).
- **Lock order (the first plan's open point):** `push_wait` runs under the RM API node lock, which is taken before
  `mmap_lock` elsewhere, while the copy runs with `mmap_lock` held and the source pages locked by `migrate_vma_setup`.
  As H3b-3's map step: `nv_rs_rmapi_node_trylock` there; on contention the migration is abandoned
  (`migrate_vma_finalize` with nothing committed, the chunks freed) and the page stays queued for the next pass.

### 13.3 Steps (each its own PR on the one before, gate per push; nothing migrates before H4e)

| Step | Content | From the first H4 |
|---|---|---|
| **H4a** | Device-private pagemap per GPU, sized to its allocatable video memory (`request_free_mem_region`, `memremap_pages`, owner shared with the notifier filter), kept for reuse at GPU removal, freed at unload; ops inert (`page_free` warns, `migrate_to_ram` SIGBUS). No caller. | `6b612dd7` as is |
| **H4b** | Video memory for device pages (2 MiB roots under `INTERNAL_CLIENT_HMM_VRAM` through `kernel_vram_alloc`, the allocation the modeset scanout path uses too; pages handed out from them in `hmm_adapter.c`, returned through `page_free`), and the copy: `nv_rs_uvm_hmm_copy` / `_zero`, one `push_wait` with `memcopy(Physical(..), Physical(..), PAGE_SIZE)` or `memset_8`. Ampere, Ada and Turing: `Push::new` takes the channel's CE class, so `uvm_push` encodes Turing's CE methods with no PLC bit (`TURING_DMA_COPY_A`, `ce::plc_mode` 0; `uvm_maxwell_ce_plc_mode` in 580.178.04; `TURING_MEMCOPY` / `TURING_MEMSET` vectors) and Ampere's/Ada's with DISABLE_PLC. No caller. | `87765cd4`; copy new |
| **H4c** | GPU fault -> migrate in the deferred worker: residency = the faulting GPU unless `uvm_hmm_must_use_sysmem` (stock default without policy ioctls), pre-allocate, `migrate_vma_setup` (`SELECT_SYSTEM | DEVICE_PRIVATE`, owner), DMA-map the source, copy, `migrate_vma_pages`, the video PTE in the tree, `migrate_vma_finalize`; nothing isolated -> H3's system mapping. The notifier skips its own `MMU_NOTIFY_MIGRATE`. | `c0118ea0`, `2782f6e5`, `c68fc1d5` |
| **H4d** | CPU fault on a device page (`migrate_to_ram`): system page, copy back, the GPU PTE retired through the block the device page names (cleared and TLB-invalidated, or the device page held), finalize; the RM API lock only tried (busy: `VM_FAULT_NOPAGE`, stock's `NV_ERR_BUSY_RETRY`). Also H4c's abort path: a migration that set its destination but does not reach `migrate_vma_pages` gives it back first (`nv_rs_hmm_migrate_drop_dst`), else finalize would install the uncopied device page. | `2c153a4e` |
| **H4e** | Eviction at the VA space's end (`uvm_hmm_unregister_gpu`): its GPU PTEs retired first, then every device page one of its blocks names back to system memory (`migrate_device_range`, the copy, a zeroed page if it fails, as stock), bounded retries (a page whose address a GPU may still translate is skipped: left in video memory, logged; stock divergence SD-114), emptied roots back to the RM allocator; the ranges put back at module unload. The same eviction at GA10x end, at GPU removal and before a suspend's teardown, under the RM API node lock while the GPU can still copy (`nv_rs_uvm_hmm_gpu_evict`); the GPU's range is then retired, so no copy, mapping or root allocation reaches a GPU bound later at the same gpu_id, and a page left on it is zeroed at its next CPU access. A copy submitted but not confirmed keeps its system page, and a copy into video memory its destination's video memory too, until the GPU's DMA is confirmed stopped (recorded under the RM API node lock, before teardown can confirm the stop). The GPU stays reachable for those copies and TLB invalidates while its teardown evicts (`ga10x::get_hmm`), and the driver's own migrations still advance the notifier sequence, so another GPU's block retries a fault result taken before the page moved. The switch: module parameter `uvm_hmm_migration` (default off until the card comparison holds). | `ce2e0e7c` |

### 13.4 Evidence for the H4 PRs

- [O] Stock 615 on the same card: nvdiag 26 (`hmm_check`, `hmm_migrate_check` on `malloc()` memory, GPU first touch),
  with where the pages end up (`/proc/<pid>/numa_maps` or the migration counters) and the timing, for the comparison.
  **Still to run.**
- [HW] RTX 4090 (AD102), stock 615.71.09 userspace, nvidia_rs with `uvm_kchan=1 uvm_r620_faults=3` (2026-12-23):
  `wip/hmm_migrate_check.py` with `uvm_hmm_migration=1` (`evidence/hmm-migrate-check-ad102-nvidia_rs-h4-migration-on.txt`:
  16 MiB of GPU-written pages take 16 MiB of video memory, the CPU read-back takes 4145 faults that migrate them back,
  eight rounds of CPU and GPU writes keep both, munmap and a process that ends with device pages leave the GPU working,
  RESULT PASS) and with `uvm_hmm_migration=0` (`evidence/hmm-migrate-check-ad102-nvidia_rs-h3-migration-off.txt`: the
  same checks pass, no video memory, no CPU faults). The check lines are identical; only the INFO lines differ. No Xid,
  no oops in either run. `wip/nvrs-hmm.py` (small, 64 MiB, zapped private mapping, shared mapping) passes in both.
- Before H4b's first card run: one `memcopy` push on `uvm_kchan` alone (a test hook, sys -> vid -> sys and compare),
  one GPU, health-checked, since it is the channel's first copy.
- [HW, to run] CMP 50HX (TU102, 64 MiB BAR1, 580.178.04 GSP-RM): `uvm_kchan=1 uvm_r620_faults=3 uvm_hmm_migration=1`,
  `hmm_migrate_check` with video memory used about 16 MiB for 16 MiB of GPU-written pages and the CPU faults migrating
  them back, as the AD102 run; the same with `uvm_hmm_migration=0` for no video memory. This is also the first CE
  `memcopy` push on `uvm_kchan` on Turing (its CE class `TURING_DMA_COPY_A` has no PLC bit).

## 14. H4, second part: `UVM_MIGRATE` on pageable memory (plan, 2026-12-24)

§6 gives H4 three parts: device-private pages, `migrate_vma_*`, and `UVM_MIGRATE` on HMM ranges. §13 (#2537) did the
first two for a GPU fault. This section covers the third: `cudaMemPrefetchAsync` on `malloc()` memory, which libcuda
sends as `UVM_MIGRATE` over a range that no UVM VA range covers. Today `VaSpace::migrate` refuses such a range with
`NV_ERR_INVALID_ADDRESS` (it accepts only `is_managed_range`). Stock 615 accepts it and migrates. That is a parity gap
even with `uvm_hmm_migration=0`.

### 14.1 What stock does ([S] OGKM 615.71.09 `kernel-open/nvidia-uvm/`)

- **Range type.** `uvm_api_migrate` (`uvm_migrate.c:839-1066`) takes the mm (`uvm_va_space_mm_or_current_retain_lock`)
  before the VA space lock and asks `uvm_api_range_type_check` (`uvm_policy.c:60-104`). A range that overlaps no VA
  range is `UVM_API_RANGE_TYPE_CDMM` when `pageable.access_enabled`, an mm, `uvm_is_valid_vma_range` (VMAs cover it
  without a hole, `uvm_policy.c:40-58`) and `pageable.cdmm_enabled` all hold. `cdmm_enabled` is set at VA-space
  creation (`uvm_va_space.c:318`) and at the first GPU's registration becomes `!gpu->mem_info.numa.enabled`
  (`uvm_va_space.c:845`): true for every discrete GPU nvidia_rs drives. Otherwise `INVALID`. ATS (`NUMA`) is not
  reached on x86 without ATS.
- **Destination.** For `CDMM` with a GPU destination and `!pageable.migrations_enabled`, the destination becomes the
  CPU (`uvm_migrate.c:992-995`). `migrations_enabled` is on with pageable access unless `uvm_disable_sam_migration` or
  `UVM_INIT_FLAGS_DISABLE_PAGEABLE_MIGRATIONS` (`uvm_va_space.c:205-217`). The other checks (`INVALID_DEVICE` without a
  GPU VA space, `OUT_OF_RANGE`, semaphore checks) come before the type check and are the managed path's.
- **Walk.** `uvm_migrate` with `first_managed_range == NULL` does one pass (`uvm_migrate.c:649-652`).
  `uvm_hmm_migrate_ranges` (`uvm_hmm.c:3464-3510`) creates or finds the HMM block of each address
  (`hmm_va_block_find_create`, a block per 2 MiB, clipped to the VMA) and calls `hmm_migrate_range` ->
  `uvm_va_block_migrate_locked` (`uvm_migrate.c:199-275`) -> `uvm_hmm_va_block_migrate_locked`
  (`uvm_hmm.c:3319-3462`):
  - GPU destination and `uvm_hmm_must_use_sysmem` -> `hmm_make_resident_cpu`.
  - GPU destination: pre-allocate the GPU pages, `migrate_vma_setup` (`SELECT_SYSTEM | DEVICE_PRIVATE |
    DEVICE_COHERENT`), copy, `migrate_vma_pages`, finalize; a page that is already this GPU's device page is only
    mapped (`same_devmem`).
  - CPU destination: `migrate_vma_setup` with `SELECT_DEVICE_PRIVATE | DEVICE_COHERENT` moves device pages back
    (copy); pages that are not resident anywhere are faulted in by `hmm_make_resident_cpu` (`hmm_range_fault` with
    `HMM_PFN_REQ_FAULT`, `| REQ_WRITE` on a `VM_WRITE` VMA, `uvm_hmm.c:2479-2549`).
  - `migrate_vma_setup` failing (file-backed, `VM_SPECIAL`) -> `hmm_make_resident_cpu`.
  - Mode `MAKE_RESIDENT_AND_MAP` (a GPU destination always, the CPU unless `SKIP_CPU_MAP`): the destination maps the
    pages (`block_migrate_add_mappings`, `uvm_migrate.c:150-196`).
- **Semaphore.** HMM migration is synchronous (`uvm_hmm.c:3316-3318`); the semaphore is released after it, from the
  tracker (`uvm_migrate.c:1024-1031`).

### 14.2 How it fits nvidia_rs

The UVM ioctl runs in Rust under the RM API node lock and `nv_rs_uvm_lock` (`nv_rs_uvm_ioctl`). The HMM work needs the
mm's `mmap_lock`, page locks and, for a device page, `migrate_to_ram`, which only tries the RM API lock (H4d). So the
ioctl classifies and validates as stock, records the request, and the C side runs it after both locks go, as
`nv_rs_uvm_file_tools_copy` does for the tools copies. The semaphore is released after the work, under the locks again,
and the status of the work is the ioctl's.

### 14.3 Steps

| Step | Content |
|---|---|
| **H4f-1** | `UVM_MIGRATE` on a range no VA range covers, with pageable access and the VA space's mm: stock's checks under the locks (`VaSpace::migrate`), then, after them (`nv_rs_uvm_hmm_migrate_api`), the mm retained, the VMA half of the type check (`uvm_is_valid_vma_range`, `NV_ERR_INVALID_ADDRESS`) and the destination: the CPU unless the GPU is asked and `uvm_hmm_migration` (nvidia_rs's switch for `migrations_enabled`, default off) is on. CPU destination: each VMA populated as `uvm_populate_pageable_vma` does it (`handle_mm_fault` twice, then `get_user_pages_remote`, write access on a `VM_WRITE` VMA, a `VM_IO`/`VM_PFNMAP` one for write without GUP, `uvm_populate_pageable.c:92-157`): a device page comes back through `migrate_to_ram` (H4d), an absent page is faulted in. The semaphore after it. A GPU destination with migration on returns `NV_OK` without moving the pages, which move at their first GPU fault (stock divergence SD-172, with the other differences of the post-lock step). |
| **H4f-2** | GPU destination: per page the H4c migration (`nv_rs_uvm_hmm_migrate`) without a fault to answer: pre-allocate, `migrate_vma_setup`, copy, the video PTE written (`MAKE_RESIDENT_AND_MAP`), finalize; `uvm_hmm_must_use_sysmem` and a failed setup -> the CPU path of H4f-1 for that page; a busy lock retried in process context after dropping `mmap_lock`. |
| **H4f-3** | The other range ioctls on `Cdmm` (`SET_PREFERRED_LOCATION`, `SET_ACCESSED_BY`, read duplication, `UVM_MIGRATE_RANGE_GROUP` does not apply): stock's HMM policy (`uvm_hmm_set_preferred_location`, ...), REA first. |

### 14.4 Evidence still to take

- [O] Stock 615 on the RTX 4090: `cudaMemPrefetchAsync` on `malloc()` memory to the GPU and back to the CPU, the
  `UVM_MIGRATE` parameters and status libcuda sends (`capture_process_scenario`), and where the pages end up.

### H2 follow-up: open-module environment from the negotiated RM major

H2 treats a UVM file as open-module when a 6xx driver profile is active. A process that negotiated RM
major >= 610 latches `INIT_FLAGS_MASK_R610` (stock 610+ ships the open nvidia-uvm with HMM) while no 6xx
profile may be active — the Turing case with stock 610.43.03 userspace on the 580 GSP-RM. `environment(file)`
now also takes the open-module flag from [`KernelFile::open_module`]: such files see `mm_enabled` under the same
kernel switches, while files without a negotiated major keep the 580.178.04 proprietary behaviour.
