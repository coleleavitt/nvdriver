# PCIe transfer evidence

Run `python3 tools/perf_bench.py --transfer-evidence > transfer.json` on an authorized, isolated test GPU. Add `--queued-transfers` to measure queued copies too. The top-level bandwidth fields retain synchronized **batch** wall-time measurements. `transfer_evidence` adds separately timed, per-copy synchronized samples for the three non-queued phases. These include API submission and synchronization overhead and must not be compared directly to batch results. Both builds must use the same benchmark revision, initialized buffers, sizes, warmups, GPU, configuration and workload. Buffer initialization, pattern changes and full checks of each phase's final output occur outside timed regions. A failed transfer check fails the benchmark. A later successful copy can mask an earlier failure.

When `tools/pcie_link_profile.py` is available, collect its schema-2 read-only link samples concurrently on the same host and boot, including the actual CUDA PCI BDF. The benchmark records the context's PCI identity when libcuda supports the query; unknown identity is not treated as matched. Sample sufficiently frequently and collect idle and loaded intervals. The ephemeral boot hash correlates clock domains; review/remove identifying metadata before public sharing. It is not proof of authenticity.

After both captures are complete:

```sh
python3 tools/correlate_pcie_evidence.py transfer.json link-profile.json
```

The tool reports overlapping, fully contained and complete path observations for each host transfer direction. No contained observations means no defensible loaded link estimate. PCIe encoding ceilings are upper bounds, not effective DMA bandwidth. Neither allocation wall time nor synchronized transfer wall time isolates DMA mapping or copy engine hardware costs. D2D is intentionally not attributed to the PCIe link. Compare stock and candidate runs using matched captures and report uncertainty; never infer that a link, mapping or engine causes the deficit solely from these numbers.

## Transfer-size sweep

On an authorized dedicated GPU, run `python3 tools/pcie_size_sweep.py --device 0 --output sweep.json`. The device ordinal is explicit and the actual CUDA PCI BDF and boot clock domain are checked across captures. Defaults are 4 KiB, 64 KiB, 1 MiB, 16 MiB and 256 MiB, four repetitions with alternating ascending/descending order. Each size uses the existing verified transfer phases and reports payload GB/s, not doubled D2D memory traffic. The JSONL journal preserves completed captures if a later phase fails. Compare the same sizes and benchmark revision under both drivers; retain failed runs separately. The sweep separates small-transfer overhead from sustained throughput descriptively; it is not a hardware-engine timer or proof of the cause of the GP102 deficit.

Sizes must be positive word-aligned integers representable in both native `size_t` and Python host buffer lengths; this does not guarantee available device/host memory. The final JSON is published atomically without replacing another result. If interrupted, retain the `.partial.jsonl` journal and any orphan `.pcie-summary-*` temporary file as incomplete evidence, and use a new output name for a new run. Do not combine interrupted and complete captures as if they were one matched run.

Final output names may not end in `.partial.jsonl` or begin with `.pcie-summary-`; those namespaces are reserved for journals and staging. A cleanup warning after publication means the final JSON was committed, not that the capture failed. Preserve the orphan temporary file until its identity is checked.

Capture runs also retain a persistent `.pcie-reservation-*` lock file for each output name. Do not remove or replace that inode as part of recovery. The journal and final publication are checked against the original directory and reservation, and a competing capture cannot reclaim the same name while the writer holds its lock. An operator must preserve incomplete evidence and use a new output name rather than remove live journals.

The Linux publisher links the still-open, synced staging inode, verifies the reservation again after linking, and removes only its own rejected link. An uncertain final directory sync or failed rollback is reported separately from successful publication or a clean abort; inspect and preserve the existing result rather than retrying under its name. Run captures in an operator-controlled output directory: these checks protect cooperating captures and detect observed rebinding, not malicious concurrent mutation by an actor with the same filesystem privileges.
