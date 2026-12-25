# Tesla P40 and P4: the clock controls in stock's 2x domains

Date: 2026-12-22, Tesla P4 added 2026-12-25. Stock 580.178.04. Boards: Tesla P40 (GP102, `10de:1b38`), VBIOS
`86.02.23.00.01`, and Tesla P4 (GP104, `10de:1bb3`), VBIOS `86.04.8C.00.10`.

Tags: `[O]` stock reply observed on a board. `[D]` bytes of the board's VBIOS image, decoded offline. `[I]` inferred.
`[E]` stock 580.178.04 run offline with the board's VBIOS (see "Tesla P4"). `[R]` a function of stock 580.178.04, read.
No hardware ran for this report.

## Sources

| Key | Capture | By |
|---|---|---|
| A | PR #1834, comment 7845282874: P40, `nvidia-smi -q -d CLOCK`, ioctl buffers at P8 and at P0 | greg-a-atkinson |
| B | PR #1834, comment 7809181639: P40, `0x20809001` types 0 and 1 (sent by a preload library), `0x20809064`, `0x20809019` | greg-a-atkinson |
| C | PR #1834, comment 7853776902: Tesla P4 (GP104, `10de:1bb3`), complete buffers | forkymcforkface |
| D | Issue #631, comment 7455051005: P40, `0x2080a026` for virtual P-state `0x400`, decoded values | greg-a-atkinson |

A and C are the word lists in `tests/oracles/gp102-p40-clock-tables.txt` and `tests/oracles/gp104-p4-clock-tables.txt`.
A's `0x2080a0a4` stops at byte 65536 of 67396. C does not state its VBIOS version; the P4 image compared here is
`86.04.8C.00.10`.

## Why the controls change together

NVML reads the row order of `0x20809019` and uses it to find a domain's entry in `0x2080a0a7`, `0x2080a0a8`, `0x2080a0a4` and
`0x2080a0a6` `[I]`. `0x20809064` gives the domain and the percentage for a public clock `[O]`. A 2x domain in one reply and 1x rows
in another give "Not Found" or a wrong clock. This was seen on a GTX 1060 with an earlier head of #1834, which changed
`0x20809064` but not `0x20809019` (comment 7839773981) `[O]`.

## Where each value comes from

| Control | Value | Source | Tag |
|---|---|---|---|
| `0x20809064` | GRAPHICS `0x1000` 50 %, MEMORY `0x10` 100 %, VIDEO `0x8000` 50 % | constant | `[O]` A, B |
| `0x20809001` | ALL `0x002dd030`, PROGRAMMABLE_ONLY `0x0029d010` | constant | `[O]` B; equal to `0x20809019` +0x10 / +0x14 in A and B |
| `0x20809004` | actualFreq and targetFreq of GPC2CLK and SYS2CLK are twice the live clock: 1088000 idle, 3062000 / 2759000 under load | live registers, as before | `[O]` A for the factor |
| | resultFreq repeats the same frequency. This is not what stock answers, see "Known differences" | live registers, as before | `[O]` A |
| `0x20809019` | masks, rows, row order | constant | `[O]` A, B |
| | row +0x1c: first and last clock programming entry (the name is `[I]`) | Clock Domains table, entry bytes 1 and 2 | `[D]` equal to `[O]` A |
| | rows NVDCLK and PWRCLK +0x10: 600 and 540 MHz | Clock Domains table, entry bytes 3 and 4 | `[D]` equal to `[O]` A |
| | 0x38: mask of active GPCs, 0x3f on the P40 and 0x0f on the P4 | registers `0x22430` and `0x21c1c`, read at first open | `[R]` `_nv020497rm`, `_nv018499rm`; equal to `[O]` A, B, C |
| | row +0x18 in seven rows: mask of voltage rails, 1 on the P40 and 3 on the P4 | voltage rail table: min(entry count, header byte 4 + 1) rails; header byte 4 is 0 or 1 | `[R]` `_nv012596rm`, `_nv000915rm`, `_nv060958rm`; equal to `[O]` A, B, C |
| | the other header and row words | constant | `[O]` A, B |
| `0x2080a060` | `27 101 10e00 4 29d010 0 1010` | constant; `29d010` is the programmable mask | `[O]` A |
| `0x2080a0a7` | minimum, maximum, nominal per domain in P8 and P0 | P-state table 5.0 | `[D]` equal to `[O]` A |
| `0x2080a0a8` | the same; the second value of each pair is 0 for a fixed clock | P-state table 5.0 | `[D]` equal to `[O]` A |
| `0x2080a0a4` | MHz per domain for four virtual P-states | Virtual P-state table 2.0 | `[D]` equal to `[O]` A |
| | words 0x38 and 0x3c: header bytes 9, 10 and 8, 6, 7, 11 | table header | values `[O]`, byte order `[I]` |
| | bytes 65536 to 67395 | zero, as for the other boards. Not in the capture | `[I]` |
| `0x2080a0a6` | two values per domain; word 0 is 0xff when the request sets 0x24 to 1 | Virtual P-state table 2.0 | `[D]` equal to `[O]` A |
| `0x2080a026` | GPC2CLK is twice the GPCCLK value already returned; `0x400` gives 3062000 and MCLK 3615000 | Virtual P-state table 2.0 | `[O]` D for `0x400`; `[I]` for the other virtual P-states |
| `0x2080a097` | GPU utilization in domain `0x1000`; second and third word of a domain 40, 20 (`0x1000`) and 58, 29 (`0x10`); tail 167000, 0 | live utilization, else constant | `[O]` on a Tesla P100 and a GTX 1080 Ti; `[I]` for the P40 and P4: no capture of them has this control |

## Tesla P4

The same rules give all of capture C: `0x20809064`, `0x20809019`, `0x2080a060`, `0x2080a0a4`, `a0a6`, `a0a7` and `a0a8`,
and actualFreq and targetFreq of `0x20809004` for GPC2CLK and SYS2CLK.

C has no `0x20809001` and no `0x2080a026`. Stock ran offline for them, with the P4's VBIOS and PCI identity. No register
trace of a P4 with stock exists, so all other registers were those of a P40 trace.

| Request | Reply | Tag |
|---|---|---|
| `0x20809001` type 0, type 1 | `0x002dd030`, `0x0029d010`: as on the P40, and equal to `0x20809019` +0x10 / +0x14 in C | `[E]` |
| `0x2080a026` vP-state `0x400` | entry 3, GPC2CLK 2227000, MCLK 3003000 kHz | `[E]` |
| `0x2080a026` vP-state `0x800` | entry 2, GPC2CLK 1771000, MCLK 3003000 kHz | `[E]` |
| `0x2080a026` vP-state `0x200` | entry 0, GPC2CLK 1771000, MCLK 3003000 kHz | `[E]` |

The method was checked on the P40 with its own trace and VBIOS: `0x20809001`, `0x20809019`, `0x2080a060`, `a0a4`, `a0a6`,
`a0a7` and `0x2080a026` vP-state `0x400` came out as in A, B and D. The run gives two things that a board does not:

- `0x2080a0a8`, on both boards: the second value of some pairs is 0 or another clock. It follows the state of the PMU,
  which did not run. The captures are used.
- `0x20809019` 0x38 on the P4: 0x3f, the six GPCs of the P40 trace. The capture has 0x0f, the four GPCs of a P4.

## Conditions

The replies change only when the board is `10de:1b38` on GP102 or `10de:1bb3` on GP104, the four tables have the layout
described here, every VBIOS read succeeded, registers `0x22430` and `0x21c1c` gave a mask with at least one GPC and no
fault word, the existing VBIOS clock decode has a result, the factory overclock table (BIT 'P' +0x98) is absent or all
its entries are unused (as in the P40 and P4 images), and the clocks that `0x2080a026` uses agree with the virtual
P-state rows. Otherwise all ten controls keep their present replies. `0x2080a097` changes with them, because NVML asks
it for the domain that `0x20809064` names.

## Known differences from stock

nvdriver already has these differences on other boards. This change does not add them and does not remove them.

- `0x20809004` resultFreq (entry +0x14). At P8 stock gives GPC2CLK 25777 and SYS2CLK 1088437 kHz, and at P0 3066181 and
  2756667 kHz `[O]` A. actualFreq and targetFreq are round numbers in the same replies. nvdriver writes targetFreq there.
  The stock source of the word is not known. It does not change the clocks that `nvidia-smi` prints on a P40:
  `libnvidia-ml.so.580.178.04` uses `targetFreq * percentage` when the architecture is Pascal or later
  (`0x10fc87..0x10fce9`), and `targetFreq * resultFreq / actualFreq` only before Pascal (`0x10fd93..0x10fde7`) `[D]`. The
  captures agree `[O]`: the first rule gives 544 / 544 / 1531 / 1379 MHz for the P40's graphics and video clocks, as
  printed, and the second gives 12 / 544 / 1533 / 1378. A P4 answered resultFreq 0 and printed 455 MHz. NVML also compares
  actualFreq with resultFreq for a throttle reason (`0xdf74f`), and that path is also only before Pascal (`0xe040b`).
- `0x20809004` flags and source for MCLK: stock has 1 and 0x12 at P8, 1 and 1 at P0 `[O]` A. nvdriver returns 5 and 0x0b.

## Not established

- `nvidia-smi` output on a P40 or P4 with this change, and the "Clocks" samples section (`0x20809040`, which nvdriver
  does not implement).
- The meaning of `0x2080a060` words 0x04, 0x0c and 0x18.
- `0x20809004` for XBAR2CLK (`0x4000`) and HUB2CLK (`0x10000`): nvdriver returns 0. Stock was not captured.
