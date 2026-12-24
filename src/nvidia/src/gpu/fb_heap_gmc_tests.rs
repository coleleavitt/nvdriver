use super::*;

fn region(base: u64, limit: u64, reserved: u64, performance: u32) -> FbRegion {
    FbRegion {
        base,
        limit,
        reserved,
        performance,
        tag: 0,
        support_compressed: true,
        support_iso: true,
        protected: false,
    }
}

/// The RTX 4090's user register access map as stock 615 reserves it [O] (FB_STATS_GET `ACCESS_MAP` 524288).
const ACCESS_MAP: u64 = 0x8_0000;

fn total(regions: &[FbRegion], access_map: u64) -> Option<u64> {
    PmaRegions::of(regions).map(|p| p.total(access_map, 0, 0))
}

#[test]
fn rtx4090_reserved_heap_parts() {
    // the RTX 4090's heap region as GSP-RM 615 reported it in trial 615-8
    let usable = 0x5_f243_0000 - 0x61e_0000;
    // PTEs 0x2f62000 + 0x2f7000 (64 KiB big pages), 1 + 2 MiB, 448 KiB runlists, 39 MiB contexts, 1 MiB UVM, rounded
    // to 64 KiB
    assert_eq!(reserved_heap(usable, 0, 0), 0x5dd_0000);
    // stock's PAGE_PTE entry on this card [O] (`NV_FB_ALLOC_RM_INTERNAL_OWNER_PAGE_PTE`, FB_STATS_GET) for its usable
    // size, 0x3c0000 smaller at the bottom (console size 0x300000 and the zero-FB-address flag 0xc0000)
    let stock_usable = 0x5_f243_0000 - 0x65a_0000;
    let pte = |u: u64| round_up(u / 0x1000 * 8, 0x1000) + round_up(u / BIG_PAGE * 8, 0x1000);
    assert_eq!(pte(stock_usable), 52_781_056);
    // with the access map, stock's usable size gives stock's reserved heap [O] (`cpu.reserved_heap` 98893824)
    assert_eq!(reserved_heap(stock_usable, ACCESS_MAP, 0), 98_893_824);
    assert_eq!(reserved_heap(usable, ACCESS_MAP, 0), 0x5e5_0000);
}

#[test]
fn pma_total_carves_the_reservation_from_the_usable_region() {
    let regions = [
        region(0, 0x61d_ffff, 0x61e_0000, 0),
        region(0x61e_0000, 0x5_f242_ffff, 0, 1),
        region(0x5_f243_0000, 0x5_ff3f_ffff, 0xcfd_0000, 0),
    ];
    let usable = 0x5_f243_0000 - 0x61e_0000;
    assert_eq!(
        PmaRegions::of(&regions),
        Some(PmaRegions {
            usable,
            last: usable,
            last_top: 0x5_f243_0000,
            largest_other: 0,
        })
    );
    assert_eq!(total(&regions, 0), Some(usable - 0x5dd_0000));
    assert_eq!(total(&regions, ACCESS_MAP), Some(usable - 0x5e5_0000));
    // no region table: no total
    assert_eq!(PmaRegions::default().total(ACCESS_MAP, 0x3_0000, 0), 0);
}

#[test]
fn no_usable_region_and_no_region_large_enough() {
    assert_eq!(
        PmaRegions::of(&[region(0, 0xfff_ffff, 0x1000_0000, 0)]),
        None
    );
    // a small FB: the reservation is capped at half the usable memory and still carved from the one region
    assert_eq!(reserved_heap(0x40_0000, 0, 0), 0x20_0000);
    assert_eq!(reserved_heap(0x40_0000, ACCESS_MAP, 0), 0x20_0000);
    assert_eq!(total(&[region(0, 0x3f_ffff, 0, 0)], 0), Some(0x20_0000));
    // three 20 MiB regions: the reservation is capped at 30 MiB and fits none of them, so nothing is carved
    let mib = 1u64 << 20;
    let three = [
        region(0, 20 * mib - 1, 0, 0),
        region(20 * mib, 40 * mib - 1, 0, 0),
        region(40 * mib, 60 * mib - 1, 0, 0),
    ];
    assert_eq!(reserved_heap(60 * mib, 0, 0), 30 * mib);
    assert_eq!(total(&three, 0), Some(60 * mib));
    // a protected region does not hold the reservation, but still counts as usable
    let mut prot = [region(0, 0x3f_ffff, 0, 0)];
    prot[0].protected = true;
    assert_eq!(total(&prot, 0), Some(0x40_0000));
}

#[test]
fn cpu_rm_reserved_is_stocks_on_the_rtx4090() {
    // BAR2: 32 MiB CPU-visible aperture; 4 directory levels of one 4 KiB page each (v2), 5 with v3; 16 page tables
    assert_eq!(bar2_page_dirs(false), 0x4000);
    assert_eq!(bar2_page_dirs(true), 0x5000);
    assert_eq!(bar2_page_tables(), 0x1_0000);
    // 0x10000 display instance memory + 2 instance blocks + 0x4000 + 0x10000 = 0x26000, rounded to 64 KiB: stock's
    // `cpu.reserved` 196608 on the RTX 4090 [O]
    assert_eq!(cpu_rm_reserved(true, false), 0x3_0000);
    assert_eq!(cpu_rm_reserved(true, true), 0x3_0000);
    // no KernelDisplay: 0x16000 (v2) / 0x17000 (v3)
    assert_eq!(cpu_rm_reserved(false, false), 0x2_0000);
    assert_eq!(cpu_rm_reserved(false, true), 0x2_0000);
}

#[test]
fn rtx4090_total_is_stocks() {
    // GSP-RM 615's region table under stock's boot inputs (console size and zero-FB flag): usable from 0x65a0000
    let regions = [
        region(0, 0x659_ffff, 0x65a_0000, 0),
        region(0x65a_0000, 0x5_f242_ffff, 0, 1),
        region(0x5_f243_0000, 0x5_ff3f_ffff, 0xcfd_0000, 0),
    ];
    let p = PmaRegions::of(&regions).unwrap();
    let reserved = cpu_rm_reserved(true, false);
    assert_eq!(p.cpu_rm_carve(reserved), 0x3_0000);
    // the reserved heap is sized after the reserved memory is off `fbUsableMemSize`: stock's 98893824 [O]
    assert_eq!(
        reserved_heap(p.usable - 0x3_0000, ACCESS_MAP, 0),
        98_893_824
    );
    // stock's HEAP_SIZE / CUDA total memory on this card [O]
    assert_eq!(p.total(ACCESS_MAP, reserved, 0), 0x5_e601_0000);
    assert_eq!(p.total(ACCESS_MAP, 0, 0), 0x5_e604_0000);
}

#[test]
fn r580_rtx5070_ti_pma_total_matches_stock() {
    use crate::gpu::ga10x_gsp::{
        bar1_usable_and_pt_bytes, parse_static_info, plan_internal_vram_split, static_info, wr32,
        wr64, InternalVramSpec,
    };

    let mut reply = [0; static_info::BYTES];
    wr32(&mut reply, static_info::FB_REGIONS, 2).unwrap();
    let reserved_console = static_info::FB_REGIONS + 8;
    wr64(&mut reply, reserved_console + 8, 0x2f_ffff).unwrap();
    wr64(&mut reply, reserved_console + 16, 0x30_0000).unwrap();
    let usable = reserved_console + static_info::FB_REGION_BYTES;
    wr64(&mut reply, usable, 0x30_0000).unwrap();
    wr64(&mut reply, usable + 8, 0x3_e5f1_ffff).unwrap();

    let pma = parse_static_info(&reply).unwrap().pma;
    let cpu_rm = cpu_rm_reserved(true, true);
    assert_eq!(pma.cpu_rm_carve(cpu_rm), 0x3_0000);
    assert_eq!(
        reserved_heap(
            pma.usable - cpu_rm,
            ACCESS_MAP,
            GB20X_CLIENT_CONTEXT_RESERVE
        ),
        0x7f2_0000
    );
    let total = pma.total(ACCESS_MAP, cpu_rm, GB20X_CLIENT_CONTEXT_RESERVE);
    assert_eq!(total, 16_606_101_504);

    let mut raw = [0; 0x388];
    wr32(&mut raw, 0, 1).unwrap();
    wr64(&mut raw, 8, 0x30_0000).unwrap();
    wr64(&mut raw, 0x10, 0x3_e5f1_ffff).unwrap();
    wr32(&mut raw, 0x20, 8).unwrap();
    raw[0x24..=0x25].fill(1);
    let mut expected = raw;
    wr64(&mut expected, 0x10, 0x3_ddfc_ffff).unwrap();
    let uncarved = raw;
    // A 512 MiB BAR1 can fit the internal pool below the client heap.
    let mib = 1 << 20;
    let (bar1_usable, bar1_pt_bytes) =
        bar1_usable_and_pt_bytes(512 * mib, 16 * 1024 * mib, true).unwrap();
    let bottom = plan_internal_vram_split(InternalVramSpec {
        heap_base: 0x30_0000,
        heap_limit: 0x3_e5f1_ffff,
        bar1_usable,
        vram_limit_mb: 0,
        gr_global_bytes: 55 * mib,
        gr_global_max_align: 50 * mib,
        gr_ctx_bytes: 2 * mib,
        bar1_pt_bytes,
        has_display: true,
    })
    .unwrap();
    assert_eq!(bottom.client_base, bottom.int_top);
    assert_eq!(bottom.client_last, 0x3_e5f1_ffff);
    pma.patch_single_region_reply(&mut raw, total, bottom.client_last);
    assert_eq!(raw, uncarved);
    let client_bytes = bottom.client_last - bottom.client_base + 1;
    let mut fb_info = [0; 12];
    wr32(&mut fb_info, 0, 1).unwrap();
    wr32(&mut fb_info, 4, 0x09).unwrap();
    crate::rmapi::gpu::patch_fb_info_v2_gsp_reply(&mut fb_info, 0, client_bytes.max(total), 0, 0);
    let heap_kib = u64::from(crate::le::u32(&fb_info, 8));
    assert_eq!(heap_kib, total / 1024);
    assert!(heap_kib < pma.usable / 1024);

    pma.patch_single_region_reply(&mut raw, total, 0x3_d7df_ffff);
    assert_eq!(raw, expected);

    for (offset, value) in [(0, 2), (8, 1), (0x18, 1), (0x26, 1)] {
        let mut unrelated = expected;
        wr64(&mut unrelated, 0x10, 0x3_e5f1_ffff).unwrap();
        unrelated[offset] = value;
        let unmodified = unrelated;
        pma.patch_single_region_reply(&mut unrelated, total, 0x3_d7df_ffff);
        assert_eq!(unrelated, unmodified);
    }
}

#[test]
fn cpu_rm_reserved_goes_off_the_last_unprotected_region_64k_aligned() {
    let mib = 1u64 << 20;
    // the last region is protected: the reserved memory goes off the one before it
    let mut regions = [
        region(0, 64 * mib - 1, 0, 0),
        region(64 * mib, 128 * mib - 1, 0, 0),
    ];
    regions[1].protected = true;
    let p = PmaRegions::of(&regions).unwrap();
    assert_eq!(
        (p.last, p.last_top, p.largest_other),
        (64 * mib, 64 * mib, 0)
    );
    // an end that is not 64 KiB aligned: the base is aligned down, so more than the size is taken
    let odd = [region(0, 64 * mib + 0x8fff, 0, 0)];
    let p = PmaRegions::of(&odd).unwrap();
    assert_eq!(p.cpu_rm_carve(0x3_0000), 0x3_9000);
    assert_eq!(
        p.total(0, 0x3_0000, 0),
        (p.usable - 0x3_9000) - reserved_heap(p.usable - 0x3_9000, 0, 0)
    );
    // the whole usable memory within a page above the carve: the page-rounded carve passes `usable`, and the total is
    // 0 instead of an underflow
    let tight = [region(0, 0x3_0000, 0, 0)];
    let p = PmaRegions::of(&tight).unwrap();
    assert_eq!((p.usable, p.cpu_rm_carve(0x3_0000)), (0x3_0001, 0x3_0001));
    assert_eq!(p.total(0, 0x3_0000, 0), 0);
    // what is left of the last region, `last - carve`, a page above `usable` and as large as the reserved heap
    // sized for `usable`: the heap fits the region but not `usable`, and the total is 0 instead of an underflow
    let above = [region(0, 0x4_0000, 0, 0)];
    let p = PmaRegions::of(&above).unwrap();
    assert_eq!(p.cpu_rm_carve(0x3_0000), 0x3_0001);
    assert_eq!(reserved_heap(0xf001, 0, 0), 0x1_0000);
    assert_eq!(p.total(0, 0x3_0000, 0), 0);
    // a region too small for it: nothing is taken
    let small = [region(0, 0xffff, 0, 0)];
    assert_eq!(PmaRegions::of(&small).unwrap().cpu_rm_carve(0x3_0000), 0);
    // no unprotected region: nothing to take it from
    let mut prot = [region(0, 0x3f_ffff, 0, 0)];
    prot[0].protected = true;
    assert_eq!(PmaRegions::of(&prot).unwrap().cpu_rm_carve(0x3_0000), 0);
}

#[test]
fn turing_580_total_matches_stock_quadro_rtx_6000_and_tu117() {
    // TU102 Quadro RTX 6000 (10de:1e30) under stock 580.178.04: GSP-RM heap 0x8f40000..0x5f3b6ffff, CUDA total
    // memory 25,188,630,528 B = usable - CPU-RM reserved 0x30000 - reserved heap 0xd640000 [O].
    let usable = 0x5f3b_6ffffu64 - 0x8f4_0000 + 1;
    assert_eq!(usable, 0x5_eac3_0000);
    assert_eq!(cpu_rm_reserved(true, false), 0x3_0000);
    assert_eq!(
        reserved_heap_turing(usable - 0x3_0000, TURING_ACCESS_MAP),
        0xd64_0000
    );
    assert_eq!(turing_total_from_usable(usable, true), 25_188_630_528);
    // TU117: usable 0xf2ef0000, stock total 3,895,132,160 B = usable - 0x30000 - 0xac10000 [O].
    assert_eq!(
        reserved_heap_turing(0xf2ef_0000 - 0x3_0000, TURING_ACCESS_MAP),
        0xac1_0000
    );
    assert_eq!(turing_total_from_usable(0xf2ef_0000, true), 3_895_132_160);
    // Headless: no 64 KiB display instance memory in the CPU-RM reservation.
    assert_eq!(cpu_rm_reserved(false, false), 0x2_0000);
    assert_eq!(
        turing_total_from_usable(usable, false),
        usable - 0x2_0000 - reserved_heap_turing(usable - 0x2_0000, TURING_ACCESS_MAP)
    );
    // A usable range that the CPU-RM reservation alone fills has no total.
    assert_eq!(turing_total_from_usable(0x3_0000, true), 0);
    // The client heap is capped to that total: the TU102's old client last 0x5ec3fffff shrinks so HEAP_FREE and the
    // allocator match stock instead of exceeding HEAP_SIZE by the 95 MiB difference.
    let total = turing_total_from_usable(usable, true);
    let base = 0x8f4_0000;
    let old_last = 0x5ec3_fffff;
    let capped = cap_client_extent(base, old_last, total);
    assert_eq!(capped, base + total - 1);
    assert_eq!(capped - base + 1, total);
    assert!(capped < old_last);
    assert_eq!(cap_client_extent(base, old_last, 0), old_last);
    assert_eq!(
        cap_client_extent(base, old_last, old_last - base + 1),
        old_last
    );
    // A smaller VRAM limit cap is kept (total larger than the client extent).
    assert_eq!(cap_client_extent(base, old_last, u64::MAX), old_last);
}

#[test]
fn turing_580_single_region_reply_carves_the_stock_fb_region() {
    use crate::gpu::ga10x_gsp::{wr32, wr64};

    // TU102 Quadro RTX 6000 (10de:1e30) under stock 580.178.04: the GSP-RM static-info heap is
    // 0x8f40000..0x5f3b6ffff and FB_GET_FB_REGION_INFO (0x20801320) reports one region
    // 0x8f40000..0x5e64fffff (extent 0x5dd5c0000 = 25,188,630,528 B), the CPU-RM carve off the top.
    let base = 0x8f4_0000u64;
    let limit = 0x5_f3b6_ffffu64;
    let usable = limit - base + 1;
    let total = turing_total_from_usable(usable, true);
    assert_eq!(total, 25_188_630_528);
    let pma = PmaRegions::single_region(base, limit).unwrap();
    assert_eq!(
        pma,
        PmaRegions {
            usable,
            last: usable,
            last_top: limit + 1,
            largest_other: 0,
        }
    );
    assert_eq!(PmaRegions::single_region(base, base), None);
    assert_eq!(PmaRegions::single_region(base, base - 1), None);
    assert_eq!(PmaRegions::single_region(base, u64::MAX), None);

    let raw_reply = || {
        let mut raw = [0u8; 0x388];
        wr32(&mut raw, 0, 1).unwrap();
        wr64(&mut raw, 8, base).unwrap();
        wr64(&mut raw, 0x10, limit).unwrap();
        wr32(&mut raw, 0x20, 12).unwrap();
        raw[0x24..=0x25].fill(1);
        raw
    };
    let limit_of = |raw: &[u8]| u64::from_le_bytes(raw[0x10..0x18].try_into().unwrap());
    let stock_region = 0x5_e64f_ffffu64;
    let client_last = cap_client_extent(base, limit, total);
    assert_eq!(client_last, stock_region);

    let mut raw = raw_reply();
    pma.patch_single_region_reply(&mut raw, total, client_last);
    assert_eq!(limit_of(&raw), stock_region);
    assert_eq!(limit_of(&raw) - base + 1, total);

    // A bottom-placed internal pool moves the client heap into the carve: keep the raw GSP bounds for UVM.
    let mut bottom = raw_reply();
    pma.patch_single_region_reply(&mut bottom, total, stock_region + 1);
    assert_eq!(bottom, raw_reply());

    // Replies of another shape, with a reserved/protected region, a wrong base, or no total are left alone.
    for mutate in [
        (0usize, [2u8, 0, 0, 0].as_slice()),
        (0x18usize, [1, 0, 0, 0, 0, 0, 0, 0].as_slice()),
        (0x26usize, [1].as_slice()),
    ] {
        let mut other = raw_reply();
        other[mutate.0..mutate.0 + mutate.1.len()].copy_from_slice(mutate.1);
        let unmodified = other;
        pma.patch_single_region_reply(&mut other, total, client_last);
        assert_eq!(other, unmodified);
    }
    let mut wrong_base = raw_reply();
    wr64(&mut wrong_base, 8, base + 0x20000).unwrap();
    let unmodified = wrong_base;
    pma.patch_single_region_reply(&mut wrong_base, total, client_last);
    assert_eq!(wrong_base, unmodified);
    let mut zero_total = raw_reply();
    pma.patch_single_region_reply(&mut zero_total, 0, client_last);
    assert_eq!(zero_total, raw_reply());
}

/// Behavior pin for the `vram_limit_mb` desync: `patch_fb_info_v2_heap` answers
/// `HEAP_SIZE = max(client extent, min(pma total, limit))`, but the `FB_GET_FB_REGION_INFO`
/// (0x20801320) carve only ran when the limit was zero, so a limited card answered the region
/// call with the raw GSP bound. This drives the real `PmaRegions::single_region` +
/// `patch_single_region_reply` with boot's own client caps (limit, then stock total) and pins
/// the fixed carve (`min(pma_total, limit)`) to HEAP_SIZE's pma term at every sampled limit,
/// including limits at or above the card total. The old zero-guarded behavior is asserted
/// alongside as the regression being fixed. The stock direction under the regkey still belongs
/// to a capture run.
#[test]
fn vram_limit_fb_region_reply_matches_heap_size_pma_term() {
    use crate::gpu::ga10x_gsp::{wr32, wr64};

    // TU102 Quadro RTX 6000 (10de:1e30) static-info heap, stock 580.178.04.
    let base = 0x8f4_0000u64;
    let heap_limit = 0x5_f3b6_ffffu64;
    let usable = heap_limit - base + 1;
    let total = turing_total_from_usable(usable, true);
    let pma = PmaRegions::single_region(base, heap_limit).unwrap();

    let raw_reply = || {
        let mut raw = [0u8; 0x388];
        wr32(&mut raw, 0, 1).unwrap();
        wr64(&mut raw, 8, base).unwrap();
        wr64(&mut raw, 0x10, heap_limit).unwrap();
        wr32(&mut raw, 0x20, 12).unwrap();
        raw[0x24..=0x25].fill(1);
        raw
    };
    let extent_of = |raw: &[u8]| {
        let limit = u64::from_le_bytes(raw[0x10..0x18].try_into().unwrap());
        limit - base + 1
    };
    let gib = |n: u64| n << 30;

    for limit in [0u64, gib(8), gib(12), gib(16), gib(20), total, gib(24)] {
        // HEAP_SIZE's own term (gsp_route.rs `patch_fb_info_v2_heap`): pma_total capped by limit.
        let pma_eff = if limit == 0 { total } else { total.min(limit) };
        // Boot's client region is capped by the limit (mem.init plans with vram_limit_mb), then by
        // the stock total (`cap_client_to_stock_total`). Model the same two caps.
        let stock_client_last = cap_client_extent(base, heap_limit, total);
        let client_last = if limit == 0 {
            stock_client_last
        } else {
            stock_client_last.min(base + limit - 1)
        };
        let client_extent = client_last - base + 1;
        let heap_size = client_extent.max(pma_eff);

        // The pre-fix behavior: the carve only ran when the limit was zero.
        let mut pre_fix = raw_reply();
        if limit == 0 {
            pma.patch_single_region_reply(&mut pre_fix, total, client_last);
        }
        // This change: carve against min(pma_total, limit) under any limit.
        let mut post_fix = raw_reply();
        pma.patch_single_region_reply(&mut post_fix, pma_eff, client_last);

        let (pre, post) = (extent_of(&pre_fix), extent_of(&post_fix));
        if limit == 0 {
            assert_eq!((pre, post), (total, total));
        } else {
            // the desync being fixed: the pre-fix reply left the raw GSP bound
            assert_eq!(pre, usable);
            assert_ne!(pre, heap_size);
            // the carve agrees with HEAP_SIZE: extent == min(total, limit), and boot's own caps
            // keep client_last at or under the carved limit, so the bottom-placement guard passes
            assert_eq!(post, pma_eff);
            assert_eq!(post, heap_size);
        }
        // Bottom-placed internal pool (client reaches one byte above any carve limit): the carve
        // keeps the raw GSP bound for UVM, the safe documented direction.
        let mut pushed = raw_reply();
        pma.patch_single_region_reply(&mut pushed, pma_eff, base + pma_eff);
        assert_eq!(extent_of(&pushed), usable);
    }
}
