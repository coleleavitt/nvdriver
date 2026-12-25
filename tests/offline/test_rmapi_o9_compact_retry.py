"""Offline behavioral check for per-chunk order-9 compaction retry in rmapi_node.c.

Extracts `nv_rs_alloc_noncontig_fresh_pages` directly from
`kernel-open/nvidia/rmapi_node.c`, compiles it against a deterministic scripted
page-allocator harness, and verifies exact stock 580.178.04 retry transitions:
1. Immediate retry failure latches order-9 off and falls back to lower orders
   with zero second order-9 attempt.
2. Multiple (>2) succeeding per-chunk `__GFP_RETRY_MAYFAIL` retries keep
   order-9 armed until the first failed retry latches it off and falls back.
3. Alternating fast-path (`__GFP_NORETRY`) and compaction-retry successes harvest
   2 MiB blocks cleanly without arbitrary per-allocation retry caps.
4. Order-9 latch resets cleanly between independent allocation calls.
5. Requests below 512 pages never attempt order-9 and fall through orders 8..4
   and order-0 with exact GFP flags.
6. Pooled prefix (`start > 0`), order-9 retry, lower-order miss, and mid-allocation
   order-0 OOM preserve exact fake-page pointer sequences and indices.
"""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
_VM_TESTS = str(ROOT / "tests/vm")
if _VM_TESTS not in sys.path:
    sys.path.insert(0, _VM_TESTS)
from cc_helper import run_probe  # noqa: E402
SOURCE = ROOT / "kernel-open/nvidia/rmapi_node.c"

HARNESS = r"""
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t u64;
typedef unsigned int gfp_t;

#define ARRAY_SIZE(a) (sizeof(a) / sizeof((a)[0]))
#define NV_RS_HO_MAX_ORDER 9U
#define GFP_KERNEL         0x01u
#define __GFP_NORETRY      0x02u
#define __GFP_RETRY_MAYFAIL 0x04u
#define __GFP_NOWARN       0x08u
#define __GFP_ZERO         0x10u

#define GFP_FAST  (GFP_KERNEL | __GFP_NORETRY | __GFP_NOWARN)
#define GFP_RETRY (GFP_KERNEL | __GFP_RETRY_MAYFAIL | __GFP_NOWARN)
#define GFP_O0    (GFP_RETRY | __GFP_ZERO)

struct page {
    unsigned int id;
};

#define PAGE_POOL_CAP 8192
static struct page g_fake_pages[PAGE_POOL_CAP];
static size_t g_next_page;

struct alloc_event {
    unsigned int order;
    gfp_t gfp;
    bool succeeded;
};

#define MAX_EVENTS 1024
static struct alloc_event g_events[MAX_EVENTS];
static size_t g_event_count;

/* Scripted outcomes: each step specifies whether the next call to
 * `nv_rs_alloc_zeroed_order` succeeds (true) or fails (false). When the
 * script is exhausted, `g_default_ho_ok` decides. */
static const bool *g_ho_script;
static size_t g_ho_script_len;
static size_t g_ho_script_pos;
static bool g_default_ho_ok;
static int g_o0_fail_after = -1;
static int g_o0_calls;

static void reset_harness(const bool *script, size_t script_len,
                          bool default_ho_ok, int o0_fail_after)
{
    g_next_page = 0;
    g_event_count = 0;
    g_ho_script = script;
    g_ho_script_len = script_len;
    g_ho_script_pos = 0;
    g_default_ho_ok = default_ho_ok;
    g_o0_fail_after = o0_fail_after;
    g_o0_calls = 0;
    for (size_t i = 0; i < PAGE_POOL_CAP; i++)
        g_fake_pages[i].id = (unsigned int)(i + 1);
}

static void record_event(unsigned int order, gfp_t gfp, bool ok)
{
    if (g_event_count < MAX_EVENTS) {
        g_events[g_event_count].order = order;
        g_events[g_event_count].gfp = gfp;
        g_events[g_event_count].succeeded = ok;
        g_event_count++;
    }
}

static struct page *nv_rs_alloc_zeroed_order(unsigned int order, gfp_t gfp)
{
    bool ok = g_default_ho_ok;
    size_t span = (size_t)1U << order;

    if (g_ho_script_pos < g_ho_script_len)
        ok = g_ho_script[g_ho_script_pos++];

    record_event(order, gfp, ok);
    if (!ok)
        return NULL;
    if (g_next_page + span > PAGE_POOL_CAP)
        return NULL;
    struct page *head = &g_fake_pages[g_next_page];
    g_next_page += span;
    return head;
}

static struct page *alloc_page(gfp_t gfp)
{
    bool ok = (g_o0_fail_after < 0) || (g_o0_calls < g_o0_fail_after);
    g_o0_calls++;
    record_event(0, gfp, ok);
    if (!ok || g_next_page + 1 > PAGE_POOL_CAP)
        return NULL;
    return &g_fake_pages[g_next_page++];
}

/* PRODUCTION_SLICE */

/* A fill whose caller has not tried order-9 before. */
static u64 fill_fresh(struct page **pages, u64 start, u64 count)
{
    bool allow_o9 = true;

    return nv_rs_alloc_noncontig_fresh_pages(pages, start, count, &allow_o9);
}

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL line %d: %s\n", __LINE__, (msg));            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static size_t count_events(unsigned int order, gfp_t gfp)
{
    size_t n = 0;
    for (size_t i = 0; i < g_event_count; i++) {
        if (g_events[i].order == order && g_events[i].gfp == gfp)
            n++;
    }
    return n;
}

static int check_filled(struct page **pages, u64 start, u64 count)
{
    for (u64 i = start; i < count; i++) {
        struct page *want = &g_fake_pages[i - start];
        if (pages[i] != want) {
            fprintf(stderr, "FAIL: unexpected page at index %llu (got %p want %p)\n",
                    (unsigned long long)i, (void *)pages[i], (void *)want);
            return 1;
        }
    }
    return 0;
}

int main(void)
{
    static struct page *pages[4096];

    /* Case 1: Immediate retry failure.
     * count = 1024 (2x order-9).
     * Expect: (9, FAST) fail -> (9, RETRY) fail -> order-9 latched off,
     * falls back to 4x (8, FAST) with ZERO second order-9 attempt or retry. */
    {
        const bool script[] = { false, false };
        memset(pages, 0, sizeof(pages));
        reset_harness(script, ARRAY_SIZE(script), true, -1);
        u64 got = fill_fresh(pages, 0, 1024);
        CHECK(got == 1024, "case 1 filled 1024 pages");
        CHECK(check_filled(pages, 0, 1024) == 0, "case 1 exact page pointers");
        CHECK(g_event_count == 6, "case 1 exact event count (2 o9 + 4 o8)");
        CHECK(g_events[0].order == 9 && g_events[0].gfp == GFP_FAST && !g_events[0].succeeded,
              "case 1 event 0: o9 fast fail");
        CHECK(g_events[1].order == 9 && g_events[1].gfp == GFP_RETRY && !g_events[1].succeeded,
              "case 1 event 1: o9 retry fail");
        for (size_t i = 2; i < 6; i++) {
            CHECK(g_events[i].order == 8 && g_events[i].gfp == GFP_FAST && g_events[i].succeeded,
                  "case 1 fallback to o8 fast");
        }
        CHECK(count_events(9, GFP_RETRY) == 1, "case 1 latches o9 off after first retry miss");
        CHECK(count_events(0, GFP_O0) == 0, "case 1 no order-0 needed");
    }

    /* Case 2: Four per-chunk order-9 retries — first 3 succeed (> old cap of 2),
     * 4th retry fails and latches order-9 off for the remaining chunks.
     * count = 2560 (5x order-9).
     * Chunks 1..3: (9, FAST) fail -> (9, RETRY) ok
     * Chunk 4:     (9, FAST) fail -> (9, RETRY) fail -> latches o9 off -> falls back to 4x o8. */
    {
        const bool script[] = {
            false, true,   /* chunk 1: fast fail, retry 1 ok */
            false, true,   /* chunk 2: fast fail, retry 2 ok */
            false, true,   /* chunk 3: fast fail, retry 3 ok (stock per-chunk retry) */
            false, false,  /* chunk 4: fast fail, retry 4 fail -> latch o9 off */
        };
        memset(pages, 0, sizeof(pages));
        reset_harness(script, ARRAY_SIZE(script), true, -1);
        u64 got = fill_fresh(pages, 0, 2560);
        CHECK(got == 2560, "case 2 filled 2560 pages");
        CHECK(check_filled(pages, 0, 2560) == 0, "case 2 exact page pointers");
        CHECK(count_events(9, GFP_FAST) == 4, "case 2 four o9 fast attempts");
        CHECK(count_events(9, GFP_RETRY) == 4, "case 2 four o9 retry attempts (3 ok + 1 fail)");
        CHECK(count_events(8, GFP_FAST) == 4, "case 2 falls back to four o8 chunks for last 1024p");
        CHECK(g_event_count == 12, "case 2 exact total events");
        CHECK(g_events[6].order == 9 && g_events[6].gfp == GFP_FAST && !g_events[6].succeeded,
              "case 2 event 6: fourth chunk fast miss");
        CHECK(g_events[7].order == 9 && g_events[7].gfp == GFP_RETRY && !g_events[7].succeeded,
              "case 2 event 7: fourth chunk retry miss latches o9 off");
        CHECK(g_events[8].order == 8 && g_events[8].gfp == GFP_FAST && g_events[8].succeeded,
              "case 2 event 8: fallback to o8 without further o9 attempts");
    }

    /* Case 3: Alternating fast-path and compaction-retry successes followed by retry miss.
     * count = 2560 (5x order-9).
     * Chunks 1 & 2 succeed via retry; chunk 3 succeeds via fast path; chunk 4 succeeds via retry;
     * chunk 5 misses fast path AND retry -> latches off -> falls back to 2x o8. */
    {
        const bool script[] = {
            false, true,   /* chunk 1: retry 1 ok */
            false, true,   /* chunk 2: retry 2 ok */
            true,          /* chunk 3: fast ok! */
            false, true,   /* chunk 4: retry 3 ok */
            false, false,  /* chunk 5: fast miss + retry miss -> fallback to o8 */
        };
        memset(pages, 0, sizeof(pages));
        reset_harness(script, ARRAY_SIZE(script), true, -1);
        u64 got = fill_fresh(pages, 0, 2560);
        CHECK(got == 2560, "case 3 filled 2560 pages");
        CHECK(check_filled(pages, 0, 2560) == 0, "case 3 exact page pointers");
        CHECK(count_events(9, GFP_FAST) == 5, "case 3 five o9 fast attempts");
        CHECK(count_events(9, GFP_RETRY) == 4, "case 3 four o9 retries (chunks 1,2,4 ok; 5 fail)");
        CHECK(count_events(8, GFP_FAST) == 2, "case 3 two o8 fallback chunks");
        CHECK(g_events[4].order == 9 && g_events[4].gfp == GFP_FAST && g_events[4].succeeded,
              "case 3 chunk 3 harvested via cheap fast path");
        CHECK(g_events[6].order == 9 && g_events[6].gfp == GFP_RETRY && g_events[6].succeeded,
              "case 3 chunk 4 succeeded via per-chunk retry");
        CHECK(g_events[8].order == 9 && g_events[8].gfp == GFP_RETRY && !g_events[8].succeeded,
              "case 3 chunk 5 retry miss latches o9 off");
        CHECK(g_events[9].order == 8 && g_events[9].gfp == GFP_FAST && g_events[9].succeeded,
              "case 3 chunk 5 falls back to o8");
    }

    /* Case 4: Order-9 latch resets cleanly between independent allocation calls.
     * First call hits immediate retry failure; second call retries all 3 chunks cleanly. */
    {
        const bool first_script[] = { false, false };
        const bool second_script[] = { false, true, false, true, false, true };
        memset(pages, 0, sizeof(pages));
        reset_harness(first_script, ARRAY_SIZE(first_script), true, -1);
        CHECK(fill_fresh(pages, 0, 512) == 512, "case 4a filled");
        CHECK(count_events(9, GFP_RETRY) == 1, "case 4a latched off on immediate fail");

        memset(pages, 0, sizeof(pages));
        reset_harness(second_script, ARRAY_SIZE(second_script), true, -1);
        CHECK(fill_fresh(pages, 0, 1536) == 1536, "case 4b filled");
        CHECK(count_events(9, GFP_FAST) == 3, "case 4b three o9 fast attempts");
        CHECK(count_events(9, GFP_RETRY) == 3, "case 4b fresh call allowed all 3 chunk retries");
        CHECK(count_events(8, GFP_FAST) == 0, "case 4b no fallback needed");
    }

    /* Case 5: Requests below 512 pages never attempt order-9. Orders 8..4 use the fast mask, order-0 the one with
     * __GFP_RETRY_MAYFAIL.
     * count = 511 => 256 (o8) + 128 (o7) + 64 (o6) + 32 (o5) + 16 (o4) + 15x order-0. */
    {
        memset(pages, 0, sizeof(pages));
        reset_harness(NULL, 0, true, -1);
        u64 got = fill_fresh(pages, 0, 511);
        CHECK(got == 511, "case 5a filled 511 pages");
        CHECK(check_filled(pages, 0, 511) == 0, "case 5a all non-null");
        CHECK(count_events(9, GFP_FAST) == 0 && count_events(9, GFP_RETRY) == 0,
              "case 5a never tries order-9");
        CHECK(count_events(8, GFP_FAST) == 1, "case 5a one o8");
        CHECK(count_events(7, GFP_FAST) == 1, "case 5a one o7");
        CHECK(count_events(6, GFP_FAST) == 1, "case 5a one o6");
        CHECK(count_events(5, GFP_FAST) == 1, "case 5a one o5");
        CHECK(count_events(4, GFP_FAST) == 1, "case 5a one o4");
        CHECK(count_events(0, GFP_O0) == 15, "case 5a 15 order-0 pages with stock's no-OOM-kill mask");

        /* Also verify full lower-order failure cascade down to order-0 (orders 8..4 fail). */
        memset(pages, 0, sizeof(pages));
        reset_harness(NULL, 0, false, -1);
        got = fill_fresh(pages, 0, 300);
        CHECK(got == 300, "case 5b filled 300 pages via order-0 fallback");
        CHECK(count_events(9, GFP_FAST) == 0 && count_events(9, GFP_RETRY) == 0,
              "case 5b never tries order-9");
        CHECK(count_events(8, GFP_FAST) == 1 && count_events(7, GFP_FAST) == 1 &&
              count_events(6, GFP_FAST) == 1 && count_events(5, GFP_FAST) == 1 &&
              count_events(4, GFP_FAST) == 1,
              "case 5b tries each lower order once before latching off");
        CHECK(count_events(0, GFP_O0) == 300, "case 5b 300 order-0 allocations");
    }

    /* Case 6a: Pooled prefix (`start > 0`) and mid-allocation order-0 OOM. */
    {
        struct page sentinel = { .id = 0xdeadbeefU };
        memset(pages, 0, sizeof(pages));
        for (size_t i = 0; i < 10; i++)
            pages[i] = &sentinel;
        reset_harness(NULL, 0, false, 3);
        u64 got = fill_fresh(pages, 10, 20);
        CHECK(got == 13, "case 6a returns exact partial fill index on OOM");
        for (size_t i = 0; i < 10; i++)
            CHECK(pages[i] == &sentinel, "case 6a preserves pooled prefix");
        CHECK(check_filled(pages, 10, 13) == 0, "case 6a exact 3 fresh page pointers");
        CHECK(pages[13] == NULL, "case 6a stops at OOM");
    }

    /* Case 6b: 2 MiB-aligned pooled prefix + successful order-9 retry + lower-order fail + order-0 OOM.
     * start = 512, count = 1042 (remain = 530 >= 512):
     * - Chunk 1 (512 pages): (9, FAST) miss -> (9, RETRY) succeeds -> fills [512..1024).
     * - Remaining 18 pages: (4, FAST) fails -> order-0 fills 3 pages [1024..1027), then OOMs. */
    {
        struct page sentinel = { .id = 0xdeadbeefU };
        const bool script[] = {
            false, true,  /* o9 fast miss -> o9 retry succeeds */
            false,        /* o4 fast miss on remaining 18 pages */
        };
        memset(pages, 0, sizeof(pages));
        for (size_t i = 0; i < 512; i++)
            pages[i] = &sentinel;
        reset_harness(script, ARRAY_SIZE(script), false, 3);
        u64 got = fill_fresh(pages, 512, 1042);
        CHECK(got == 1027, "case 6b returns exact partial fill index (512 + 512 + 3)");
        for (size_t i = 0; i < 512; i++)
            CHECK(pages[i] == &sentinel, "case 6b preserves pooled prefix");
        CHECK(check_filled(pages, 512, 1027) == 0,
              "case 6b exact sequential fake-page pointers across o9 retry and o0 fill");
        CHECK(pages[1027] == NULL, "case 6b stops cleanly at order-0 OOM");
        CHECK(count_events(9, GFP_FAST) == 1, "case 6b one o9 fast attempt");
        CHECK(count_events(9, GFP_RETRY) == 1, "case 6b one o9 retry attempt");
        CHECK(count_events(4, GFP_FAST) == 1, "case 6b one o4 fallback miss");
        CHECK(count_events(0, GFP_O0) == 4, "case 6b three o0 successes plus one OOM");
    }

    /* Case 7: Shared order-9 latch pre-latched off (`*allow_o9 == false` from pass-1
     * fresh order-9 miss) skips order-9 completely and falls directly to orders 8..4. */
    {
        bool allow_o9 = false;
        memset(pages, 0, sizeof(pages));
        reset_harness(NULL, 0, true, -1);
        u64 got = nv_rs_alloc_noncontig_fresh_pages(pages, 0, 1024, &allow_o9);
        CHECK(got == 1024, "case 7 filled 1024 pages via sub-orders");
        CHECK(!allow_o9, "case 7 keeps allow_o9 false");
        CHECK(count_events(9, GFP_FAST) == 0 && count_events(9, GFP_RETRY) == 0,
              "case 7 skips order-9 when pre-latched off");
        CHECK(count_events(8, GFP_FAST) == 4, "case 7 allocates 4x order-8");
    }

    /* Case 8: Unaligned starting offsets never place a fresh order-9 chunk off a 512-page
     * boundary; sub-orders fill up to the next 2 MiB boundary, then order-9 resumes aligned. */
    {
        struct page sentinel = { .id = 0xfeedfaceU };
        const bool script_ok[] = { true };

        /* 8a: start = 768, count = 1536 -> 1x order-8 [768..1024), then 1x order-9 [1024..1536). */
        memset(pages, 0, sizeof(pages));
        for (size_t i = 0; i < 768; i++)
            pages[i] = &sentinel;
        reset_harness(script_ok, ARRAY_SIZE(script_ok), true, -1);
        CHECK(fill_fresh(pages, 768, 1536) == 1536,
              "case 8a filled 768..1536");
        CHECK(g_event_count == 2, "case 8a exact 2 events (o8 align + o9 aligned)");
        CHECK(g_events[0].order == 8 && g_events[0].gfp == GFP_FAST && g_events[0].succeeded,
              "case 8a event 0: o8 reaches page 1024");
        CHECK(g_events[1].order == 9 && g_events[1].gfp == GFP_FAST && g_events[1].succeeded,
              "case 8a event 1: o9 allocated at aligned page 1024");
        for (size_t i = 0; i < 768; i++)
            CHECK(pages[i] == &sentinel, "case 8a preserves the prefix");
        CHECK(check_filled(pages, 768, 1536) == 0, "case 8a pages in place, no gap");
        CHECK(pages[1024] == &g_fake_pages[256] && pages[1535] == &g_fake_pages[767],
              "case 8a the o9 chunk starts at page 1024");

        /* 8b: start = 784, count = 1536 -> 128+64+32+16 reaches 1024 without overshoot, then o9. */
        memset(pages, 0, sizeof(pages));
        for (size_t i = 0; i < 784; i++)
            pages[i] = &sentinel;
        reset_harness(script_ok, ARRAY_SIZE(script_ok), true, -1);
        CHECK(fill_fresh(pages, 784, 1536) == 1536,
              "case 8b filled 784..1536");
        CHECK(g_event_count == 5, "case 8b exact 5 events (o7+o6+o5+o4 + o9)");
        CHECK(g_events[0].order == 7 && g_events[1].order == 6 &&
              g_events[2].order == 5 && g_events[3].order == 4 &&
              g_events[4].order == 9 && g_events[4].succeeded,
              "case 8b aligns cleanly to 1024 before order-9");
        for (size_t i = 0; i < 784; i++)
            CHECK(pages[i] == &sentinel, "case 8b preserves the prefix");
        CHECK(check_filled(pages, 784, 1536) == 0, "case 8b pages in place, no gap");

        /* 8c: start = 10, count = 540 -> no aligned 512-page window fits -> zero order-9 attempts. */
        memset(pages, 0, sizeof(pages));
        for (size_t i = 0; i < 10; i++)
            pages[i] = &sentinel;
        reset_harness(script_ok, ARRAY_SIZE(script_ok), true, -1);
        CHECK(fill_fresh(pages, 10, 540) == 540,
              "case 8c filled 10..540");
        CHECK(count_events(9, GFP_FAST) == 0 && count_events(9, GFP_RETRY) == 0,
              "case 8c skips unaligned order-9 when no aligned 2 MiB window fits");
        for (size_t i = 0; i < 10; i++)
            CHECK(pages[i] == &sentinel, "case 8c preserves the prefix");
        CHECK(check_filled(pages, 10, 540) == 0, "case 8c pages in place, no gap");
    }

    return 0;
}
"""


class RmapiO9CompactRetryTests(unittest.TestCase):
    def test_o9_compact_retry_state_machine(self):
        cc = shutil.which("cc") or shutil.which("gcc")
        if cc is None:
            self.skipTest("no C compiler")
        text = SOURCE.read_text(encoding="utf-8")
        match = re.search(
            r"^static u64 nv_rs_alloc_fresh_order9\(.*?^static u64 nv_rs_alloc_noncontig_fresh_pages\(.*?^\}",
            text,
            re.M | re.S,
        )
        self.assertIsNotNone(match, "failed to extract nv_rs_alloc_fresh_order9 + nv_rs_alloc_noncontig_fresh_pages")
        harness = HARNESS.replace("/* PRODUCTION_SLICE */", match.group(0))
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "o9_retry.c"
            binary = Path(directory) / "o9_retry"
            source.write_text(harness, encoding="utf-8")
            subprocess.run(
                [cc, "-std=c11", "-Wall", "-Wextra", "-Werror", source, "-o", binary],
                check=True,
            )
            run_probe(binary, "rmapi_o9_compact_retry")


if __name__ == "__main__":
    unittest.main()
