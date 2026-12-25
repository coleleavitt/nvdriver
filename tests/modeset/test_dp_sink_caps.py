#!/usr/bin/env python3
"""Host test for the pure DP sink-cap decisions in dp_sink_caps.h.

The ceiling is the sink-or-fake value, then min'd with the GPU. An empty slot
is the fake DPCD (HBR3 x4), never the GPU maximum passed in by the caller.
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tests/vm") not in sys.path:
    sys.path.insert(0, str(ROOT / "tests/vm"))
from cc_helper import cc_cmd, run_probe  # noqa: E402

HEADER = ROOT / "kernel-open/nvidia-modeset/dp_sink_caps.h"

C_MAIN = r"""
#include <assert.h>
#include <stdint.h>
#include "dp_sink_caps.h"

int main(void) {
    struct kms_dp_ceiling c;

    assert(kms_dp_ext_block_present(0x80U));
    assert(kms_dp_ext_block_present(0xffU));
    assert(!kms_dp_ext_block_present(0x7fU));
    assert(!kms_dp_ext_block_present(0x00U));

    assert(kms_dp_exact_link_bw(0x06U) == 0x06U);
    assert(kms_dp_exact_link_bw(0x0aU) == 0x0aU);
    assert(kms_dp_exact_link_bw(0x14U) == 0x14U);
    assert(kms_dp_exact_link_bw(0x1eU) == 0x1eU);
    assert(kms_dp_exact_link_bw(0x00U) == 0x0aU);
    assert(kms_dp_exact_link_bw(0x1fU) == 0x0aU);

    assert(kms_dp_exact_lanes(0x00U) == 0U);
    assert(kms_dp_exact_lanes(0x01U) == 1U);
    assert(kms_dp_exact_lanes(0x02U) == 2U);
    assert(kms_dp_exact_lanes(0x84U) == 4U);
    assert(kms_dp_exact_lanes(0x08U) == 4U);
    assert(kms_dp_exact_lanes(0x03U) == 1U);

    assert(kms_dp_map_phy_repeater(0x00U) == 0U);
    assert(kms_dp_map_phy_repeater(0x80U) == 1U);
    assert(kms_dp_map_phy_repeater(0x40U) == 2U);
    assert(kms_dp_map_phy_repeater(0x20U) == 3U);
    assert(kms_dp_map_phy_repeater(0x10U) == 4U);
    assert(kms_dp_map_phy_repeater(0x08U) == 5U);
    assert(kms_dp_map_phy_repeater(0x04U) == 6U);
    assert(kms_dp_map_phy_repeater(0x02U) == 0U);
    assert(kms_dp_map_phy_repeater(0x01U) == 0U);

    /* Empty or failed: fake HBR3 x4, then min with the GPU. GPU RBR does not
     * become the sink. */
    c = kms_dp_ceiling(KMS_DP_SINK_EMPTY, 0x06U, 1U, 0x06U, 4U);
    assert(c.fake && c.bw == 0x06U && c.lanes == 4U);
    c = kms_dp_ceiling(KMS_DP_SINK_FAKE, 0x06U, 1U, 0x1eU, 4U);
    assert(c.fake && c.bw == KMS_DP_FAKE_LINK_BW && c.lanes == KMS_DP_FAKE_LANES);
    c = kms_dp_ceiling(KMS_DP_SINK_LIVE, 0x14U, 4U, 0x1eU, 4U);
    assert(!c.fake && c.bw == 0x14U && c.lanes == 4U);
    c = kms_dp_ceiling(KMS_DP_SINK_LIVE, 0x1eU, 8U, 0x1eU, 0U);
    assert(c.bw == 0x1eU && c.lanes == 8U);
    c = kms_dp_ceiling(KMS_DP_SINK_LIVE, 0x0aU, 0U, 0x1eU, 4U);
    assert(!c.fake && c.bw == 0x0aU && c.lanes == 0U);

    /* Margin is strict <. 4K120 (28.512 Gbps) fits neither HBR3 nor HBR2. */
    assert(kms_dp_uncomp_fits(25764480000ULL - 1ULL, 0x1eU, 4U));
    assert(!kms_dp_uncomp_fits(25764480000ULL, 0x1eU, 4U));
    assert(!kms_dp_uncomp_fits(28512000000ULL, 0x1eU, 4U));
    assert(!kms_dp_uncomp_fits(28512000000ULL, 0x14U, 4U));
    assert(kms_dp_uncomp_fits(17176320000ULL - 1ULL, 0x14U, 4U));
    assert(!kms_dp_uncomp_fits(17176320000ULL, 0x14U, 4U));
    assert(kms_dp_uncomp_fits(20000000000ULL, 0x1eU, 4U));
    assert(!kms_dp_uncomp_fits(20000000000ULL, 0x14U, 4U));
    assert(!kms_dp_uncomp_fits(1ULL, 0x0aU, 0U));
    assert(!kms_dp_uncomp_fits(1ULL, 0x05U, 4U));
    return 0;
}
"""


class DpSinkCaps(unittest.TestCase):
    def test_cache_and_fallback_decisions(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "t.c"
            exe = Path(tmp) / "t"
            src.write_text(C_MAIN)
            subprocess.run(
                [*cc_cmd(), "-std=c11", "-Wall", "-Werror",
                 f"-I{HEADER.parent}", "-o", str(exe), str(src)],
                check=True,
            )
            run_probe(exe, "dp_sink_caps", cwd=tmp)


if __name__ == "__main__":
    unittest.main()
