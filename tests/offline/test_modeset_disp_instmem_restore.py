"""Offline verification that a display session restores the instance memory pointer teardown cleared."""

from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[2]
MODESET_C = ROOT / "kernel-open/nvidia-modeset/nvidia_rs_modeset.c"


def extract_function(source: str, signature_prefix: str) -> str:
    pattern = re.compile(
        rf"(?m)^{re.escape(signature_prefix)}[^\n]*\n\{{[\s\S]*?\n\}}$"
    )
    match = pattern.search(source)
    if match is None:
        raise AssertionError(f"function not found: {signature_prefix}")
    return match.group(0)


class ModesetDispInstmemRestoreTests(unittest.TestCase):
    def setUp(self) -> None:
        self.source = MODESET_C.read_text(encoding="utf-8")

    def test_teardown_saves_before_clearing(self) -> None:
        put_fn = extract_function(self.source, "static void kms_put_device_locked(")
        save_pos = put_fn.find("kms_save_disp_instmem(dev->gpu_id, cfg_before, addr_before)")
        clear_pos = put_fn.find("writel(0U, dev->disp_fe + 0x10010U)")
        self.assertGreater(save_pos, 0, "teardown must keep the pointer it is about to clear")
        self.assertGreater(clear_pos, save_pos, "the pointer is kept before the FE registers are cleared")

    def test_session_restores_before_any_rm_display_object(self) -> None:
        init_fn = extract_function(self.source, "static void kms_init_rm_display_session(")
        restore_pos = init_fn.find("kms_restore_disp_instmem(dev);")
        core_alloc_pos = init_fn.find("dev->caps.core_channel_class,\n\t\t\t\t\t\t&ch_p")
        root_client_pos = init_fn.find("Root client (NV01_ROOT_CLIENT")
        self.assertGreater(restore_pos, 0)
        self.assertGreater(root_client_pos, restore_pos, "restore precedes the session's first RM object")
        self.assertGreater(core_alloc_pos, restore_pos, "restore precedes the core channel alloc")

    def test_restore_only_over_cleared_registers_and_address_first(self) -> None:
        fn = extract_function(self.source, "static void kms_restore_disp_instmem(")
        guard = fn.find("readl(dev->disp_fe + 0x10010U) != 0U || readl(dev->disp_fe + 0x10014U) != 0U")
        addr_write = fn.find("writel(saved.addr, dev->disp_fe + 0x10014U)")
        cfg_write = fn.find("writel(saved.cfg, dev->disp_fe + 0x10010U)")
        self.assertGreater(guard, 0, "a pointer RM wrote is never overwritten")
        self.assertGreater(addr_write, guard)
        self.assertGreater(cfg_write, addr_write, "address before the enable bit")

    def test_save_ignores_a_disabled_pointer(self) -> None:
        fn = extract_function(self.source, "static void kms_save_disp_instmem(")
        self.assertIn("if (cfg == 0U)\n\t\treturn;", fn)

    def test_teardown_clears_fe_after_rm_free_and_before_dma_free(self) -> None:
        put_fn = extract_function(self.source, "static void kms_put_device_locked(")
        detach_pos = put_fn.find("nv_rs_modeset_gsp_detach_pushbuf(")
        rm_free_pos = put_fn.find("kms_rm_free_status(h_client, 0, h_client)")
        save_pos = put_fn.find("kms_save_disp_instmem(dev->gpu_id, cfg_before, addr_before)")
        clear_pos = put_fn.find("writel(0U, dev->disp_fe + 0x10010U)")
        dma_free_pos = put_fn.find("nv_rs_modeset_dma_free(&dev->core_pb)")
        self.assertGreater(detach_pos, 0)
        self.assertGreater(rm_free_pos, detach_pos)
        self.assertGreater(save_pos, rm_free_pos, "FE_PBCLIENT must stay live through detach and RmFree")
        self.assertGreater(clear_pos, save_pos)
        self.assertGreater(dma_free_pos, clear_pos, "FE_PBCLIENT must stop before pushbuffer DMA is freed")


if __name__ == "__main__":
    unittest.main()
