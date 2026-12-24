# Desktop setup and stock-module bridges

How to run the display stack on `nvidia_rs.ko`, and how to go back to the stock driver. Moved from the README.
Install the driver first: [INSTALL.md](INSTALL.md).

## Stage 1 and Stage 2

- **Stage 1:** `nvidia_rs.ko` + modeset bridge + the stock `nvidia-modeset.ko`/`nvidia-drm.ko`.
- **Stage 2:** `nvidia_rs.ko` + `nvidia_rs_modeset.ko` + `nvidia_rs_drm.ko`, no stock module at all (580 driver).

`tools/install_desktop_boot.sh` adds GRUB entries for Stage 1 and, on the 580 driver, Stage 2 (a driver profile such
as `615.71.09` gets the Stage 1 entry only). On Ubuntu and Debian it keeps the distribution's entry with the stock
driver as the default (`GRUB_DEFAULT=saved`, the nvidia_rs entries are one-shot through `grub-reboot`), so a failed
boot is one reboot away from a working desktop. Elsewhere it leaves `GRUB_DEFAULT` as it is: check that the default
is the stock entry, and pick it in the GRUB menu after a failed boot if it is not. Either way the stock entry only
helps while the stock modules may load: an earlier `./install.sh` with `AUTOLOAD=1` wrote `/etc/modprobe.d/nvdriver.conf`,
which blacklists them and turns `install nvidia` into `/bin/false`, and `/etc/modules-load.d/nvdriver.conf`, which
loads `nvidia_rs` at boot before the stock driver can claim the GPU. Before relying on the stock entry, follow the
[trial-mode recovery steps](INSTALL.md#trial-mode-autoload0-the-default). They cover rerunning the installer with
your signing options, manual cleanup if it cannot run, Volta overrides and rebuilding the initramfs.
`tools/reload_stage1.sh` reloads Stage 1 on a running system from an SSH session.

## Bridges for the stock modules

`nvidia_rs.ko` has UVM built in and ships its own display modules. The bridges let NVIDIA's **stock** modules run on
top of it instead:

| Bridge | Build | Lets you load |
|---|---|---|
| `nvidia_rs_modeset_bridge.ko` | `make modeset-bridge` | stock `nvidia-modeset.ko` and `nvidia-drm.ko` (Stage 1 desktop, 580 driver) |
| the same, for a driver profile | `make modeset-bridge NV_RS_MODESET_RELEASE=615.71.09` | the stock modules of that release (with `ga10x_gsp_rm=615.71.09`; that release's `nvidia/615.71.09/gsp_ga10x.bin` and `ucodes_ga10x.bin` must be installed by its own driver, [docs/DRIVER_PROFILES.md](DRIVER_PROFILES.md)) |
| `nvidia_rs_uvm_bridge.ko` | `make uvm-bridge` | stock `nvidia-uvm.ko` |

Each build is checked against the stock symbol versions (`tools/check_modeset_symbol_conformance.py`,
`tools/check_uvm_symbol_conformance.py`). Without a target ABI the exact stock symbol/CRC check is skipped when the
installed `nvidia.ko` is not the reference release (`580.178.04`); set `TARGET_STOCK_ABI=580|620|<release>` to make
it mandatory ([docs/KERNEL_COMPAT.md](KERNEL_COMPAT.md)).
