# Fedora / Nobara / RHEL DKMS Packaging (`nvdriver-dkms`)

Builds a local DKMS RPM (or SRPM for Fedora COPR) for `nvidia_rs`,
`nvidia_rs_modeset`, `nvidia_rs_drm`, and `nvidia_rs_peermem` on Fedora,
Nobara, and RHEL-family systems (`x86_64` and `aarch64`).

## Prerequisites

- RPM packaging tools: `sudo dnf install rpm-build systemd-rpm-macros`
- Kernel headers matching your target kernel:
  `sudo dnf install kernel-devel-$(uname -r) kernel-headers`
- The pinned Rust toolchain declared in `rust-toolchain.toml` (with the
  `x86_64-unknown-none` or `aarch64-unknown-none` target installed, plus
  `rust-src` on `aarch64`) **available in `root`'s DKMS build environment**
  (system-wide `PATH` or `/root/.cargo` / `/root/.rustup`), because DKMS runs
  as `root` during `dnf install` and kernel-upgrade autoinstall.
- GPU firmware provisioned separately (`nvdriver-dkms` ships kernel modules
  only): GSP blobs under `/lib/firmware/nvidia/` (e.g. `gsp_*.bin`) or
  extracted pre-GSP packs under `/lib/firmware/nvidia-rs/` (see
  [docs/INSTALL.md](../../docs/INSTALL.md)).
- Matching NVIDIA userspace libraries (`libcuda.so`, `nvidia-smi`, etc.).

## Build a local RPM / SRPM

For an upgrade, bump `PACKAGE_VERSION` in `dkms.conf` and `Version` in
`nvdriver-dkms.spec` together whenever the driver sources or other DKMS build
inputs change. Reserve `Release`-only bumps for identical build inputs.
Reset `Release` to `1%{?dist}` for a new version. For either kind of bump,
prepend a `%changelog` entry to the spec ending in `Version-Release`
(for example, `0.4.1-1`, without the distribution suffix).
DKMS uses one `/usr/src/nvdriver-<version>` directory per version. Restoring
the previous kernel modules after a failed build cannot recover overwritten
sources for the next kernel.

From the repository root, stage sources in an isolated temporary directory so
your checkout is never modified:

```sh
VER="$(sed -n 's/^PACKAGE_VERSION="\([^"]*\)"/\1/p' dkms.conf)" &&
  : "${VER:?failed to read PACKAGE_VERSION from dkms.conf}" &&
  BUILD_DIR="$(mktemp -d)" && : "${BUILD_DIR:?mktemp -d failed}" &&
  mkdir -p "$BUILD_DIR/rpmbuild/SOURCES" "$BUILD_DIR/rpmbuild/SPECS" &&
  mkdir -p "$BUILD_DIR/nvdriver-$VER" &&
  cp -a LICENSE Makefile utils.mk version.mk Cargo.toml Cargo.lock rust-toolchain.toml dkms.conf install.sh src kernel-open tools "$BUILD_DIR/nvdriver-$VER/" &&
  tar -C "$BUILD_DIR" -czf "$BUILD_DIR/rpmbuild/SOURCES/nvdriver-$VER.tar.gz" "nvdriver-$VER" &&
  cp packaging/fedora/nvdriver.conf "$BUILD_DIR/rpmbuild/SOURCES/" &&
  cp packaging/fedora/nvdriver-dkms.spec "$BUILD_DIR/rpmbuild/SPECS/" &&
  rpmbuild --define "_topdir $BUILD_DIR/rpmbuild" -ba "$BUILD_DIR/rpmbuild/SPECS/nvdriver-dkms.spec"
```

Install the resulting RPM:

```sh
: "${BUILD_DIR:?BUILD_DIR is not set}" && sudo dnf install "$BUILD_DIR"/rpmbuild/RPMS/*/nvdriver-dkms-*.rpm
```

Clean up the temporary build directory afterwards:

```sh
: "${BUILD_DIR:?BUILD_DIR is not set}" && rm -rf "$BUILD_DIR"
```

## Safe defaults and Secure Boot

- By default `/etc/modprobe.d/nvdriver.conf` sets module options only and does
  **not** blacklist or disable stock `nvidia` (`AUTOLOAD=0`), and does not
  pin `uvm_sysfs_compat=1` (matching `install.sh`'s non-standalone default).
- This package installs `/usr/lib/udev/rules.d/70-nvdriver.rules` only (not
  `nvdriver-devnodes.service` or `tools/bind_dev_nodes.sh`); run
  `sudo bash tools/bind_dev_nodes.sh --bind` from the source checkout if you
  need `/dev/nvidia*` bind mounts.
- If UEFI Secure Boot is enabled, `%post` builds and signs the modules during
  `dnf install`. Either configure your custom signing key in
  `/etc/dkms/framework.conf` (with key files readable by `root`) **before**
  installing the RPM **and** enroll that certificate with `mokutil --import`
  (completing MokManager enrollment on reboot) before loading the modules, or
  use the default DKMS signing certificate created on the first DKMS build
  (typically `/var/lib/dkms/mok.pub`). If headers were missing or the initial
  build failed, install the headers for each affected kernel (e.g.
  `sudo dnf install "kernel-devel-$(uname -r)"` for the running kernel).
  For failed builds, failed upgrades or signing key changes, inspect
  `sudo dkms status -m nvdriver` and `rpm -q nvdriver-dkms` first. Choose
  **one kernel** to repair. Set `KVER` to its exact release (for example,
  `KVER="$(uname -r)"` for the running kernel) in the same shell before
  running the block below. It replaces that kernel's modules with a fresh
  build of the installed RPM version, even if a working predecessor is
  installed there. `dkms autoinstall` can reuse the previous binaries.
  If the build or install fails, that kernel can be left without nvdriver
  modules. The stock `nvidia` driver is not touched. Fix the reported error
  and run the block again before you load nvdriver on that kernel.

  ```sh
  (
    case "${KVER:-}" in
      ''|.|..|-*|*[!A-Za-z0-9._+~^@-]*) echo "Select one kernel release in KVER." >&2; exit 1 ;;
    esac
    kdir="/lib/modules/$KVER"
    if [ ! -f "$kdir/vmlinuz" ] && [ ! -f "$kdir/modules.dep" ]; then
      echo "No installed kernel $KVER in $kdir." >&2
      exit 1
    fi
    if [ ! -d "$kdir/build" ]; then
      echo "Missing headers for kernel $KVER ($kdir/build); install kernel-devel-$KVER." >&2
      exit 1
    fi
    VER="$(rpm -q --qf '%{VERSION}\n' nvdriver-dkms)" || exit 1
    case "$VER" in
      ''|.|..|-*|*[!A-Za-z0-9._+~^-]*) echo "Resolve multiple or invalid RPM versions first." >&2; exit 1 ;;
    esac
    status="$(sudo dkms status -m nvdriver -v "$VER")" || exit 1
    if [ -z "$status" ]; then
      sudo dkms add -m nvdriver -v "$VER" || exit 1
    fi
    sudo dkms build -m nvdriver -v "$VER" --force -k "$KVER" || exit 1
    sudo dkms install -m nvdriver -v "$VER" --force -k "$KVER" || exit 1
    sudo dkms status -m nvdriver -v "$VER" -k "$KVER"
  )
  ```

  Verify that the selected kernel shows `installed` for the RPM version
  before repeating for another affected kernel. With the default
  key, check that the `.pub` certificate exists before running
  `sudo mokutil --import /var/lib/dkms/mok.pub` and completing MokManager
  enrollment on reboot.

  See [docs/INSTALL.md](../../docs/INSTALL.md) for details.

## Upgrades

The RPM replaces DKMS installations of versions owned by `nvdriver-dkms`
or retained after an earlier failed upgrade. It skips kernels running a
separately managed version, including the current kernel. Check
`sudo dkms status -m nvdriver` before using the manual recovery commands:
they explicitly replace the selected kernel's modules.

### If an upgrade fails

Before rebuilding the same DKMS version, the RPM checks a backup against
each kernel's module cache. It uses `/var/lib/dkms` by default and reads
literal absolute `dkms_tree` paths from `/etc/dkms/framework.conf` and then
`/etc/dkms/framework.conf.d/*.conf` in order. If the path requires shell
expansion or the backup fails verification, the RPM skips that kernel.
If the rebuild or installation fails, it tries to restore that kernel's
previous modules and checks the restored cache. If rollback also fails, keep the
backup named in the error message under `/var/lib/nvdriver-dkms/rollback.*`.
Fix the cause of the failure, then run the forced rebuild and install
procedure above and verify each affected kernel **before rebooting**.

## Migrating from `./install.sh` (do not mix install methods)

- Do **not** mix `./install.sh` / `./uninstall.sh` with `nvdriver-dkms`: both
  write modules to `/lib/modules/<ver>/updates/nvdriver` and manage
  `/etc/modprobe.d/nvdriver.conf`.
- If this host was previously installed with `./install.sh` (especially with
  `AUTOLOAD=1`), run `./uninstall.sh` first **and** rebuild the initramfs
  (`sudo dracut --regenerate-all --force`) if your distribution embeds
  `modprobe.d` in the initramfs, before installing `nvdriver-dkms`.
- Remove a DKMS package install with `sudo dnf remove nvdriver-dkms`, not
  `./uninstall.sh`.

## Uninstall

If you previously ran `sudo bash tools/bind_dev_nodes.sh --bind`, inspect your
current `/dev/nvidia*` mount sources first (for example with
`findmnt -rn -o TARGET,SOURCE | grep '^/dev/nvidia'`), because
`tools/bind_dev_nodes.sh --unbind` unmounts matching aliases without checking
their source and could detach unrelated mounts. Unmount each verified nvdriver
alias directly, even if all mounts belong to nvdriver. If `--bind` created
an empty file for the alias, remove that stub after unmounting. For example,
for a verified `/dev/nvidia0` bind mount with a helper-created stub:

```sh
sudo umount -- /dev/nvidia0 &&
  if [ ! -L /dev/nvidia0 ] && [ -f /dev/nvidia0 ] && [ ! -s /dev/nvidia0 ]; then
    sudo rm -- /dev/nvidia0
  fi
```

Leave pre-existing files, device nodes, symlinks and unrelated mounts alone.
Do not remove anything under `/dev/nvidia-caps`;
the helper's `--only` option does not restrict capability device cleanup.

Then remove the package:

```sh
sudo dnf remove nvdriver-dkms
```

If you opted into standalone autoloading or added a stock `nvidia` blacklist
(under `/etc/modules-load.d/` or `/etc/modprobe.d/`), remove those
operator-created files and rebuild the initramfs
(`sudo dracut --regenerate-all --force`) before relying on stock NVIDIA at boot.
