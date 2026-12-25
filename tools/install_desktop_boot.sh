#!/usr/bin/env bash
# Reversible normal-boot desktop integration for nvidia_rs on Ubuntu (systemd, UEFI Secure Boot + MOK) and on
# Void Linux (runit; modules signed only when a key is there or the kernel requires it).
# - NEVER overwrites the installed stock driver's modules (580: /lib/modules/$(uname -r)/kernel/nvidia-580-open/*)
# - Keeps the distribution's entry with the stock nvidia as permanent default GRUB entry 0
# - Adds GRUB entries for Stage 1 and (580 only) Stage 2: one-shot via `sudo grub-reboot` on Ubuntu, picked in the
#   GRUB menu elsewhere (GRUB_DEFAULT stays as it is and nothing writes grubenv)
# - Starts its boot hook from a systemd unit (systemd) or from a core service of its own, before the services (runit)
# - The installed driver release (tools/desktop_release.sh: 580.x or a compiled-in driver profile's release such as
#   615.71.09, NV_RS_DRIVER_VERSION overrides) selects what Stage 1 loads; for a driver profile build the bridge with
#   `make modeset-bridge NV_RS_MODESET_RELEASE=<release>` first. Stage 2 is 580-only: on a host whose installed
#   release is not 580.x, NV_RS_DRIVER_VERSION=580.178.04 installs the 580 stack (its Stage 2 entry needs no stock
#   module; its Stage 1 entry needs the 580 stock modules). A 580 install whose bridge is built for another release
#   publishes Stage 2 alone, which does not load the bridge, and withdraws Stage 1 until a 580 bridge is installed
# - Installs a set that loads together (each module checked against the core and the modules it imports from) and
#   replaces it as a set: every entry that loads a module that changes is withdrawn before the first one is replaced
# - The modules must be signed with a MOK key (MOK_KEY/MOK_CERT or the usual locations, tools/sign_modules.sh). On a
#   machine without Secure Boot, module.sig_enforce or lockdown, NV_RS_ALLOW_UNSIGNED=1 accepts unsigned modules,
#   unless an entry this install publishes (GRUB_CMDLINE_LINUX*) or one the menu already offers enforces signatures
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
DEST_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
PCI_BDF="${NV_RS_PCI_TARGET:-0000:01:00.0}"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
nv_rs_desktop_release "${KVER}"
echo "Installed driver release: ${NV_RS_RELEASE} (Stage 1 form ${NV_RS_FORM})"
INIT_SYSTEM="$(nv_rs_init_system)"
# GRUB entry style: Debian/Ubuntu (recordfail, /etc/default/grub.d, grub-reboot with GRUB_DEFAULT=saved) or the
# plain grub-mkconfig style of other distributions (Void: load_video, gfxpayload=keep, /boot/initramfs-*.img).
GRUB_STYLE=generic
if [ -r /etc/os-release ]; then
    # shellcheck disable=SC1091
    case " $(. /etc/os-release; printf '%s %s' "${ID:-}" "${ID_LIKE:-}") " in
        *" ubuntu "* | *" debian "*) GRUB_STYLE=debian ;;
    esac
fi
nv_rs_grub_select || exit 1
echo "Init system: ${INIT_SYSTEM}; GRUB entry style: ${GRUB_STYLE}; GRUB menu: ${NV_RS_GRUB_MKCONFIG:-update-grub} -> ${NV_RS_GRUB_CFG}"
if [ "${INIT_SYSTEM}" = runit ] && [ ! -d "$(dirname "${NV_RS_RUNIT_HOOK}")" ]; then
    echo "error: no $(dirname "${NV_RS_RUNIT_HOOK}") (the runit layout of Void Linux); refusing to install" >&2
    exit 1
fi

# GRUB defaults are shell configuration. Evaluate local overrides in the same
# order as grub-mkconfig, keeping their assignments inside this subshell.
KERNEL_CMDLINE="$(
    set +u
    . /etc/default/grub >&2
    for config in /etc/default/grub.d/*.cfg; do
        if [ -f "$config" ]; then . "$config" >&2; fi
    done
    printf '%s %s' "${GRUB_CMDLINE_LINUX_DEFAULT:-}" "${GRUB_CMDLINE_LINUX:-}"
)"
# The replacement entries boot this command line, not the running kernel's: firmware is checked where their kernel
# looks for it (firmware_class.path, if the line sets one, then the standard tree; nv_rs_cmdline_firmware_path).
# A line whose words depend on GRUB's state counts as none: the standard tree only.
if ! NV_RS_FW_CLASS_PATH="$(nv_rs_cmdline_firmware_path "/vmlinuz-${KVER} ro ${KERNEL_CMDLINE}")"; then
    NV_RS_FW_CLASS_PATH=""
fi

KERNEL_OPEN="${REPO_ROOT}/kernel-open"
BRIDGE_KO="${KERNEL_OPEN}/modeset_bridge/nvidia_rs_modeset_bridge.ko"
# Stage 2 (own nvidia_rs_modeset.ko / nvidia_rs_drm.ko) speaks 580's nvkms-api.h: 580 only.
STAGE2_MODULES=(nvidia_rs_modeset nvidia_rs_drm)
desktop_modules=("${KERNEL_OPEN}/nvidia_rs.ko")
if [ "${NV_RS_FORM}" = 580 ]; then
    for module in "${STAGE2_MODULES[@]}"; do
        desktop_modules+=("${KERNEL_OPEN}/${module}.ko")
    done
fi
desktop_modules+=("${KERNEL_OPEN}/nvidia_rs_peermem.ko" "${BRIDGE_KO}")
for module in "${desktop_modules[@]}"; do
    if [[ ! -f "$module" || ! -r "$module" ]]; then
        echo "error: missing or unreadable desktop module: $module (run 'make modeset-bridge' first)" >&2
        exit 1
    fi
done
# Everything below checks, signs and installs private copies of the built modules, made here before any check: the
# desktop lock keeps the other desktop scripts out, not a build, and a module rebuilt after this point must change
# neither what was checked (the bridge's release) nor what is signed and installed.
STAGE="$(mktemp -d /run/nvidia-rs-install.XXXXXX)"
trap 'rm -rf -- "${STAGE}"; nv_rs_show_log' EXIT
staged_modules=()
for module in "${desktop_modules[@]}"; do
    if ! cp -- "$module" "${STAGE}/$(basename -- "$module")"; then
        echo "error: cannot copy $module; nothing was changed" >&2
        exit 1
    fi
    staged_modules+=("${STAGE}/$(basename -- "$module")")
done
desktop_modules=("${staged_modules[@]}")
BRIDGE_KO="${STAGE}/$(basename -- "${BRIDGE_KO}")"

STOCK_DESC="kernel/nvidia-580-open"
# 0 when a 580 install publishes Stage 2 alone (a bridge of another release)
PUBLISH_STAGE1=1
if [ "${NV_RS_FORM}" != 580 ]; then
    # Stage 1 loads these files by path (insmod; modprobe would pull in the stock nvidia.ko through
    # `depends: video,nvidia`). Refuse before changing anything unless they and the bridge are this release.
    STOCK_MODESET="$(nv_rs_stock_ko "${KVER}" nvidia-modeset)" || STOCK_MODESET=""
    STOCK_DRM="$(nv_rs_stock_ko "${KVER}" nvidia-drm)" || STOCK_DRM=""
    for module in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        if [[ -z "$module" || ! -f "$module" ]]; then
            echo "error: stock nvidia-modeset.ko / nvidia-drm.ko of ${NV_RS_RELEASE} not found (modinfo -n)" >&2
            exit 1
        fi
        nv_rs_check_release "$module" "${NV_RS_RELEASE}"
    done
    if ! nv_rs_check_release "${BRIDGE_KO}" "${NV_RS_RELEASE}"; then
        echo "       rebuild the bridge: make modeset-bridge NV_RS_MODESET_RELEASE=${NV_RS_RELEASE}" >&2
        exit 1
    fi
    # the checkout compiles the release in (nv_rs_desktop_release); the staged core must have been built with it too
    nv_rs_check_core_profile "${STAGE}/nvidia_rs.ko" "${NV_RS_RELEASE}" || exit 1
    # Stage 1 is a driver profile's only entry, and its hook reads the stock modules' dependencies from these files and loads
    # them for this kernel: each must be in its module tree (or built in) before the earlier entries are withdrawn.
    for module in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        nv_rs_stock_deps_installed "${KVER}" "${module}" || exit 1
    done
    # Stage 1 cannot boot the GPU without the release's GSP-RM firmware: checked before the entries are withdrawn
    # (1b), so the operator can install it and run again with the earlier desktop entry still offered.
    MISSING_RELEASE_FW="$(nv_rs_release_fw_missing "${KVER}" "${NV_RS_FORM}" "${NV_RS_RELEASE}")"
    if [ -n "${MISSING_RELEASE_FW}" ]; then
        echo "error: GSP-RM ${NV_RS_RELEASE} firmware not usable under /lib/firmware:${MISSING_RELEASE_FW}" \
            "(installed by the ${NV_RS_RELEASE} driver itself); Stage 1 cannot boot the GPU without it" >&2
        exit 1
    fi
    STOCK_DESC="$(dirname "${STOCK_MODESET}")"
else
    # The bridge Stage 1 loads must be of the 580 form (NV_RS_MODESET_RELEASE 580.x, its MODULE_VERSION): a bridge built
    # for a driver profile (make modeset-bridge NV_RS_MODESET_RELEASE=<release>) shares the output path and refuses
    # the 580 nvidia_rs at boot. Checked on the staged copy, the bytes installed, before anything is changed, as
    # reload_stage1.sh does; the boot hook still checks it against the stock release at each boot.
    # Stage 2 does not load the bridge: with one of another release only Stage 2 is published, and Stage 1 (its entry,
    # and the bridge an earlier install left, which may not go with this core) is withdrawn until a 580 bridge is
    # installed.
    BRIDGE_RELEASE="$(modinfo -F version "${BRIDGE_KO}" 2>/dev/null || true)"
    case "${BRIDGE_RELEASE}" in
        580.*) ;;
        *)
            echo "note: the modeset bridge is built for ${BRIDGE_RELEASE:-an unknown release}, not a 580 release:" \
                "only the Stage 2 entry is published, which does not load it. Rebuild it with make modeset-bridge" \
                "(NV_RS_MODESET_RELEASE unset or 580.x) and run this again for Stage 1." >&2
            PUBLISH_STAGE1=0
            ;;
    esac
    # 580 also installs Stage 2, which loads no stock module: without readable stock modules at their canonical
    # paths, or with a dependency of theirs missing from this kernel's module tree, the install goes on and only the
    # Stage 1 entry refuses at boot, before it changes anything.
    STOCK_MODESET_580="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-modeset)"
    if [ -f "${STOCK_MODESET_580}" ]; then
        STOCK_DESC="$(dirname "${STOCK_MODESET_580}")"
    fi
    for module in nvidia-modeset nvidia-drm; do
        if [ "${PUBLISH_STAGE1}" = 1 ] &&
            ! nv_rs_stock_deps_installed "${KVER}" "$(nv_rs_stock_580_pair_ko "${KVER}" "${module}")" > /dev/null; then
            echo "note: the Stage 1 entry will refuse to load (${module}); Stage 2 does not need it" >&2
        fi
    done
fi
if [ "${PUBLISH_STAGE1}" = 0 ]; then
    kept_modules=()
    for module in "${desktop_modules[@]}"; do
        if [ "$module" != "${BRIDGE_KO}" ]; then
            kept_modules+=("$module")
        fi
    done
    desktop_modules=("${kept_modules[@]}")
fi
# What an entry loads must load together: every nv_rs_* symbol a module imports exported, with the same CRC, by the
# modules loaded before it (tools/check_module_pair.py). Checked on the staged copies, the bytes installed, before
# anything is signed or changed: the bridge and the Stage 2 modules import from the core, nvidia_rs_drm.ko from
# nvidia_rs_modeset.ko as well.
if [ "${PUBLISH_STAGE1}" = 1 ]; then
    nv_rs_check_module_pair "${BRIDGE_KO}" "${STAGE}/nvidia_rs.ko" \
        "the modeset bridge and nvidia_rs.ko this install installs" || exit 1
fi
if [ "${NV_RS_FORM}" = 580 ]; then
    nv_rs_check_module_pair "${STAGE}/nvidia_rs_modeset.ko" "${STAGE}/nvidia_rs.ko" \
        "the Stage 2 nvidia_rs_modeset.ko and nvidia_rs.ko this install installs" || exit 1
    nv_rs_check_module_pair "${STAGE}/nvidia_rs_drm.ko" "${STAGE}/nvidia_rs.ko" \
        "the Stage 2 nvidia_rs_drm.ko and nvidia_rs.ko this install installs (with nvidia_rs_modeset.ko)" \
        "${STAGE}/nvidia_rs_modeset.ko" || exit 1
fi

# What a Stage 1 boot needs besides the release files, checked before any entry is withdrawn (1b) so that the earlier
# desktop entry stays offered while the operator fixes it: the chip's cold-boot ucodes, and the target kernel's image
# and initramfs, which the entries name (Debian/Ubuntu: initrd.img-KVER; the generic path also takes initramfs-KVER.img).
nv_rs_boot_ucode_ok "${KVER}" "${PCI_BDF}" "${NV_RS_RELEASE}" "${REPO_ROOT}" "withdrawing the desktop entries" || exit 1
# the kernel image the entries name (linux ${BOOT_PREFIX}/vmlinuz-KVER)
if [ ! -f "/boot/vmlinuz-${KVER}" ]; then
    echo "error: no kernel image /boot/vmlinuz-${KVER}, which the entries boot" >&2
    exit 1
fi
INITRD=""
INITRD_CANDIDATES=("initrd.img-${KVER}")
if [ "${GRUB_STYLE}" = generic ]; then
    INITRD_CANDIDATES=("initramfs-${KVER}.img" "initrd.img-${KVER}")
fi
for candidate in "${INITRD_CANDIDATES[@]}"; do
    if [ -f "/boot/${candidate}" ]; then
        INITRD="${candidate}"
        break
    fi
done
if [ -z "${INITRD}" ]; then
    echo "error: no initramfs for ${KVER} in /boot (${INITRD_CANDIDATES[*]})" >&2
    exit 1
fi


echo "=== 1. MOK-signing ${#desktop_modules[@]} nvidia_rs modules ==="
# Signing is required (a missing key stops here, before anything changes) unless NV_RS_ALLOW_UNSIGNED=1 on a kernel
# that loads unsigned modules, and no entry that loads these modules enforces signatures: neither the entries this
# install publishes (KERNEL_CMDLINE is written into their linux line as GRUB text, after the image and root= ro,
# which have no quotes) nor those the menu and its source offer now, which load the replaced modules until the menu
# is regenerated.
NV_RS_ENTRY_CMDLINES=("/vmlinuz-${KVER} ro ${KERNEL_CMDLINE}")
nv_rs_add_published_cmdlines || exit 1
if [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ]; then
    nv_rs_unsigned_allowed || exit 1
    echo "note: NV_RS_ALLOW_UNSIGNED=1: the entries load unsigned modules; an entry that enforces signatures" \
        "(module.sig_enforce, lockdown, Secure Boot) refuses them" >&2
fi
# Verify that the staged nvidia_rs.ko supports the effective NVreg_DeviceFile* options from
# modprobe.d and the GRUB entry being published before signing, withdrawing entries, or installing.
nv_rs_check_entry_devfile_compat "${STAGE}/nvidia_rs.ko" "/vmlinuz-${KVER} ro ${KERNEL_CMDLINE}" || exit 1
nv_rs_sign_modules "${REPO_ROOT}" "${desktop_modules[@]}"
# Whether a module an entry loads changes (or a 580 install drops the bridge): the entries are then withdrawn before
# the first module is replaced (1b), so a run stopped between the replacements never leaves an entry that loads a
# mixed set.
SET_CHANGES=0
for module in "${desktop_modules[@]}"; do
    if ! cmp -s -- "$module" "${DEST_DIR}/$(basename -- "$module")"; then
        SET_CHANGES=1
    fi
done
if [ "${PUBLISH_STAGE1}" = 0 ] && [ -e "${DEST_DIR}/nvidia_rs_modeset_bridge.ko" ]; then
    SET_CHANGES=1
fi

# Write to a non-executable temporary file first, which grub-mkconfig skips.
withdraw_entries() { # withdraw_entries all|modules|stage2
    local menu=/etc/grub.d/42_nvidia_rs staged
    staged="$(nv_rs_staged "${menu}")"
    nv_rs_filter_entries "$1" "${NV_RS_FORM}" "${KVER}" < "${menu}" > "${staged}"
    nv_rs_publish "${menu}" 0755
    nv_rs_grub_update
}
# Nothing above changed boot state. From the withdrawal below to the published entries (step 5) the menu offers no
# affected entry, and an interruption there would leave it so (the stock entry 0 still boots): the install runs to its
# end from here.
nv_rs_finish_uninterrupted /run/nvidia-rs-install.log || exit 1
# Signing above changes no boot state, so a missing signing key stops the install before this point.
# Entries an earlier install published keep running its boot hook until this install replaces it, and that hook
# refuses what this install puts in place of a module it shares (it checks the bridge's release; a driver profile's
# hook refuses Stage 2). They are withdrawn from the menu first, before any module, hook or rule changes: if this fails or is
# interrupted the earlier install stays complete, and once it succeeded no menu offers an entry its hook would refuse.
# The published menu is checked too: an interrupted run (or uninstall) may have changed or removed the source without
# regenerating the menu, which then still offers entries the hook installed below would refuse.
published_has() { # published_has PATTERN: the generated menu boots an entry matching PATTERN
    [ -f "${NV_RS_GRUB_CFG}" ] && grep -q "$1" "${NV_RS_GRUB_CFG}"
}
# The hook is global and a driver profile's hook pins the stock modules of the kernel it was written for: for a driver
# profile a hook for another kernel is replaced like one for another release (a 580 hook loads the booted kernel's modules, so a 580
# install for a newer kernel leaves the older kernel's entries published). Without a hook (an interrupted uninstall
# removes it before the menu source and regenerates the menu last) the entries still offered have no known owner:
# they may select another kernel, which the hook installed below refuses, so they are withdrawn the same way
# (nv_rs_entries_withdrawn). A hook that binds another GPU than this install's is withdrawn as well.
if nv_rs_entries_withdrawn "${NV_RS_FORM}" "${NV_RS_RELEASE}" "${KVER}" "${PCI_BDF}"; then
    if [ -f "${NV_RS_BOOT_HOOK}" ]; then
        HOOK_DESC="the installed boot hook (${HOOK_FORM} ${HOOK_VER}, kernel ${HOOK_KVER:-?}, GPU ${HOOK_TARGET:-?})"
    else
        HOOK_DESC="no installed boot hook"
    fi
    if [ -f /etc/grub.d/42_nvidia_rs ]; then
        echo "=== 1b. Withdrawing the nvidia_rs entries from the GRUB menu (${HOOK_DESC}) ==="
        withdraw_entries all
    elif published_has "nv_rs_desktop="; then
        echo "=== 1b. Regenerating the GRUB menu without the nvidia_rs entries (${HOOK_DESC}) ==="
        nv_rs_grub_update
    fi
elif [ "${SET_CHANGES}" = 1 ] ||
    { [ "${PUBLISH_STAGE1}" = 0 ] && { published_has "nv_rs_desktop=stage1" ||
        { [ -f /etc/grub.d/42_nvidia_rs ] && grep -q "^menuentry '.* (Stage 1)'" /etc/grub.d/42_nvidia_rs; }; }; }; then
    # The same hook, but other modules: an entry offered while they are replaced one by one would load a mixed set
    # (a new core with the earlier bridge, or a Stage 2 pair of two generations, which the KMS handshake refuses).
    if [ -f /etc/grub.d/42_nvidia_rs ]; then
        echo "=== 1b. Withdrawing the nvidia_rs entries from the GRUB menu (their modules change) ==="
        withdraw_entries modules
    elif published_has "nv_rs_desktop="; then
        echo "=== 1b. Regenerating the GRUB menu without the nvidia_rs entries (their modules change) ==="
        nv_rs_grub_update
    fi
elif [ "${NV_RS_FORM}" != 580 ]; then
    if [ -f /etc/grub.d/42_nvidia_rs ] && grep -q "^menuentry '.* (Stage 2)'" /etc/grub.d/42_nvidia_rs; then
        echo "=== 1b. Withdrawing the 580 Stage 2 entry from the GRUB menu ==="
        withdraw_entries stage2
    elif published_has "nv_rs_desktop=stage2"; then
        # The source no longer offers Stage 2 (withdrawn or removed by an interrupted run) but the menu still does.
        echo "=== 1b. Regenerating the GRUB menu without the stale Stage 2 entry ==="
        nv_rs_grub_update
    fi
fi

# The withdrawn menu reaches the disk before the first module is replaced: a power loss between the replacements
# then boots a menu that offers no entry loading them (/boot may be another file system than the module tree).
sync
echo "=== 2. Installing signed modules to ${DEST_DIR} (stock ${STOCK_DESC} untouched) ==="
install -d -m 0755 "${DEST_DIR}"
# Each module is written beside its installed copy first (nv_rs_staged: .NAME.new, which neither depmod nor modprobe
# takes for a module), then each is renamed over it: a failed write leaves the installed set as it was, and what an
# interruption between the renames leaves (signals are ignored from 1b on; a crash or a power loss) no entry offers.
for module in "${desktop_modules[@]}"; do
    install -m 0644 "$module" "$(nv_rs_staged "${DEST_DIR}/$(basename -- "$module")")"
done
for module in "${desktop_modules[@]}"; do
    nv_rs_publish "${DEST_DIR}/$(basename -- "$module")" 0644
done
depmod -a "${KVER}"

echo "=== 3. Installing udev policy helper and rules (/etc/udev/rules.d/72-nvidia-rs.rules) ==="
[ -d /usr/local/sbin ] || install -d -m 0755 /usr/local/sbin
UDEV_POLICY_TMP="/usr/local/sbin/.nvidia-rs-devnode-policy.tmp.$$"
if ! {
    cat <<'UDEV_HELPER'
#!/usr/bin/env bash
# udev IMPORT{program} helper for /etc/udev/rules.d/72-nvidia-rs.rules.
set -euo pipefail
UDEV_HELPER
    declare -f nv_rs_is_u32_dec nv_rs_load_devnode_policy_sysfs nv_rs_udev_devnode_policy
    cat <<'UDEV_HELPER'
nv_rs_udev_devnode_policy
UDEV_HELPER
} > "${UDEV_POLICY_TMP}" \
    || ! chmod 0755 "${UDEV_POLICY_TMP}" \
    || ! mv -f "${UDEV_POLICY_TMP}" /usr/local/sbin/nvidia-rs-devnode-policy; then
    rm -f "${UDEV_POLICY_TMP}" 2>/dev/null || true
    echo "error: failed to install /usr/local/sbin/nvidia-rs-devnode-policy" >&2
    exit 1
fi

cat > /etc/udev/rules.d/72-nvidia-rs.rules <<'EOF'
# nvidia_rs desktop device policy, symlinks, and logind/switcheroo seat tags.
# Matches stock 71-nvidia.rules & 30-discrete-gpu.rules for DRIVERS=="nvidia_rs".
# Apply NVreg_DeviceFile{UID,GID,Mode} (when Mode != 0) on device add at priority 72 so udev
# evaluates all later admin rules (73-..99-*.rules) before touching the node once;
# covers boot, install-time refresh, reload, and subsequent PCI rebinds.
ACTION!="add", GOTO="nv_rs_devnode_policy_end"
SUBSYSTEM=="nvidia-rs-compat", KERNEL=="nvidiactl|nvidia[0-9]*", GOTO="nv_rs_devnode_policy_apply"
SUBSYSTEM=="misc", KERNEL=="nvidia-rs-rmapi-ctl|nvidia-rs-rmapi-gpu[0-9]*|nvidia-rs-uvm|nvidia-rs-modeset|nvidia-modeset", GOTO="nv_rs_devnode_policy_apply"
GOTO="nv_rs_devnode_policy_end"
LABEL="nv_rs_devnode_policy_apply"
ENV{NV_RS_DEVFILE_APPLY}="", ENV{NV_RS_DEVFILE_UID}="", ENV{NV_RS_DEVFILE_GID}="", ENV{NV_RS_DEVFILE_MODE}=""
IMPORT{program}="/usr/local/sbin/nvidia-rs-devnode-policy"
ENV{NV_RS_DEVFILE_APPLY}=="1", OWNER="$env{NV_RS_DEVFILE_UID}", GROUP="$env{NV_RS_DEVFILE_GID}", MODE="$env{NV_RS_DEVFILE_MODE}"
LABEL="nv_rs_devnode_policy_end"
KERNEL=="nvidia-rs-uvm", SYMLINK+="nvidia-uvm"
KERNEL=="nvidia-rs-modeset", SYMLINK+="nvidia-modeset"
SUBSYSTEM=="drm", KERNEL=="card[0-9]*", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="master-of-seat", TAG+="switcheroo-discrete-gpu"
SUBSYSTEM=="drm", KERNEL=="renderD[0-9]*", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="switcheroo-discrete-gpu"
SUBSYSTEM=="pci", DRIVERS=="nvidia_rs", TAG+="seat", TAG+="switcheroo-discrete-gpu"
EOF
chmod 0644 /etc/udev/rules.d/72-nvidia-rs.rules
udevadm control --reload-rules
if [ -d /sys/module/nvidia_rs ]; then
    # Apply the newly installed 72-nvidia-rs.rules (and any later admin rules) to already-existing
    # nvidia_rs devices without broad misc triggers or chmod 0000 windows on live nodes in use.
    udevadm trigger --action=add \
        --subsystem-match=nvidia-rs-compat \
        --sysname-match='nvidiactl' \
        --sysname-match='nvidia[0-9]*' || true
    udevadm trigger --action=add \
        --subsystem-match=misc \
        --sysname-match='nvidia-rs-rmapi-ctl' \
        --sysname-match='nvidia-rs-rmapi-gpu[0-9]*' \
        --sysname-match='nvidia-rs-uvm' \
        --sysname-match='nvidia-rs-modeset' \
        --sysname-match='nvidia-modeset' || true
    udevadm settle --timeout=10 || true
fi

echo "=== 4. Installing early boot loader (/usr/local/sbin/nvidia-rs-boot.sh, started by ${INIT_SYSTEM}) ==="
{
    cat <<'EOF'
#!/usr/bin/env bash
set -euo pipefail

STAGE=""
for tok in $(cat /proc/cmdline); do
    case "$tok" in
        nv_rs_desktop=stage1) STAGE="stage1" ;;
        nv_rs_desktop=stage2) STAGE="stage2" ;;
        nv_rs_desktop=*) STAGE="${tok#nv_rs_desktop=}" ;;
    esac
done

case "$STAGE" in
    "") exit 0 ;;
    stage1|stage2) ;;
    *) echo "nvidia-rs-boot: unknown stage '$STAGE'" >&2; exit 1 ;;
esac

KVER="$(uname -r)"
MOD_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
EOF
    printf 'PCI_BDF=%q\nFORM=%q\nINSTALL_KVER=%q\n' "${PCI_BDF}" "${NV_RS_FORM}" "${KVER}"
    # the shared rules, copied from tools/desktop_release.sh
    declare -f nv_rs_release_args nv_rs_stock_deps nv_rs_load_stock_deps
    if [ "${NV_RS_FORM}" = 580 ]; then
        declare -f nv_rs_stock_580_ko nv_rs_stock_580_pair_ko nv_rs_fw_suffixes fw_file_exists nv_rs_gsp_image_present
        cat <<'EOF'
if [ "$STAGE" = "stage2" ]; then
    STOCK_MODESET="$(nv_rs_stock_580_ko "$KVER" nvidia-modeset)"
    STOCK_DRM=""
else
    STOCK_MODESET="$(nv_rs_stock_580_pair_ko "$KVER" nvidia-modeset)"
    STOCK_DRM="$(nv_rs_stock_580_pair_ko "$KVER" nvidia-drm)"
fi
DRIVER_VER="$(modinfo -F version "$STOCK_MODESET" 2>/dev/null || echo 580.178.04)"
if [ "$STAGE" = "stage2" ] && [ "$DRIVER_VER" != "580.178.04" ]; then
    # Stage 2 does not load stock nvidia-modeset.ko; do not let a server-layout
    # stock module pin a 580.x version whose target-GPU GSP-RM image is absent
    # when the default 580.178.04 image is installed in any firmware store.
    GSP_RC=0
    nv_rs_gsp_image_present "${KVER}" "${DRIVER_VER}" "${PCI_BDF}" || GSP_RC=$?
    if [ "${GSP_RC}" -eq 1 ] && \
       nv_rs_gsp_image_present "${KVER}" "580.178.04" "${PCI_BDF}"; then
        DRIVER_VER="580.178.04"
    fi
fi
# the dependencies are read from the canonical files Stage 1 loads
DEPS_MODESET="$STOCK_MODESET"
DEPS_DRM="$STOCK_DRM"
EOF
    else
        declare -f nv_rs_check_release
        printf 'STOCK_MODESET=%q\nSTOCK_DRM=%q\nDRIVER_VER=%q\n' "${STOCK_MODESET}" "${STOCK_DRM}" "${NV_RS_RELEASE}"
        cat <<'EOF'
# the dependencies are read from the files Stage 1 loads (as modinfo resolved them at install)
DEPS_MODESET="$STOCK_MODESET"
DEPS_DRM="$STOCK_DRM"
# The stock modules above were built for INSTALL_KVER: load nothing in another kernel.
if [ "$KVER" != "$INSTALL_KVER" ]; then
    echo "nvidia-rs-boot: this hook is for kernel ${INSTALL_KVER}, not ${KVER}; run install_desktop_boot.sh there" >&2
    exit 1
fi
if [ "$STAGE" = "stage2" ]; then
    echo "nvidia-rs-boot: Stage 2 (nvidia_rs_modeset.ko) is 580-only; this install is for ${DRIVER_VER}" >&2
    exit 1
fi
# Load nothing unless the stock modules and the bridge are still this release (no driver update since install).
for ko in "$STOCK_MODESET" "$STOCK_DRM" "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"; do
    nv_rs_check_release "$ko" "$DRIVER_VER" || exit 1
done
EOF
    fi
    cat <<'EOF'
read -r -a RELEASE_ARGS <<< "$(nv_rs_release_args "$FORM" "$DRIVER_VER")"
EOF
    declare -f nv_rs_kernel_params nv_rs_is_u32_dec nv_rs_parse_u32_any nv_rs_split_option_tokens nv_rs_record_devfile_opt nv_rs_parse_modprobe_conf_file nv_rs_collect_configured_devfile_args nv_rs_devfile_args_are_defaults nv_rs_ko_has_params nv_rs_filter_devfile_args_for_ko nv_rs_filter_configured_devfile_args nv_rs_filter_loaded_devfile_args nv_rs_load_devnode_policy_sysfs nv_rs_load_devnode_policy nv_rs_apply_devnode_policy
    cat <<'EOF'
# Validate configured NVreg_DeviceFile* options (and installed/loaded module support) before
# loading dependencies or writing the runtime stock-module mask.
nv_rs_collect_configured_devfile_args
if [ ! -d /sys/module/nvidia_rs ]; then
    nv_rs_filter_configured_devfile_args "${MOD_DIR}/nvidia_rs.ko"
else
    nv_rs_filter_loaded_devfile_args
fi

# Stage 1's stock-module dependencies are looked up and loaded before anything else is changed: a failure leaves
# this boot without the module mask and without nvidia_rs or the bridge.
if [ "$STAGE" = "stage1" ]; then
    nv_rs_load_stock_deps "$DEPS_MODESET"
    nv_rs_load_stock_deps "$DEPS_DRM"
fi

# Prevent nvidia-modprobe / udev from triggering stock nvidia*.ko during desktop startup.
mkdir -p /run/modprobe.d
if [ "$STAGE" = "stage2" ]; then
    cat > /run/modprobe.d/nvidia-rs-mask.conf <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
install nvidia_modeset /bin/true
install nvidia_drm /bin/true
MASK
else
    cat > /run/modprobe.d/nvidia-rs-mask.conf <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
MASK
fi

modprobe drm_ttm_helper || true
modprobe video || true

if [ ! -d /sys/module/nvidia_rs ]; then
    # uvm_sysfs_compat: libcuda needs /sys/module/nvidia_uvm/initstate for the built-in UVM (cuInit 999 without it)
    insmod "${MOD_DIR}/nvidia_rs.ko" \
        compat_chardev_major=1 \
        uvm_sysfs_compat=1 \
        pci_target="${PCI_BDF}" \
        runtime_engines=1 \
        "${RELEASE_ARGS[@]}" \
        "${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"
else
    check_nvidia_rs_param() {
        local param="$1" expected="$2" pfile="/sys/module/nvidia_rs/parameters/$1" actual
        if [ ! -r "${pfile}" ]; then
            echo "nvidia-rs-boot: cannot read loaded nvidia_rs parameter '${param}' (${pfile})" >&2
            exit 1
        fi
        actual="$(cat "${pfile}")"
        if [ "${expected}" = "__BOOL_TRUE__" ]; then
            case "${actual}" in
                Y|1) return 0 ;;
            esac
            echo "nvidia-rs-boot: loaded nvidia_rs parameter ${param}='${actual}' does not match expected enabled (Y/1)" >&2
            exit 1
        elif [ "${actual}" != "${expected}" ]; then
            echo "nvidia-rs-boot: loaded nvidia_rs parameter ${param}='${actual}' does not match expected '${expected}'" >&2
            exit 1
        fi
    }
    check_nvidia_rs_param compat_chardev_major __BOOL_TRUE__
    # Stage 1's CUDA needs it (stock libcuda with the built-in UVM); Stage 2 runs without it, as before this check
    if [ "$STAGE" = "stage1" ]; then
        check_nvidia_rs_param uvm_sysfs_compat __BOOL_TRUE__
    fi
    check_nvidia_rs_param pci_target "${PCI_BDF}"
    check_nvidia_rs_param runtime_engines __BOOL_TRUE__
    for arg in "${RELEASE_ARGS[@]}" "${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"; do
        check_nvidia_rs_param "${arg%%=*}" "${arg#*=}"
    done
fi

if [ ! -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    echo "${PCI_BDF}" > /sys/bus/pci/drivers/nvidia_rs/bind 2>/dev/null || true
fi
if [ ! -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    echo "nvidia-rs-boot: failed to bind ${PCI_BDF} to nvidia_rs" >&2
    exit 1
fi

# Wait for udev (72-nvidia-rs.rules + admin rules) to process newly registered nvidia_rs nodes.
if command -v udevadm >/dev/null 2>&1; then
    udevadm settle --timeout=10 || true
fi
if [ -e /dev/nvidia-rs-uvm ] && [ ! -e /dev/nvidia-uvm ]; then
    ln -sf nvidia-rs-uvm /dev/nvidia-uvm
fi

if [ "$STAGE" = "stage1" ]; then
    insmod "${MOD_DIR}/nvidia_rs_modeset_bridge.ko"
    insmod "$STOCK_MODESET"
    if [ ! -e /dev/nvidia-modeset ] && [ ! -L /dev/nvidia-modeset ]; then
        nv_rs_load_devnode_policy
        mknod -m 0000 /dev/nvidia-modeset c 195 254
        nv_rs_apply_devnode_policy /dev/nvidia-modeset
    fi
    insmod "$STOCK_DRM" modeset=1
elif [ "$STAGE" = "stage2" ]; then
    insmod "${MOD_DIR}/nvidia_rs_modeset.ko"
    if command -v udevadm >/dev/null 2>&1; then
        udevadm settle --timeout=10 || true
    fi
    if [ -e /dev/nvidia-rs-modeset ] && [ ! -e /dev/nvidia-modeset ]; then
        ln -sf nvidia-rs-modeset /dev/nvidia-modeset
    fi
    insmod "${MOD_DIR}/nvidia_rs_drm.ko" modeset=1 compat_drm_name=1
else
    echo "nvidia-rs-boot: unknown stage '$STAGE'" >&2
    exit 1
fi

udevadm trigger --subsystem-match=drm --action=add || true
udevadm settle --timeout=10 || true
EOF
} > "$(nv_rs_staged /usr/local/sbin/nvidia-rs-boot.sh)"
nv_rs_publish /usr/local/sbin/nvidia-rs-boot.sh 0755

if [ "${INIT_SYSTEM}" = runit ]; then
    # A core service of its own (tools/desktop_release.sh, NV_RS_RUNIT_HOOK), sourced by runit stage 1 before stage 2
    # starts the display manager. The hook does nothing without nv_rs_desktop= on the kernel command line; a refusal
    # is reported on the console, and this boot then has no NVIDIA driver (the stock modules are blacklisted).
    cat > "$(nv_rs_staged "${NV_RS_RUNIT_HOOK}")" <<'EOF'
# nvidia-rs-boot (tools/install_desktop_boot.sh): sourced by runit stage 1 (/etc/runit/1).
if [ -x /usr/local/sbin/nvidia-rs-boot.sh ]; then
    /usr/local/sbin/nvidia-rs-boot.sh ||
        echo "nvidia-rs-boot: failed (status $?); no NVIDIA driver in this boot, start the stock entry" >&2
fi
EOF
    nv_rs_publish "${NV_RS_RUNIT_HOOK}" 0644
else
cat > /etc/systemd/system/nvidia-rs-boot.service <<'EOF'
[Unit]
Description=Load nvidia_rs desktop driver stack (conditioned on nv_rs_desktop kernel cmdline)
ConditionKernelCommandLine=nv_rs_desktop
DefaultDependencies=no
After=local-fs.target systemd-udev-settle.service
Before=display-manager.service gdm3.service systemd-logind.service multi-user.target

[Service]
Type=oneshot
RemainAfterExit=yes
ExecStart=/usr/local/sbin/nvidia-rs-boot.sh

[Install]
WantedBy=multi-user.target
EOF
chmod 0644 /etc/systemd/system/nvidia-rs-boot.service
systemctl daemon-reload
systemctl enable nvidia-rs-boot.service
fi

# The modules, their index, the hook and the rules reach the disk before an entry that loads them is published: a
# power loss after the menu was written would otherwise boot that entry into what was still only in the page cache.
sync
echo "=== 5. Installing GRUB entries (/etc/grub.d/42_nvidia_rs) ==="
if [ "${GRUB_STYLE}" = debian ]; then
install -d -m 0755 /etc/default/grub.d
cat > /etc/default/grub.d/42-nvidia-rs-saved.cfg <<'EOF'
# Keep entry 0 (stock Ubuntu + stock nvidia) as permanent default while allowing
# one-shot `sudo grub-reboot "Ubuntu — nvidia_rs Desktop (Stage 1|2)"`.
GRUB_DEFAULT=saved
GRUB_SAVEDEFAULT=false
EOF
chmod 0644 /etc/default/grub.d/42-nvidia-rs-saved.cfg
fi

ROOT_UUID="$(findmnt -no UUID /)"
BOOT_UUID="$(findmnt -no UUID --target /boot)"
BOOT_MNT="$(findmnt -no TARGET --target /boot)"
if [ "${BOOT_MNT}" = "/boot" ]; then
    BOOT_PREFIX=""
else
    BOOT_PREFIX="/boot"
fi
GRUB_DIST="Ubuntu"
if [ "${GRUB_STYLE}" = generic ]; then
    # shellcheck disable=SC1091
    GRUB_DIST="$(set +u; . /etc/default/grub >&2; printf '%s' "${GRUB_DISTRIBUTOR:-Linux}")"
    # the partition map and file system modules of /boot, as grub-mkconfig's 10_linux loads them
    GRUB_INSMODS=""
    for partmap in $(grub-probe --target=partmap /boot); do
        GRUB_INSMODS="${GRUB_INSMODS}	insmod part_${partmap}
"
    done
    GRUB_INSMODS="${GRUB_INSMODS}	insmod $(grub-probe --target=fs /boot)"
fi
STAGE_CMDLINE="modprobe.blacklist=nvidia,nvidia_drm,nvidia_modeset,nvidia_uvm"

grub_entry() { # grub_entry N: the menu entry for Stage N
    if [ "${GRUB_STYLE}" = generic ]; then
        cat <<EOF
menuentry '${GRUB_DIST} — nvidia_rs Desktop (Stage $1)' --class gnu-linux --class gnu --class os {
	load_video
	set gfxpayload=keep
	insmod gzio
${GRUB_INSMODS}
	search --no-floppy --fs-uuid --set=root ${BOOT_UUID}
	linux	${BOOT_PREFIX}/vmlinuz-${KVER} root=UUID=${ROOT_UUID} ro ${KERNEL_CMDLINE} ${STAGE_CMDLINE} nv_rs_desktop=stage$1
	initrd	${BOOT_PREFIX}/${INITRD}
}
EOF
        return
    fi
    cat <<EOF
menuentry 'Ubuntu — nvidia_rs Desktop (Stage $1)' --class ubuntu --class gnu-linux --class gnu --class os {
	recordfail
	load_video
	set gfxpayload=\$linux_gfx_mode
	insmod gzio
	if [ x\$grub_platform = xxen ]; then insmod xzio; insmod lzopio; fi
	insmod part_gpt
	insmod ext2
	search --no-floppy --fs-uuid --set=root ${BOOT_UUID}
	linux	${BOOT_PREFIX}/vmlinuz-${KVER} root=UUID=${ROOT_UUID} ro ${KERNEL_CMDLINE} ${STAGE_CMDLINE} nv_rs_desktop=stage$1
	initrd	${BOOT_PREFIX}/${INITRD}
}
EOF
}
{
    cat <<'EOF'
#!/bin/sh
exec tail -n +3 $0
# Managed by tools/install_desktop_boot.sh — do not edit manually.
EOF
    if [ "${PUBLISH_STAGE1}" = 1 ]; then
        grub_entry 1
    fi
    if [ "${NV_RS_FORM}" = 580 ]; then
        if [ "${PUBLISH_STAGE1}" = 1 ]; then
            echo ""
        fi
        grub_entry 2
    fi
} > "$(nv_rs_staged /etc/grub.d/42_nvidia_rs)"
nv_rs_publish /etc/grub.d/42_nvidia_rs 0755

nv_rs_grub_update
if [ "${GRUB_STYLE}" = debian ]; then
    grub-set-default 0
fi
if [ "${NV_RS_FORM}" != 580 ]; then
    # No Stage 2 modules from an earlier 580 install next to a Stage 1 of another release. Its menu entry was withdrawn
    # in step 0, before anything else changed; the modules go only now, after the menu was regenerated again.
    for module in "${STAGE2_MODULES[@]}"; do
        rm -f -- "${DEST_DIR}/${module}.ko"
    done
    depmod -a "${KVER}"
fi
if [ "${PUBLISH_STAGE1}" = 0 ]; then
    # Nor the bridge of an earlier install beside a core it may not go with: the Stage 1 entry that loaded it is gone.
    # A Stage 1 session that runs that bridge still reloads with it (reload_stage1.sh puts the running bridge back
    # when a teardown fails, and refuses to tear down without it): the running build is kept for this boot where
    # reload_stage1.sh also looks (NV_RS_RUNNING_BRIDGE), unless a copy of it is already there.
    BRIDGE_INSTALLED="${DEST_DIR}/nvidia_rs_modeset_bridge.ko"
    if [ -f "${BRIDGE_INSTALLED}" ] && nv_rs_module_runs_file nvidia_rs_modeset_bridge "${BRIDGE_INSTALLED}" &&
        ! { [ -f "${NV_RS_RUNNING_BRIDGE}" ] &&
            nv_rs_module_runs_file nvidia_rs_modeset_bridge "${NV_RS_RUNNING_BRIDGE}"; }; then
        if cp -- "${BRIDGE_INSTALLED}" "${NV_RS_RUNNING_BRIDGE}.new" &&
            mv -f -- "${NV_RS_RUNNING_BRIDGE}.new" "${NV_RS_RUNNING_BRIDGE}"; then
            echo "note: the running Stage 1 bridge is kept in ${NV_RS_RUNNING_BRIDGE} for this boot; the next boot" \
                "offers no Stage 1 entry until a 580 bridge is installed" >&2
        else
            rm -f -- "${NV_RS_RUNNING_BRIDGE}.new"
            echo "warning: cannot keep the running Stage 1 bridge in ${NV_RS_RUNNING_BRIDGE}: reload_stage1.sh" \
                "refuses to reload this session; reboot (into Stage 2 or the stock entry) first" >&2
        fi
    fi
    rm -f -- "${BRIDGE_INSTALLED}"
    depmod -a "${KVER}"
fi

echo "=== 6. Verifying GRUB menu entries (entry 0 must remain stock ${GRUB_DIST}) ==="
grep -E "^menuentry " "${NV_RS_GRUB_CFG}" | nl -v 0
echo ""
echo "Installed cleanly for driver ${NV_RS_RELEASE}. Permanent default remains entry 0 (stock ${GRUB_DIST} + stock nvidia)."
if [ "${GRUB_STYLE}" = generic ]; then
    # GRUB clears a grub-reboot entry from inside GRUB (save_env); whether that works depends on the file system
    # of /boot/grub. Picking the entry by hand never writes grubenv and falls back to entry 0 on the next boot.
    if [ "${PUBLISH_STAGE1}" = 1 ]; then
        echo "To boot into nvidia_rs Stage 1 once, pick it in the GRUB menu at the next boot:"
        echo "  '${GRUB_DIST} — nvidia_rs Desktop (Stage 1)'"
    fi
    if [ "${NV_RS_FORM}" = 580 ]; then
        echo "  Stage 2 (zero stock modules): '${GRUB_DIST} — nvidia_rs Desktop (Stage 2)'"
    fi
else
    if [ "${PUBLISH_STAGE1}" = 1 ]; then
        echo "To boot once into nvidia_rs Stage 1:"
        echo "  sudo grub-reboot 'Ubuntu — nvidia_rs Desktop (Stage 1)'"
    fi
    if [ "${NV_RS_FORM}" = 580 ]; then
        echo "To boot once into nvidia_rs Stage 2 (zero stock modules):"
        echo "  sudo grub-reboot 'Ubuntu — nvidia_rs Desktop (Stage 2)'"
    fi
fi
if [ "${PUBLISH_STAGE1}" = 0 ]; then
    echo "No Stage 1 entry: the modeset bridge is built for ${BRIDGE_RELEASE:-an unknown release}, not 580 (make modeset-bridge, then run this again)."
fi
if [ "${NV_RS_FORM}" != 580 ]; then
    echo "No Stage 2 entry: Stage 2 (own nvidia_rs_modeset.ko) is 580-only (NV_RS_DRIVER_VERSION=580.178.04 installs the 580 stack instead)."
fi
