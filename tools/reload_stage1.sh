#!/usr/bin/env bash
# Safely reload Stage 1 live desktop stack:
#   nvidia_rs.ko + nvidia_rs_modeset_bridge.ko + stock nvidia-modeset.ko + stock nvidia-drm.ko
# for the installed driver release (tools/desktop_release.sh: 580.x or a compiled-in driver profile's release such as
# 615.71.09; NV_RS_DRIVER_VERSION overrides). For a driver profile build the bridge with
# `make modeset-bridge NV_RS_MODESET_RELEASE=<release>`.
# Run from an SSH session (stopping the display manager ends any active graphical session): gdm3 under systemd,
# the enabled display manager service under runit (tools/desktop_release.sh, nv_rs_dm_service).
# The replacements must be signed with a MOK key (MOK_KEY/MOK_CERT or the usual locations, tools/sign_modules.sh).
# On a machine without Secure Boot, module.sig_enforce or lockdown, NV_RS_ALLOW_UNSIGNED=1 accepts unsigned modules,
# unless a published boot entry that loads the installed modules enforces signatures on its command line.
# NV_RS_EXTRA_ARGS adds diagnostic switches to the nvidia_rs load, split at blanks and newlines (for example
# NV_RS_EXTRA_ARGS="gsp_route_trace=1" for the GSP route trace from the first open). Only the switches in
# RS_EXTRA_ALLOWED below are taken, each as name=value with the values listed there (booleans 0, 1, Y or N; the UVM
# fault service only its documented modes), so the load cannot fail on them: the trace switches leave the release,
# the GPU path and the hardware the script prepared alone, the UVM pair (uvm_kchan=1 uvm_r620_faults=2) only adds
# the UVM kernel channel and the replayable fault service after GSP-RM is up. Each switch must be a parameter of the
# nvidia_rs.ko being loaded, and uvm_r620_faults=2 needs uvm_kchan=1 as the last word of each name leaves them.
# Anything else is refused before anything is torn down.
# Exit status: 0 the reload completed. A failure before the teardown changes nothing and exits 1. A failure after it
# restores the removed modules and exits 1 when the stack (and a display manager that was running) is back, 2 when the
# stack is incomplete, 3 when the stack is back but the display manager did not start. A completed load whose display
# manager does not start exits 3 as well.
set -euo pipefail

if [ "$(id -u)" -ne 0 ]; then
    echo "error: run with sudo: sudo bash $0" >&2
    exit 1
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
KVER="$(uname -r)"
MOD_DIR="/lib/modules/${KVER}/updates/nvidia-rs"
PCI_BDF="${NV_RS_PCI_TARGET:-0000:01:00.0}"
# shellcheck source=tools/desktop_release.sh
. "${REPO_ROOT}/tools/desktop_release.sh"
nv_rs_desktop_lock || exit 1
nv_rs_desktop_release "${KVER}"
if [ "${NV_RS_FORM}" = 580 ]; then
    STOCK_MODESET="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-modeset)"
    STOCK_DRM="$(nv_rs_stock_580_pair_ko "${KVER}" nvidia-drm)"
    STOCK_MODESET_DIR="$(basename -- "$(dirname -- "${STOCK_MODESET}")")"
    STOCK_DRM_DIR="$(basename -- "$(dirname -- "${STOCK_DRM}")")"
    # the dependencies are read from the canonical files this reload loads
    DEPS_MODESET="${STOCK_MODESET}"
    DEPS_DRM="${STOCK_DRM}"
else
    # Loaded by path (insmod; modprobe would pull in the stock nvidia.ko through `depends: video,nvidia`).
    # Refuse before any teardown unless both are this release.
    DRIVER_VER="${NV_RS_RELEASE}"
    STOCK_MODESET="$(nv_rs_stock_ko "${KVER}" nvidia-modeset)" || STOCK_MODESET=""
    STOCK_DRM="$(nv_rs_stock_ko "${KVER}" nvidia-drm)" || STOCK_DRM=""
fi
# Everything this reload checks, signs, installs and loads is a private copy made here, before any check: the desktop
# lock keeps the other desktop scripts out, not the package manager or a build, and a file replaced or removed after
# this point must change neither what was checked nor what is installed, loaded or restored. nvidia_rs.ko and the
# bridge come from the repository build when present (they replace the installed ones), else from the installed ones.
STAGE="$(mktemp -d /run/nvidia-rs-reload.XXXXXX)"
# The copies written beside the installed modules (nv_rs_staged) go on every exit too: a failed write must not leave a
# finished copy filling the modules' filesystem. The previous nvidia_rs.ko nv_rs_publish_pair keeps (nv_rs_pair_keep)
# is not one of them: it goes only once the installed pair is whole again, which nv_rs_publish_pair sees to. The
# desktop lock is held until the trap has run.
# Set the path before installing the trap: even early failures must ignore an inherited cleanup path.
trap 'rm -f -- "$(nv_rs_staged "${MOD_DIR}/nvidia_rs.ko")" "$(nv_rs_staged "${MOD_DIR}/nvidia_rs_modeset_bridge.ko")" \
    "${NV_RS_RUNNING_BRIDGE}.new"
    rm -rf -- "${STAGE}"; nv_rs_show_log' EXIT
stage_module() { # stage_module SRC [NAME]: prints the private copy's path (NAME, else SRC's); fails when SRC is
    # missing or cannot be copied
    local name="${2:-$(basename -- "$1")}"
    if [ -z "$1" ] || [ ! -f "$1" ] || ! cp -- "$1" "${STAGE}/${name}"; then
        echo "error: cannot copy ${1:-a required module}; nothing was replaced or torn down" >&2
        return 1
    fi
    printf '%s\n' "${STAGE}/${name}"
}
repo_or_installed() { # repo_or_installed REPO_PATH NAME
    if [ -f "$1" ]; then printf '%s\n' "$1"; else printf '%s\n' "${MOD_DIR}/$2"; fi
}
# The bridge this reload installs: the repository build's, else the installed one.
BRIDGE_SRC="$(repo_or_installed "${REPO_ROOT}/kernel-open/modeset_bridge/nvidia_rs_modeset_bridge.ko" \
    nvidia_rs_modeset_bridge.ko)"
# The installed nvidia_rs.ko, or, when an earlier publication left the installed pair apart (its putting back failed,
# or it was stopped between the two renames), the nvidia_rs.ko nv_rs_publish_pair kept beside it when that one goes
# with the bridge this reload installs and the installed one does not: a reload without a repository core then
# installs a whole pair rather than refusing the files at the pair check below. Both are checked against that bridge,
# so a repository bridge that goes with the installed core keeps it. Only a mismatch (checker exit 1) selects the kept
# one: an installed core that cannot be read (exit 2) is no evidence the pair is apart, and publication refuses it
# anyway.
KEPT_RS_KO="$(nv_rs_pair_keep "${MOD_DIR}/nvidia_rs.ko")"
RS_FROM_KEPT=0
if [ ! -f "${REPO_ROOT}/kernel-open/nvidia_rs.ko" ] && [ -f "${KEPT_RS_KO}" ] && [ -f "${BRIDGE_SRC}" ] &&
    { nv_rs_core_goes_with "${BRIDGE_SRC}" "${MOD_DIR}/nvidia_rs.ko"; [ "$?" -eq 1 ]; } &&
    nv_rs_core_goes_with "${BRIDGE_SRC}" "${KEPT_RS_KO}"; then
    RS_FROM_KEPT=1
    RS_KO="$(stage_module "${KEPT_RS_KO}" nvidia_rs.ko)" || exit 1
else
    RS_KO="$(stage_module "$(repo_or_installed "${REPO_ROOT}/kernel-open/nvidia_rs.ko" nvidia_rs.ko)")" || exit 1
fi
BRIDGE_KO="$(stage_module "${BRIDGE_SRC}")" || exit 1
# A teardown that fails while the old nvidia_rs.ko is still loaded restores the removed bridge on that old core, which
# the bridge this reload installs need not load against: the installed bridge, the one the running core was loaded
# with (by the boot hook or the previous reload), is kept for that case.
OLD_BRIDGE_KO=""
if [ -f "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" ]; then
    OLD_BRIDGE_KO="${STAGE}/running/nvidia_rs_modeset_bridge.ko"
    if ! mkdir -- "${STAGE}/running" || ! cp -- "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" "${OLD_BRIDGE_KO}"; then
        echo "error: cannot copy ${MOD_DIR}/nvidia_rs_modeset_bridge.ko; nothing was replaced or torn down" >&2
        exit 1
    fi
fi
# A teardown that failed after the pair was replaced and then put the old core's own bridge back left that bridge
# running beside a newer installed one: its copy is kept in /run (NV_RS_RUNNING_BRIDGE, gone at the next boot, as the
# running modules are), so the next reload still holds the bridge it would restore.
if [ -d /sys/module/nvidia_rs_modeset_bridge ] && [ -f "${NV_RS_RUNNING_BRIDGE}" ] &&
    { [ -z "${OLD_BRIDGE_KO}" ] || ! nv_rs_module_runs_file nvidia_rs_modeset_bridge "${OLD_BRIDGE_KO}"; } &&
    nv_rs_module_runs_file nvidia_rs_modeset_bridge "${NV_RS_RUNNING_BRIDGE}"; then
    OLD_BRIDGE_KO="${STAGE}/running/nvidia_rs_modeset_bridge.ko"
    if ! mkdir -p -- "${STAGE}/running" || ! cp -- "${NV_RS_RUNNING_BRIDGE}" "${OLD_BRIDGE_KO}"; then
        echo "error: cannot copy ${NV_RS_RUNNING_BRIDGE}; nothing was replaced or torn down" >&2
        exit 1
    fi
fi
# That copy is only a recovery source when it is the bridge running now: after a reload whose teardown failed once the
# pair was replaced, the installed bridge is the new one while the old core and bridge still run. Refused then, before
# any change, rather than torn down without a bridge the old core is known to take back.
if [ -d /sys/module/nvidia_rs ] && [ -d /sys/module/nvidia_rs_modeset_bridge ] &&
    { [ -z "${OLD_BRIDGE_KO}" ] || ! nv_rs_module_runs_file nvidia_rs_modeset_bridge "${OLD_BRIDGE_KO}"; }; then
    echo "error: the running nvidia_rs_modeset_bridge is neither the installed" \
        "${MOD_DIR}/nvidia_rs_modeset_bridge.ko nor ${NV_RS_RUNNING_BRIDGE} (their build IDs differ or are unknown)," \
        "so a failed teardown could not restore it. Boot the Stage 1 entry instead." >&2
    exit 1
fi
# A pair an earlier publication left apart (its putting back failed, or it was stopped between the two renames) would
# not load at the next Stage 1 boot. A reload of a repository build replaces both files with a matching pair, which
# repairs it, so it is only reported here; without one this reload installs the installed files again, and the pair
# check below refuses them before any change.
if [ -f "${MOD_DIR}/nvidia_rs.ko" ] && [ -f "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" ] &&
    command -v python3 >/dev/null 2>&1 && command -v readelf >/dev/null 2>&1 &&
    ! python3 -I "${REPO_ROOT}/tools/check_module_pair.py" "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" \
        "${MOD_DIR}/nvidia_rs.ko" >&2; then
    if [ "${RS_FROM_KEPT}" -eq 1 ]; then
        echo "warning: the installed ${MOD_DIR}/nvidia_rs_modeset_bridge.ko does not load against the installed" \
            "${MOD_DIR}/nvidia_rs.ko (above), so the Stage 1 entry would not load either; this reload installs the" \
            "nvidia_rs.ko kept at ${KEPT_RS_KO}, which goes with it" >&2
    else
        echo "warning: the installed ${MOD_DIR}/nvidia_rs_modeset_bridge.ko does not load against the installed" \
            "${MOD_DIR}/nvidia_rs.ko (above), so the Stage 1 entry would not load either. Only a reload of a" \
            "matching repository build (kernel-open/nvidia_rs.ko and its bridge) repairs it; without one this reload" \
            "stops at the pair check, and tools/install_desktop_boot.sh installs a matching pair" >&2
        if [ -e "${KEPT_RS_KO}" ] &&
            nv_rs_core_goes_with "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" "${KEPT_RS_KO}"; then
            echo "         the nvidia_rs.ko that goes with the installed bridge is kept at ${KEPT_RS_KO}" >&2
        fi
    fi
fi
# The installed Stage 2 modules (580): a failed teardown puts a running Stage 2 back from them.
STAGE2_MODESET_KO=""
STAGE2_DRM_KO=""
if [ -f "${MOD_DIR}/nvidia_rs_modeset.ko" ]; then
    STAGE2_MODESET_KO="$(stage_module "${MOD_DIR}/nvidia_rs_modeset.ko")" || exit 1
fi
if [ -f "${MOD_DIR}/nvidia_rs_drm.ko" ]; then
    STAGE2_DRM_KO="$(stage_module "${MOD_DIR}/nvidia_rs_drm.ko")" || exit 1
fi
STOCK_MODESET="$(stage_module "${STOCK_MODESET}")" || exit 1
STOCK_DRM="$(stage_module "${STOCK_DRM}")" || exit 1
# the stock modules' dependencies are read from the copies this reload loads
DEPS_MODESET="${STOCK_MODESET}"
DEPS_DRM="${STOCK_DRM}"
if [ "${NV_RS_FORM}" = 580 ]; then
    # Derive and validate the 580 release from the staged private copies so a concurrent package
    # update or mismatched NV_RS_DRIVER_VERSION override cannot separate the checked release from
    # the bytes loaded below.
    if [ "${STOCK_MODESET_DIR}" != "${STOCK_DRM_DIR}" ]; then
        echo "error: stock nvidia-modeset (kernel/${STOCK_MODESET_DIR}) and nvidia-drm" \
            "(kernel/${STOCK_DRM_DIR}) come from different trees; refusing to mix releases." >&2
        exit 1
    fi
    STOCK_MODESET_VER="$(modinfo -F version "${STOCK_MODESET}" 2>/dev/null || true)"
    STOCK_DRM_VER="$(modinfo -F version "${STOCK_DRM}" 2>/dev/null || true)"
    DRIVER_VER="${NV_RS_DRIVER_VERSION:-${STOCK_MODESET_VER:-580.178.04}}"
    if [ -n "${STOCK_MODESET_VER}" ] && [ "${STOCK_MODESET_VER}" != "${DRIVER_VER}" ]; then
        echo "error: staged stock nvidia-modeset (${STOCK_MODESET_VER}) does not match selected" \
            "release ${DRIVER_VER}; refusing to tear down the running desktop." >&2
        exit 1
    fi
    if [ -n "${STOCK_DRM_VER}" ] && [ "${STOCK_DRM_VER}" != "${DRIVER_VER}" ]; then
        echo "error: staged stock nvidia-drm (${STOCK_DRM_VER}) does not match selected" \
            "release ${DRIVER_VER}; refusing to tear down the running desktop." >&2
        exit 1
    fi
fi
if [ "${NV_RS_FORM}" != 580 ]; then
    # The stock modules and the bridge (its NV_RS_MODESET_RELEASE as MODULE_VERSION) must be this release; checked on
    # the copies, which are the bytes installed and loaded below.
    for ko in "${STOCK_MODESET}" "${STOCK_DRM}"; do
        nv_rs_check_release "${ko}" "${DRIVER_VER}" || exit 1
    done
    if ! nv_rs_check_release "${BRIDGE_KO}" "${DRIVER_VER}"; then
        echo "       rebuild the bridge: make modeset-bridge NV_RS_MODESET_RELEASE=${DRIVER_VER}" >&2
        exit 1
    fi
    # the checkout compiles the release in (nv_rs_desktop_release); the core this reload loads must have it too
    nv_rs_check_core_profile "${RS_KO}" "${DRIVER_VER}" || exit 1
fi
# A failed teardown restores the removed modules from the files this reload installs, so the running stack must be
# the same release. Refuse before anything is replaced when it is not (a driver update since the stack was loaded):
# boot the Stage 1 entry instead. A running Stage 2 (nvidia_rs_modeset, 580 only) has no stock nvidia_modeset
# version to compare: it needs a 580 reload and its own modules still installed, which a driver profile's install
# withdraws, and they must be the builds that run: an install since this boot may have put another generation in
# their place, whose DRM module the resident modeset refuses, or whose modeset needs exports the running core lacks.
if [ -d /sys/module/nvidia_rs_modeset ] || [ -d /sys/module/nvidia_rs_drm ]; then
    if [ "${NV_RS_FORM}" != 580 ] || [ -z "${STAGE2_MODESET_KO}" ] || [ -z "${STAGE2_DRM_KO}" ]; then
        echo "error: Stage 2 (nvidia_rs_modeset) is running and this reload (${DRIVER_VER}) could not restore it" \
            "after a failed teardown. Boot the Stage 1 entry instead." >&2
        exit 1
    fi
    for mod in nvidia_rs_modeset nvidia_rs_drm; do
        ko="${STAGE2_MODESET_KO}"
        if [ "${mod}" = nvidia_rs_drm ]; then
            ko="${STAGE2_DRM_KO}"
        fi
        if [ -d "/sys/module/${mod}" ] && ! nv_rs_module_runs_file "${mod}" "${ko}"; then
            echo "error: the running ${mod} is not the installed ${MOD_DIR}/${mod}.ko (their build IDs differ or are" \
                "unknown), so a failed teardown could not restore it. Boot the Stage 1 entry instead." >&2
            exit 1
        fi
    done
fi
if [ -r /sys/module/nvidia_modeset/version ]; then
    RUNNING_VER="$(cat /sys/module/nvidia_modeset/version)"
    if [ "${RUNNING_VER}" != "${DRIVER_VER}" ]; then
        echo "error: the running nvidia-modeset is ${RUNNING_VER}, this reload loads ${DRIVER_VER}; a failed" \
            "teardown could not restore the running stack. Boot the Stage 1 entry instead." >&2
        exit 1
    fi
fi
# This reload replaces nvidia_rs.ko and the bridge that the installed boot hook loads at the next Stage 1 boot. Refuse
# before anything is replaced when the hook is for another release: the hook would refuse the replaced bridge.
if nv_rs_hook_differs "${NV_RS_FORM}" "${DRIVER_VER}"; then
    echo "error: the installed boot hook (${NV_RS_BOOT_HOOK}) loads form ${HOOK_FORM} ${HOOK_VER}; this reload" \
        "(${DRIVER_VER}) would replace the modules it uses. Run install_desktop_boot.sh for ${DRIVER_VER} first," \
        "or select the hook's release with NV_RS_DRIVER_VERSION." >&2
    exit 1
fi
if [ "${NV_RS_FORM}" = 580 ]; then
    for stock_dir in "${STOCK_MODESET_DIR}" "${STOCK_DRM_DIR}"; do
        if nv_rs_hook_missing_580_dir "${stock_dir}"; then
            echo "error: the installed boot hook (${NV_RS_BOOT_HOOK}) does not resolve stock modules under" \
                "kernel/${stock_dir}; run install_desktop_boot.sh first so Stage 1 boot can load them." >&2
            exit 1
        fi
    done
    if [ "${STOCK_MODESET_DIR}" != "nvidia-580-open" ] && \
       [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
        GSP_RC=0
        nv_rs_gsp_image_present "${KVER}" "${DRIVER_VER}" "${PCI_BDF}" || GSP_RC=$?
        if [ "${GSP_RC}" -eq 2 ]; then
            echo "error: GSP-RM ${DRIVER_VER} firmware for ${PCI_BDF} is compressed and kernel ${KVER}" \
                "decompression support is unknown; refusing to tear down the running desktop" \
                "(set NV_RS_FW_COMPRESSION or NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
            exit 1
        elif [ "${GSP_RC}" -ne 0 ]; then
            echo "error: GSP-RM ${DRIVER_VER} firmware not found for ${PCI_BDF} (needed by Stage 1 under" \
                "kernel/${STOCK_MODESET_DIR}); refusing to tear down the running desktop" \
                "(set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
            exit 1
        fi
    fi
fi
read -r -a RELEASE_ARGS <<< "$(nv_rs_release_args "${NV_RS_FORM}" "${DRIVER_VER}")"
# The caller's diagnostic switches, checked now, before anything is torn down.
# name=value pattern per switch (quoted: a pattern is a regex, never a glob): the booleans take 0, 1, Y or N;
# uvm_r620_faults only 0 (off) or 2 (register and service, needs uvm_kchan=1), the modes ga10x_adapter.c documents.
RS_EXTRA_ALLOWED=('gsp_route_trace=[01YNyn]' 'open_trace=[01YNyn]' 'uvm_kchan=[01YNyn]' 'uvm_r620_faults=[02]')
# The parameters the nvidia_rs.ko about to be loaded declares: a switch it does not know would be ignored by the load.
RS_KO_PARAMS="$(modinfo -F parm "${RS_KO}" 2>/dev/null | cut -d: -f1 || true)"
# The value each switch ends up with: the kernel applies module parameters in order, so the last word of a name wins.
declare -A EXTRA_VALUE=()
_extra_args="${NV_RS_EXTRA_ARGS:-}"
read -r -a EXTRA_ARGS <<< "${_extra_args//$'\n'/ }"
for _extra in "${EXTRA_ARGS[@]}"; do
    _ok=0
    for _allowed in "${RS_EXTRA_ALLOWED[@]}"; do
        if [[ "${_extra}" =~ ^${_allowed}$ ]]; then
            _ok=1
        fi
    done
    if [ "${_ok}" -eq 0 ]; then
        echo "error: NV_RS_EXTRA_ARGS word $(printf '%q' "${_extra}") is not one of the diagnostic switches" \
            "${RS_EXTRA_ALLOWED[*]}; refusing to reload" >&2
        exit 1
    fi
    _name="${_extra%%=*}"
    if ! grep -qxF -- "${_name}" <<< "${RS_KO_PARAMS}"; then
        echo "error: NV_RS_EXTRA_ARGS switch ${_name} is not a parameter of ${RS_KO} (a build without it would" \
            "ignore it); refusing to reload" >&2
        exit 1
    fi
    EXTRA_VALUE["${_name}"]="${_extra#*=}"
done
if [ "${EXTRA_VALUE[uvm_r620_faults]:-0}" = 2 ] && [[ ! "${EXTRA_VALUE[uvm_kchan]:-0}" =~ ^[1Yy]$ ]]; then
    echo "error: NV_RS_EXTRA_ARGS uvm_r620_faults=2 needs uvm_kchan=1 (the last uvm_kchan word, default 0, gives" \
        "${EXTRA_VALUE[uvm_kchan]:-0}): the fault buffer would not be registered; refusing to reload" >&2
    exit 1
fi
INIT_SYSTEM="$(nv_rs_init_system)"
DM_SERVICE="$(nv_rs_dm_service "${INIT_SYSTEM}")"

# Pre-flight health check (allow nvidia_rs_rt* normally parked in nv_rs_runtime_park_wait)
STUCK_NV="$(ps -eLo pid,stat,comm,wchan:32 | awk '$2 ~ /^D/ && ($3 ~ /nv_open_q|nvidia/) && !($3 ~ /^nvidia_rs_rt/ && $4 == "nv_rs_runtime_park_wait")')"
if [ -n "${STUCK_NV}" ]; then
    echo "error: found uninterruptible (D-state) nvidia process; refusing to reload" >&2
    echo "${STUCK_NV}" >&2
    exit 1
fi

# The chip's cold-boot ucodes (nv_rs_boot_ucode_ok), before GDM stops and stock nvidia is unbound.
nv_rs_boot_ucode_ok "${KVER}" "${PCI_BDF}" "${DRIVER_VER}" "${REPO_ROOT}" "cutting over the live desktop" || exit 1
MISSING_RELEASE_FW="$(nv_rs_release_fw_missing "${KVER}" "${NV_RS_FORM}" "${DRIVER_VER}")"
if [ -n "${MISSING_RELEASE_FW}" ]; then
    echo "error: GSP-RM ${DRIVER_VER} firmware not usable under /lib/firmware:${MISSING_RELEASE_FW} (installed by the ${DRIVER_VER} driver itself)" >&2
    if [ "${NV_RS_ALLOW_MISSING_FW:-0}" != "1" ]; then
        echo "       Refusing to stop GDM without it (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
        exit 1
    fi
fi

# Resolve the selected MOK certificate using the same key-pair precedence as
# tools/sign_modules.sh, with certificate-only fallback for pre-signed modules.
SELECTED_MOK_CERT=""
if [ -n "${MOK_KEY:-}" ] && [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -n "${MOK_CERT:-}" ]; then
    SELECTED_MOK_CERT="${MOK_CERT}"
elif [ -r /var/lib/shim-signed/mok/MOK.priv ] && [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.key ] && [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
elif [ -r /var/lib/shim-signed/mok/MOK.der ]; then
    SELECTED_MOK_CERT="/var/lib/shim-signed/mok/MOK.der"
elif [ -r /var/lib/dkms/mok.pub ]; then
    SELECTED_MOK_CERT="/var/lib/dkms/mok.pub"
fi

module_matches_mok() {
    local ko="$1"
    [ -r "${ko}" ] || return 1
    [ -n "${SELECTED_MOK_CERT}" ] && [ -r "${SELECTED_MOK_CERT}" ] || return 1
    command -v openssl >/dev/null 2>&1 || return 1

    local size id_type b0 b1 b2 b3 sig_len payload_len tmpdir rc=0
    size="$(stat -c '%s' "${ko}" 2>/dev/null || echo 0)"
    if [ "${size}" -le 40 ]; then
        return 1
    fi

    # Verify exact 28-byte kernel module signature magic: "~Module signature appended~\n"
    if [ "$(tail -c 28 "${ko}" | od -An -tx1 -v | tr -d ' \n')" != "7e4d6f64756c65207369676e617475726520617070656e6465647e0a" ]; then
        return 1
    fi

    # Parse 12-byte struct module_signature preceding the magic (id_type=2 is PKCS#7).
    read -r _ _ id_type _ _ _ _ _ b0 b1 b2 b3 <<< "$(
        tail -c 40 "${ko}" | head -c 12 | od -An -tu1 -v | tr '\n' ' '
    )" || return 1
    if [ -z "${id_type}" ] || [ -z "${b3}" ] || [ "${id_type}" -ne 2 ]; then
        return 1
    fi
    sig_len=$(( (b0 << 24) | (b1 << 16) | (b2 << 8) | b3 ))
    if [ "${sig_len}" -le 0 ] || [ "${size}" -le $((sig_len + 40)) ]; then
        return 1
    fi
    payload_len=$((size - 40 - sig_len))

    tmpdir="$(mktemp -d)"
    if ! { openssl x509 -inform DER -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null \
           || openssl x509 -inform PEM -in "${SELECTED_MOK_CERT}" -out "${tmpdir}/mok.pem" 2>/dev/null; }; then
        rm -rf "${tmpdir}"
        return 1
    fi

    head -c "${payload_len}" "${ko}" > "${tmpdir}/payload"
    tail -c "$((sig_len + 40))" "${ko}" | head -c "${sig_len}" > "${tmpdir}/sig.der"

    openssl cms -verify -binary -inform DER \
        -in "${tmpdir}/sig.der" \
        -content "${tmpdir}/payload" \
        -certfile "${tmpdir}/mok.pem" \
        -nointern -noverify \
        -out /dev/null >/dev/null 2>&1 || rc=$?
    rm -rf "${tmpdir}"
    return "${rc}"
}

# On the 580.178.04 path (NV_RS_FORM 580: no ga10x_gsp_rm) the modeset bridge loads only when it is built for that
# interface (NV_RS_MODESET_RELEASE 580.x, its MODULE_VERSION). A bridge built for a driver profile (make modeset-bridge
# NV_RS_MODESET_RELEASE=<release>) shares the output path, so the bridge this run installs and loads, its staged copy
# (BRIDGE_KO), is checked here, before any module is replaced or the desktop is stopped. A driver profile's form
# checks the same copy against the release above.
if [ "${NV_RS_FORM}" = 580 ]; then
    BRIDGE_RELEASE="$(modinfo -F version "${BRIDGE_KO}" 2>/dev/null || true)"
    case "${BRIDGE_RELEASE}" in
        580.*) ;;
        *)
            echo "error: the modeset bridge is built for ${BRIDGE_RELEASE:-an unknown release}, not a 580 release;" \
                "rebuild it with make modeset-bridge (NV_RS_MODESET_RELEASE unset or 580.x). Nothing was changed." >&2
            exit 1
            ;;
    esac
fi

# The bridge imports its nv_rs_modeset_* calls from nvidia_rs.ko, and the two are chosen apart above (each from the
# repository build when present, else the installed one): the copies this reload installs and loads must load
# together, or a new bridge beside an older core would be installed, and refused at the load after the teardown.
nv_rs_check_module_pair "${BRIDGE_KO}" "${RS_KO}" "the modeset bridge and nvidia_rs.ko this reload installs" || exit 1
# The 580 Stage 2 entry loads the installed nvidia_rs_modeset.ko on the core this reload installs, and a load that
# fails after the teardown puts a running Stage 2 back on it: a core that lacks what that module imports (a base
# artifact installed over a newer Stage 2) is refused too.
if [ "${NV_RS_FORM}" = 580 ] && [ -n "${STAGE2_MODESET_KO}" ]; then
    if ! nv_rs_check_module_pair "${STAGE2_MODESET_KO}" "${RS_KO}" \
        "the installed Stage 2 nvidia_rs_modeset.ko and the nvidia_rs.ko this reload installs"; then
        echo "       install a matching set with tools/install_desktop_boot.sh" >&2
        exit 1
    fi
    # nvidia_rs_drm.ko imports from the core as well as from nvidia_rs_modeset.ko, and the entry loads it separately
    DRM_PAIR="the installed Stage 2 nvidia_rs_drm.ko and the nvidia_rs.ko this reload installs (with nvidia_rs_modeset.ko)"
    if [ -n "${STAGE2_DRM_KO}" ] &&
        ! nv_rs_check_module_pair "${STAGE2_DRM_KO}" "${RS_KO}" "${DRM_PAIR}" "${STAGE2_MODESET_KO}"; then
        echo "       install a matching set with tools/install_desktop_boot.sh" >&2
        exit 1
    fi
fi

# Install freshly built & signed modules from repo if present, and ensure
# required Stage 1 modules verify against the selected MOK before teardown.
SIGN_TARGETS=()
for ko in "${RS_KO}" "${BRIDGE_KO}"; do
    if ! module_matches_mok "${ko}"; then
        SIGN_TARGETS+=("${ko}")
    fi
done
# Capture and validate live DeviceFile policy, staged replacement capability, and required
# udev integration before signing/installing replacement modules or stopping the display manager.
SAVED_DEVFILE_ARGS=()
nv_rs_save_live_devfile_args || exit 1
nv_rs_filter_saved_devfile_args "${RS_KO}" || exit 1
nv_rs_load_devnode_policy || exit 1
nv_rs_check_udev_devnode_integration || exit 1

# The stock modules' dependencies (drm helpers, video) are loaded now: a failure stops here, before the modules are
# signed or installed, the display manager is stopped and the running stack is torn down.
if ! nv_rs_load_stock_deps "${DEPS_MODESET}" || ! nv_rs_load_stock_deps "${DEPS_DRM}"; then
    echo "error: the stock modules' dependencies could not be loaded; nothing was replaced or torn down" >&2
    exit 1
fi

# Signing is required unless NV_RS_ALLOW_UNSIGNED=1 on a kernel that loads unsigned modules (nv_rs_unsigned_allowed):
# the replacements are signed and verified against the selected certificate before they are installed, so a missing
# key or a bad signature stops here, before anything is replaced or torn down. The installed files are what the
# published Stage 1 (and 580 Stage 2) entries load at their next boot: unsigned replacements are refused as well when
# one of them enforces signatures on its command line.
NV_RS_ENTRY_CMDLINES=()
nv_rs_add_published_cmdlines || exit 1
VERIFY_SIGNATURES=1
if [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ]; then
    nv_rs_unsigned_allowed || exit 1
    VERIFY_SIGNATURES=0
    echo "note: NV_RS_ALLOW_UNSIGNED=1: unsigned modules replace the installed ones; a boot entry that enforces" \
        "signatures refuses them" >&2
fi
# Also verify staged nvidia_rs.ko supports any configured next-boot DeviceFile policy (from
# modprobe.d and published GRUB entries) before signing/publishing to MOD_DIR.
nv_rs_check_entry_devfile_compat "${RS_KO}" "${NV_RS_ENTRY_CMDLINES[@]}" || exit 1
if [ "${#SIGN_TARGETS[@]}" -gt 0 ]; then
    echo "=== Signing required Stage 1 modules ==="
    nv_rs_sign_modules "${REPO_ROOT}" "${SIGN_TARGETS[@]}"
fi
for ko in "${RS_KO}" "${BRIDGE_KO}"; do
    if [ "${VERIFY_SIGNATURES}" -eq 1 ] && ! module_matches_mok "${ko}"; then
        echo "error: module signature failed verification against ${SELECTED_MOK_CERT:-<none>}: ${ko}" >&2
        exit 1
    fi
done
# The modprobe mask the teardown needs (step 3) is written now, while nothing is changed yet, beside the staged modules
# in /run, and after the teardown only renamed into /run/modprobe.d: a rename within /run needs no space, so neither
# this run's log nor anything else that fills /run in between can make it fail.
mkdir -p /run/modprobe.d
cat > "${STAGE}/nvidia-rs-mask.conf" <<'MASK'
install nvidia /bin/true
install nvidia_uvm /bin/true
MASK
# The installed bridge is replaced below while the running one stays loaded until the teardown removes it, and a
# teardown that fails before that point leaves it running without the restore that would copy it to /run: the next
# reload then finds neither file it could restore it from. Its copy goes to /run first, before any change.
if [ -n "${OLD_BRIDGE_KO}" ] && [ -d /sys/module/nvidia_rs_modeset_bridge ] &&
    nv_rs_module_runs_file nvidia_rs_modeset_bridge "${OLD_BRIDGE_KO}"; then
    if ! cp -- "${OLD_BRIDGE_KO}" "${NV_RS_RUNNING_BRIDGE}.new" ||
        ! mv -fT -- "${NV_RS_RUNNING_BRIDGE}.new" "${NV_RS_RUNNING_BRIDGE}"; then
        rm -f -- "${NV_RS_RUNNING_BRIDGE}.new"
        echo "error: cannot keep a copy of the running bridge at ${NV_RS_RUNNING_BRIDGE}; nothing was replaced or" \
            "torn down" >&2
        exit 1
    fi
fi
# Everything was checked; from here on the reload replaces the installed modules, stops the display manager and tears
# the stack down. It runs to its end, where a failure restores the removed modules and restarts the display manager
# (finish_recovery): an interruption between the stop and that point would leave the display manager stopped.
nv_rs_finish_uninterrupted /run/nvidia-rs-reload.log || exit 1
# The installed files are the verified copies, which are also the ones loaded below. They are a pair (checked above),
# which the published Stage 1 entry loads at its next boot: both are written beside their targets first and only then
# renamed over them as a pair (nv_rs_publish_pair), so a failed write or rename leaves the old pair in place; when
# that pair cannot be put back either, its nvidia_rs.ko stays beside it for the next run.
install -d -m 0755 "${MOD_DIR}"
install -m 0644 "${RS_KO}" "$(nv_rs_staged "${MOD_DIR}/nvidia_rs.ko")"
install -m 0644 "${BRIDGE_KO}" "$(nv_rs_staged "${MOD_DIR}/nvidia_rs_modeset_bridge.ko")"
# A core goes with the installed files when the installed bridge loads against it and, on the 580 form, the installed
# Stage 2 nvidia_rs_modeset.ko (its checked copy) too, which that entry loads on it: a putting back never restores a
# core either would refuse, and reports the pair apart instead.
core_goes_with_installed() { # core_goes_with_installed BRIDGE CORE: PAIRS for nv_rs_publish_pair
    nv_rs_core_goes_with "$1" "$2" || return $?
    # the 580 Stage 2 entry also loads the installed nvidia_rs_modeset.ko and nvidia_rs_drm.ko on the core, and DRM
    # imports from both
    if [ "${NV_RS_FORM}" = 580 ] && [ -n "${STAGE2_MODESET_KO}" ]; then
        nv_rs_core_goes_with "${STAGE2_MODESET_KO}" "$2" || return $?
        if [ -n "${STAGE2_DRM_KO}" ]; then
            nv_rs_core_goes_with "${STAGE2_DRM_KO}" "$2" "${STAGE2_MODESET_KO}" || return $?
        fi
    fi
}
PUBLISHED=0
nv_rs_publish_pair "${MOD_DIR}/nvidia_rs.ko" "${MOD_DIR}/nvidia_rs_modeset_bridge.ko" 0644 core_goes_with_installed ||
    PUBLISHED=$?
if [ "${PUBLISHED}" -eq 1 ]; then
    echo "error: cannot rename the new modules into ${MOD_DIR}; the installed nvidia_rs.ko and bridge are a pair" \
        "and nothing was torn down" >&2
    exit 1
elif [ "${PUBLISHED}" -eq 3 ]; then
    echo "error: cannot check which nvidia_rs.ko in ${MOD_DIR} goes with the installed bridge (above); nothing was" \
        "replaced or torn down" >&2
    exit 1
elif [ "${PUBLISHED}" -ne 0 ]; then
    # PAIRS checks the whole set the entries load on the core: the bridge and, on the 580 form, the Stage 2 modules
    echo "error: cannot rename the new modules into ${MOD_DIR}, and no nvidia_rs.ko that the installed bridge and" \
        "Stage 2 modules load against could be put back: ${MOD_DIR} holds an nvidia_rs.ko that one of them does not" \
        "load against (the installed bridge, or on the 580 form nvidia_rs_modeset.ko or nvidia_rs_drm.ko), so an entry" \
        "may not load. Nothing was torn down; run the reload again, or tools/install_desktop_boot.sh, before rebooting" >&2
    if [ -e "$(nv_rs_pair_keep "${MOD_DIR}/nvidia_rs.ko")" ]; then
        echo "       the nvidia_rs.ko that goes with the installed bridge is kept at" \
            "$(nv_rs_pair_keep "${MOD_DIR}/nvidia_rs.ko") (the next reload uses it)" >&2
    fi
    exit 1
fi

GDM_WAS_ACTIVE=0
if nv_rs_dm "${INIT_SYSTEM}" is-active "${DM_SERVICE}"; then
    GDM_WAS_ACTIVE=1
fi

restore_module() { # 0: loaded; 1: not loaded; 2: loaded, but its device node could not be set up
    local mod="$1"
    case "${mod}" in
        nvidia_rs_modeset_bridge)
            # On the old core a failed teardown left loaded, the bridge it ran with first (OLD_BRIDGE_KO); on the core
            # this reload loaded, the bridge checked against it. The kernel refuses a bridge that does not load
            # against the core, which changes nothing, so the old core still gets the new bridge when its own fails.
            if [ "${OLD_CORE:-0}" -eq 1 ] && [ -n "${OLD_BRIDGE_KO:-}" ] && insmod "${OLD_BRIDGE_KO}"; then
                # the installed bridge is the new one now: the next reload restores this one from its /run copy
                if ! cp -- "${OLD_BRIDGE_KO}" "${NV_RS_RUNNING_BRIDGE}.new" ||
                    ! mv -fT -- "${NV_RS_RUNNING_BRIDGE}.new" "${NV_RS_RUNNING_BRIDGE}"; then
                    rm -f -- "${NV_RS_RUNNING_BRIDGE}.new"
                    echo "warning: cannot keep a copy of the running bridge at ${NV_RS_RUNNING_BRIDGE}; the next" \
                        "reload refuses until the Stage 1 entry is booted" >&2
                fi
                return 0
            fi
            insmod "${BRIDGE_KO}" || return 1
            ;;
        nvidia_modeset)
            insmod "${STOCK_MODESET}" || return 1
            if [ ! -e /dev/nvidia-modeset ] && [ ! -L /dev/nvidia-modeset ]; then
                nv_rs_load_devnode_policy || return 2
                mknod -m 0000 /dev/nvidia-modeset c 195 254 || return 2
                nv_rs_apply_devnode_policy /dev/nvidia-modeset || return 2
            fi
            ;;
        nvidia_drm)
            insmod "${STOCK_DRM}" modeset=1 || return 1
            ;;
        nvidia_rs_modeset)
            insmod "${STAGE2_MODESET_KO}" "${SAVED_MODESET_ARGS[@]}" || return 1
            if command -v udevadm >/dev/null 2>&1; then
                udevadm settle --timeout=10 || true
            fi
            if [ -e /dev/nvidia-rs-modeset ] && [ ! -e /dev/nvidia-modeset ]; then
                ln -sf nvidia-rs-modeset /dev/nvidia-modeset || return 2
            fi
            ;;
        nvidia_rs_drm)
            insmod "${STAGE2_DRM_KO}" modeset=1 compat_drm_name=1 || return 1
            ;;
    esac
}

bind_nvidia_rs() {
    local driver=/sys/bus/pci/drivers/nvidia_rs
    if [ ! -e "${driver}/${PCI_BDF}" ]; then
        if ! echo "${PCI_BDF}" > "${driver}/bind" || [ ! -e "${driver}/${PCI_BDF}" ]; then
            echo "error: failed to bind ${PCI_BDF} to nvidia_rs" >&2
            return 1
        fi
    fi
}

wait_nvidia_rs_unloadable() {
    local module=/sys/module/nvidia_rs
    local deadline=$((SECONDS + 60)) refcnt
    while :; do
        if [ ! -e "${module}" ]; then
            return 0
        fi
        if read -r refcnt 2>/dev/null < "${module}/refcnt" && [ "${refcnt}" = 0 ] &&
            [ -d "${module}/holders" ] && ! compgen -G "${module}/holders/*" > /dev/null; then
            return 0
        fi
        if [ "${SECONDS}" -ge "${deadline}" ]; then
            return 1
        fi
        sleep 1
    done
}

# finish_recovery FAILED: restarts the display manager only on a complete stack, and says what was restored. The reload
# failed either way; the exit status tells the operator what is left: 1 the stack and the display manager are back
# (or the display manager was not running), 2 the stack is incomplete, 3 the stack is back but the display manager
# did not start.
finish_recovery() {
    if [ "$1" -eq 1 ]; then
        echo "  not restarting ${DM_SERVICE}: the stack is incomplete; boot the stock entry" >&2
        exit 2
    fi
    echo "  the removed modules are restored" >&2
    if [ "${GDM_WAS_ACTIVE}" -eq 1 ]; then
        echo "  restarting ${DM_SERVICE}" >&2
        if ! nv_rs_dm "${INIT_SYSTEM}" start "${DM_SERVICE}"; then
            echo "  ${DM_SERVICE} did not start: start it by hand" >&2
            exit 3
        fi
        echo "  ${DM_SERVICE} restarted" >&2
    fi
    exit 1
}

rollback_teardown() { # rollback_teardown REASON: rebinds the GPU and restores every removed module; exits 1
    local reason="$1"
    echo "error: ${reason}; restoring removed modules..." >&2
    local i failed=0
    # a failed rebind is reported, and the other modules are still restored
    if [ "${UNBOUND_NVIDIA_RS}" -eq 1 ]; then
        if ! bind_nvidia_rs; then
            failed=1
        elif command -v udevadm >/dev/null 2>&1; then
            udevadm settle --timeout=10 || true
        fi
    fi
    for (( i=${#REMOVED_MODS[@]}-1; i>=0; i-- )); do
        echo "  restoring ${REMOVED_MODS[$i]}" >&2
        if ! restore_module "${REMOVED_MODS[$i]}"; then
            echo "  failed to restore ${REMOVED_MODS[$i]}" >&2
            failed=1
        fi
    done
    finish_recovery "${failed}"
}

# After the old core is removed, the removed modules are restored on the core this reload loads (the installed
# files, as for a failed teardown): the Stage 1 modules loaded so far are unloaded first.
LOADED_MODS=()
post_load_failed() { # post_load_failed REASON: exits 1
    local reason="$1" i
    if [ ! -e /sys/module/nvidia_rs ]; then
        echo "error: ${reason}; nvidia_rs is not loaded, so no module can be restored" >&2
        finish_recovery 1
    fi
    for (( i=${#LOADED_MODS[@]}-1; i>=0; i-- )); do
        if ! rmmod "${LOADED_MODS[$i]}"; then
            echo "error: ${reason}; could not unload ${LOADED_MODS[$i]} to restore the removed modules" >&2
            finish_recovery 1
        fi
    done
    UNBOUND_NVIDIA_RS=1
    rollback_teardown "${reason}"
}

load_stage1() { # load_stage1 MODULE: loads one Stage 1 module and its device node, or recovers
    local rc=0
    restore_module "$1" || rc=$?
    # a module that is in (rc 2: its node is not) is unloaded by the recovery
    if [ "${rc}" -ne 1 ]; then
        LOADED_MODS+=("$1")
    fi
    case "${rc}" in
        0) ;;
        2) post_load_failed "setting up the device node of $1 failed" ;;
        *) post_load_failed "loading $1 failed" ;;
    esac
}

echo "=== 1. Stopping ${DM_SERVICE} ==="
nv_rs_dm "${INIT_SYSTEM}" stop "${DM_SERVICE}" || true

# Give GUI apps a few seconds to release /dev/dri/* and /dev/nvidia*
for _ in $(seq 1 20); do
    if ! lsof /dev/dri/card0 /dev/dri/renderD128 /dev/nvidiactl /dev/nvidia0 /dev/nvidia-modeset >/dev/null 2>&1; then
        break
    fi
    sleep 0.5
done

REMOVED_MODS=()
UNBOUND_NVIDIA_RS=0
# 1 while the nvidia_rs.ko the reload found loaded is still in (restore_module: which bridge goes back on it)
OLD_CORE=0
if [ -e /sys/module/nvidia_rs ]; then
    OLD_CORE=1
fi
SAVED_MODESET_ARGS=()
if [ -r /sys/module/nvidia_rs_modeset/parameters/modeset_sysfs_compat ]; then
    case "$(cat /sys/module/nvidia_rs_modeset/parameters/modeset_sysfs_compat 2>/dev/null || true)" in
        Y|y|1) SAVED_MODESET_ARGS+=("modeset_sysfs_compat=1") ;;
        N|n|0) SAVED_MODESET_ARGS+=("modeset_sysfs_compat=0") ;;
    esac
fi
echo "=== 2. Unloading Stage 1/2 modules ==="
for mod in nvidia_rs_drm nvidia_rs_modeset nvidia_drm nvidia_modeset nvidia_rs_modeset_bridge; do
    if lsmod | awk '{print $1}' | grep -qx "${mod}"; then
        if ! rmmod "${mod}"; then
            rollback_teardown "teardown failed (rmmod ${mod})"
        fi
        REMOVED_MODS+=("${mod}")
    fi
done

if [ -e "/sys/bus/pci/drivers/nvidia_rs/${PCI_BDF}" ]; then
    if ! echo "${PCI_BDF}" > /sys/bus/pci/drivers/nvidia_rs/unbind; then
        rollback_teardown "teardown failed (unbind ${PCI_BDF})"
    fi
    UNBOUND_NVIDIA_RS=1
    if ! wait_nvidia_rs_unloadable; then
        rollback_teardown "teardown failed (nvidia_rs still pinned after 60 seconds)"
    fi
fi

if [ -e /sys/module/nvidia_rs ]; then
    if ! rmmod nvidia_rs; then
        rollback_teardown "teardown failed (rmmod nvidia_rs)"
    fi
fi
OLD_CORE=0

echo "=== 3. Loading Stage 1 modules ==="
# Put in place after the teardown, so a reload refused before it leaves no mask behind (the staged copy goes with
# ${STAGE}). nvidia_rs is gone at this point: a failure here leaves an incomplete stack.
if ! mv -fT -- "${STAGE}/nvidia-rs-mask.conf" /run/modprobe.d/nvidia-rs-mask.conf; then
    echo "error: cannot write the modprobe mask; the stack is incomplete" >&2
    finish_recovery 1
fi

modprobe drm_ttm_helper || true
modprobe video || true

# uvm_sysfs_compat: libcuda checks /sys/module/nvidia_uvm/initstate before it opens /dev/nvidia-uvm and otherwise
# asks nvidia-modprobe -u for the stock module (masked above): without it cuInit fails with 999
insmod "${RS_KO}" \
    compat_chardev_major=1 \
    uvm_sysfs_compat=1 \
    pci_target="${PCI_BDF}" \
    runtime_engines=1 \
    "${RELEASE_ARGS[@]}" \
    "${EXTRA_ARGS[@]}" \
    "${SAVED_DEVFILE_ARGS[@]}" || post_load_failed "loading nvidia_rs failed"

bind_nvidia_rs || post_load_failed "binding ${PCI_BDF} to nvidia_rs failed"

if command -v udevadm >/dev/null 2>&1; then
    udevadm settle --timeout=10 || true
fi
if [ -e /dev/nvidia-rs-uvm ] && [ ! -e /dev/nvidia-uvm ]; then
    ln -sf nvidia-rs-uvm /dev/nvidia-uvm || post_load_failed "creating the /dev/nvidia-uvm link failed"
fi
# The nvidia-caps nodes: libcuda stats and opens /dev/nvidia-caps/nvidia-cap2 (the mig/monitor capability) for the
# AMPERE_SMC_MONITOR_SESSION it allocates at start and skips that allocation without the node. Stock's nodes leave
# with stock's nvidia-caps major, and nvidia_rs reports DeviceFileModify 0, so nvidia-modprobe does not create them
# either. bind_dev_nodes.sh makes them for nvidia_rs's major (and keeps /dev/nvidiactl, which is nvidia_rs's 195:255);
# it refuses while stock nvidia-drm is loaded, so this runs before the Stage 1 modules below.
# The outcome is checked on the nodes themselves: the helper skips the caps without an error when nvidia_rs did not
# register nvidia-caps (/proc/driver/nvidia-caps already present, or alloc_chrdev_region failed), and set -e can stop
# it after the first node.
bash "${REPO_ROOT}/tools/bind_dev_nodes.sh" --bind --only nvidiactl || true
if [ ! -c /dev/nvidia-caps/nvidia-cap1 ] || [ ! -c /dev/nvidia-caps/nvidia-cap2 ]; then
    echo "warning: the /dev/nvidia-caps nodes are missing or incomplete; CUDA may start without its MIG monitor session" >&2
fi

for mod in nvidia_rs_modeset_bridge nvidia_modeset nvidia_drm; do
    load_stage1 "${mod}"
done

udevadm trigger --subsystem-match=drm --action=add || true
udevadm settle --timeout=10 || true

echo "=== 4. Starting ${DM_SERVICE} ==="
if ! nv_rs_dm "${INIT_SYSTEM}" start "${DM_SERVICE}"; then
    echo "error: the Stage 1 stack is loaded, but ${DM_SERVICE} did not start: start it by hand" >&2
    exit 3
fi

# the bridge running now is the installed one
rm -f -- "${NV_RS_RUNNING_BRIDGE}"
echo "=== Loaded modules ==="
lsmod | grep -iE 'nvidia|drm'
echo "=== Reload complete ==="
