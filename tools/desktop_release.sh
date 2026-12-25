# shellcheck shell=bash
# Sourced (bash) by tools/install_desktop_boot.sh and tools/reload_stage1.sh: the release of the installed stock
# driver the Stage 1 desktop runs against (nvidia_rs + nvidia_rs_modeset_bridge + the stock nvidia-modeset.ko and
# nvidia-drm.ko), and what follows from it. install_desktop_boot.sh copies the functions its boot hook needs into
# the hook with `declare -f`, so the hook runs the same code without the repository.
#
# Supported releases; any other is refused:
# - 580.x: nvidia_rs presents the 580 RM API (gsp_abi=580 driver_version=<release>); the stock modules come from
#   Ubuntu's kernel/nvidia-580{,srv}{-open,} (unchanged). Stage 2 (own nvidia_rs_modeset.ko, 580's nvkms-api.h) too.
# - the release of a compiled-in driver profile (src/nvidia/src/profile/v<major>_<minor>_<patch>.rs, e.g. 615.71.09):
#   nvidia_rs boots that release's GSP-RM through its profile (ga10x_gsp_rm=<release>, as
#   `GSP_RM=615 tools/ada_single_gpu_trial.sh run`); the bridge must be built for it
#   (`make modeset-bridge NV_RS_MODESET_RELEASE=<release>`, MODULE_VERSION = the release); the stock modules are
#   where modinfo finds them. Stage 1 only: Stage 2's nvkms-api.h is 580's. Its form (NV_RS_FORM, the FORM= of the
#   boot hook) is the release's major; every form other than 580 is a driver profile's.

# The driver profiles compiled into this tree's nvidia_rs.ko: a profile file (src/nvidia/src/profile/
# v<major>_<minor>_<patch>.rs, the file names the Makefile's modeset-bridge target and tools/stock_abi.py glob) that
# the profile registry (src/nvidia/src/profile.rs) compiles in. The registry's profile block is generated
# (`tools/driver_profile.py generate`) and `tools/driver_profile.py registry` reads it: the releases it declares, and
# a refusal when the block is not exactly what `generate` writes for them, so a hand edit (a comment, a cfg attribute,
# a different layout) never makes a release look compiled in. NV_RS_PROFILE_DIR and NV_RS_PROFILE_RS override the
# directory and the registry (tests).
NV_RS_DESKTOP_TOOLS="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
NV_RS_PROFILE_DIR="${NV_RS_PROFILE_DIR:-${NV_RS_DESKTOP_TOOLS%/*}/src/nvidia/src/profile}"
NV_RS_PROFILE_RS="${NV_RS_PROFILE_RS:-${NV_RS_PROFILE_DIR}.rs}"
# Used when no stock nvidia-modeset.ko is installed, as the 580 scripts always did (Stage 2 needs none).
NV_RS_RELEASE_DEFAULT=580.178.04

# A 580 stock module at its canonical path, in whatever compression form is installed (the canonical .ko path when
# none is, so diagnostics name it). Checks Ubuntu's desktop (`nvidia-580-open`), server (`nvidia-580srv-open`),
# and proprietary (`nvidia-580`, `nvidia-580srv`) 580 module trees in order.
nv_rs_stock_580_ko() { # nv_rs_stock_580_ko KVER MODULE
    local dir base path
    for dir in nvidia-580-open nvidia-580srv-open nvidia-580 nvidia-580srv; do
        base="/lib/modules/$1/kernel/${dir}/$2.ko"
        for path in "$base"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then
                printf '%s\n' "$path"
                return
            fi
        done
    done
    printf '/lib/modules/%s/kernel/nvidia-580-open/%s.ko\n' "$1" "$2"
}

# Stage 1 matched-pair resolver: resolves MODULE only from the first 580 tree containing BOTH
# nvidia-modeset and nvidia-drm so Stage 1 never mixes modules across mismatched package releases.
nv_rs_stock_580_pair_ko() { # nv_rs_stock_580_pair_ko KVER MODULE
    local dir base path modeset_ok drm_ok
    for dir in nvidia-580-open nvidia-580srv-open nvidia-580 nvidia-580srv; do
        modeset_ok=0
        drm_ok=0
        for path in "/lib/modules/$1/kernel/${dir}/nvidia-modeset.ko"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then modeset_ok=1; break; fi
        done
        for path in "/lib/modules/$1/kernel/${dir}/nvidia-drm.ko"{,.zst,.xz,.gz}; do
            if [ -f "$path" ]; then drm_ok=1; break; fi
        done
        if [ "${modeset_ok}" = 1 ] && [ "${drm_ok}" = 1 ]; then
            base="/lib/modules/$1/kernel/${dir}/$2.ko"
            for path in "$base"{,.zst,.xz,.gz}; do
                if [ -f "$path" ]; then
                    printf '%s\n' "$path"
                    return
                fi
            done
        fi
    done
    printf '/lib/modules/%s/kernel/nvidia-580-open/%s.ko\n' "$1" "$2"
}

# A stock module of the installed driver as the kernel's module index resolves it (`modinfo -n`, inside the
# root-owned module tree); tools/check_modeset_symbol_conformance.py defaults to the same files.
nv_rs_stock_ko() { # nv_rs_stock_ko KVER MODULE
    modinfo -k "$1" -n "$2" 2>/dev/null
}

# Prints the releases of the compiled-in driver profiles (a file in NV_RS_PROFILE_DIR whose release the registry
# NV_RS_PROFILE_RS compiles in, `tools/driver_profile.py registry`), one per line, sorted; none, with the registry's
# error on stderr, when the registry's profile block was edited by hand.
nv_rs_profile_releases() {
    local f name registered
    registered="$(python3 "${NV_RS_DESKTOP_TOOLS}/driver_profile.py" registry --profile-rs "${NV_RS_PROFILE_RS}")" ||
        return 0
    for f in "${NV_RS_PROFILE_DIR}"/v*_*_*.rs; do
        [ -f "${f}" ] || continue
        name="$(basename -- "${f}" .rs)"
        name="${name#v}"
        [[ "${name}" =~ ^[0-9]+_[0-9]+_[0-9]+$ ]] || continue
        grep -Fxq -- "${name//_/.}" <<<"${registered}" || continue
        printf '%s\n' "${name//_/.}"
    done | sort -V
}

# 0 when RELEASE is exactly the release of a compiled-in driver profile. The exact release, not the major:
# `ga10x_gsp_rm=<major>` would pick the newest compiled-in profile of that major, and the firmware nvidia_rs loads is
# nvidia/<release>/ (as in tools/ada_single_gpu_trial.sh).
nv_rs_is_profile_release() { # nv_rs_is_profile_release RELEASE
    local r
    while IFS= read -r r; do
        [ "${r}" = "$1" ] && return 0
    done <<< "$(nv_rs_profile_releases)"
    return 1
}

# 0 when the checkout has neither the profile registry nor its profile directory (NV_RS_PROFILE_RS,
# NV_RS_PROFILE_DIR): scripts run without the source tree (e.g. against installed modules). A checkout with either
# one is read as it is, so a registry that is there but rejected, or one without its directory, still refuses.
nv_rs_profile_sources_absent() {
    [ ! -e "${NV_RS_PROFILE_RS}" ] && [ ! -e "${NV_RS_PROFILE_DIR}" ]
}

# Sets NV_RS_RELEASE and NV_RS_FORM (580, or the major of a compiled-in driver profile's release). The release is
# NV_RS_DRIVER_VERSION when set, else the version of the installed stock nvidia-modeset.ko (the module Stage 1 loads),
# else NV_RS_RELEASE_DEFAULT. Without the profile sources in the checkout (nv_rs_profile_sources_absent) a release of
# the profile form (<major>.<minor>.<patch>) is taken as it is: the callers check the nvidia_rs.ko they install or load
# for it (nv_rs_check_core_profile) before anything changes, as they do in any case. A registry that is there but
# rejected (edited by hand), or half of the sources, still refuses every profile.
nv_rs_desktop_release() { # nv_rs_desktop_release KVER
    local ko
    NV_RS_RELEASE="${NV_RS_DRIVER_VERSION:-}"
    if [ -z "${NV_RS_RELEASE}" ]; then
        ko="$(nv_rs_stock_ko "$1" nvidia-modeset)" || ko=""
        if [ -n "${ko}" ]; then
            NV_RS_RELEASE="$(modinfo -F version "${ko}" 2>/dev/null)" || NV_RS_RELEASE=""
        fi
        if [ -z "${NV_RS_RELEASE}" ]; then
            echo "note: no stock nvidia-modeset.ko found for ${1}; assuming ${NV_RS_RELEASE_DEFAULT}" >&2
            NV_RS_RELEASE="${NV_RS_RELEASE_DEFAULT}"
        fi
    fi
    # shellcheck disable=SC2034 # NV_RS_FORM is read by the scripts that source this file
    case "${NV_RS_RELEASE}" in
        580.*) NV_RS_FORM=580 ;;
        *)
            if nv_rs_profile_sources_absent && [[ "${NV_RS_RELEASE}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
                echo "note: no driver profile sources in this checkout (${NV_RS_PROFILE_RS}); the nvidia_rs.ko" \
                    "used must have ${NV_RS_RELEASE} compiled in (checked before anything changes)" >&2
            elif ! nv_rs_is_profile_release "${NV_RS_RELEASE}"; then
                echo "error: driver release '${NV_RS_RELEASE}' is not supported by the nvidia_rs desktop (580.x or" \
                    "a compiled-in driver profile: $(nv_rs_profile_releases | paste -sd ' ' -)); for the 580 Stage 2" \
                    "stack alone set NV_RS_DRIVER_VERSION=580.178.04" >&2
                return 1
            fi
            NV_RS_FORM="${NV_RS_RELEASE%%.*}"
            ;;
    esac
}

# 0 when the nvidia_rs.ko KO has RELEASE's driver profile compiled in: its `nv_rs_profiles` (MODULE_INFO from
# kernel-open/nvidia/nv-rs-profiles.h, which tools/driver_profile.py generate writes with the registry) lists it.
# nv_rs_desktop_release checks the checkout, i.e. what a build of this tree has; this checks the module that is
# installed or loaded, which may come from another build.
nv_rs_check_core_profile() { # nv_rs_check_core_profile KO RELEASE
    local p
    p="$(modinfo -F nv_rs_profiles "$1" 2>/dev/null)" || p=""
    case " ${p} " in
        *" $2 "*) return 0 ;;
    esac
    if [ -z "${p}" ]; then
        echo "error: $1 states no driver profiles (built before nv_rs_profiles, or not an nvidia_rs.ko);" \
            "rebuild it: make modules" >&2
    else
        echo "error: $1 has the driver profiles ${p}, not $2; rebuild it from this checkout: make modules" >&2
    fi
    return 1
}

# The nvidia_rs parameters that select the release, on top of compat_chardev_major, pci_target and
# runtime_engines. A driver profile's form: as the trial of a profile (tools/ada_single_gpu_trial.sh INSMOD_ARGS,
# GSP_RM=<release>), which keeps gsp_abi=580.
nv_rs_release_args() { # nv_rs_release_args FORM DRIVER_VERSION
    case "$1" in
        580) printf '%s\n' "gsp_abi=580 driver_version=$2" ;;
        '' | *[!0-9]*) echo "error: unknown desktop release form '$1'" >&2; return 1 ;;
        *) printf '%s\n' "gsp_abi=580 ga10x_gsp_rm=$2 driver_version=$2" ;;
    esac
}

# 0 when the module's `version:` is RELEASE. Stock nvidia-modeset.ko hands the RM its NV_VERSION_STRING and the
# RM refuses a different one (615 nv-modeset-interface.c:162; the bridge follows it), and nvidia-drm.ko is
# refused by an nvidia-modeset.ko of another version (615 nvkms-kapi.c:4139). Both carry
# MODULE_VERSION(NV_VERSION_STRING) (615 nvidia-modeset-linux.c:2299, nvidia-drm-linux.c:78).
# Whether CONSUMER (the modeset bridge) loads against PROVIDER (nvidia_rs.ko): every nv_rs_* symbol it imports is
# exported there, with the same CRC where both record one (tools/check_module_pair.py). Run on the files a script is
# about to install or load, before anything is changed; WHAT names the pair in the refusal.
nv_rs_check_module_pair() { # nv_rs_check_module_pair CONSUMER PROVIDER WHAT [PROVIDER...]
    local consumer="$1" provider="$2" what="$3"
    shift 3
    if ! command -v python3 >/dev/null 2>&1 || ! command -v readelf >/dev/null 2>&1; then
        echo "error: python3 and readelf are needed to check that ${what} load together; nothing was changed" >&2
        return 1
    fi
    if ! python3 -I "$(dirname -- "${BASH_SOURCE[0]}")/check_module_pair.py" "${consumer}" "${provider}" "$@"; then
        echo "error: ${what} do not load together (above); nothing was changed" >&2
        return 1
    fi
}

# Whether the loaded MODULE is the build in KO: the GNU build ID the kernel shows for it (the note section as loaded,
# /sys/module/MODULE/notes/.note.gnu.build-id) equals KO's (readelf -n). Kbuild links every module with one; a module
# or kernel that shows none counts as not confirmed. Tests pass a fixture directory explicitly.
nv_rs_module_runs_file() { # nv_rs_module_runs_file MODULE KO [SYS_MODULE]
    local note="${3:-/sys/module}/$1/notes/.note.gnu.build-id" running file
    [ -r "${note}" ] || return 1
    # an ELF note: namesz, descsz and type (4 bytes each) and the name "GNU\0", then the ID
    running="$(od -An -v -tx1 -j 16 -- "${note}" | tr -d ' \n')" || return 1
    file="$(readelf -n -- "$2" 2>/dev/null | sed -n 's/.*Build ID: \([0-9a-f]*\).*/\1/p' | head -n 1)" || return 1
    [ -n "${running}" ] && [ "${running}" = "${file}" ]
}

nv_rs_check_release() { # nv_rs_check_release KO RELEASE
    local v
    v="$(modinfo -F version "$1" 2>/dev/null)" || v=""
    if [ "${v}" = "$2" ]; then
        return 0
    fi
    echo "error: $1 is version '${v:-<none>}', not $2" >&2
    return 1
}

# Loads what a stock module depends on (its modinfo `depends:`) except the NVIDIA modules that nvidia_rs and the
# bridge stand in for: `insmod <path>` resolves no dependencies. Without the stock nvidia.ko nothing else pulls in
# helpers such as drm_display_helper or drm_client_lib (on the user's Void 7.3 kernel nvidia_drm uses both, and
# `insmod nvidia-drm.ko` failed with "Unknown symbol in module" while only drm_ttm_helper and video were loaded).
# The list is read from the very file Stage 1 loads (an absolute path in the root-owned module tree: a driver
# profile's as modinfo resolved it at install, 580's canonical one), so a later change of the module index cannot pair the loaded
# file with another build's dependencies.
# nv_rs_stock_deps prints the list, one per line, and fails when the file cannot be read; a module without
# dependencies prints nothing and succeeds. Install and reload check both stock modules with it before any
# change, and nv_rs_load_stock_deps fails on a lookup or modprobe failure, so a reload stops before its teardown.
nv_rs_stock_deps() { # nv_rs_stock_deps PATH (the stock nvidia-modeset.ko or nvidia-drm.ko Stage 1 loads)
    local deps dep
    case "$1" in
        /*) ;;
        *) echo "error: nv_rs_stock_deps needs the module's absolute path, not '$1'" >&2; return 1 ;;
    esac
    if [ ! -f "$1" ] || ! deps="$(modinfo -F depends "$1" 2>/dev/null)"; then
        echo "error: $1 cannot be read: its dependencies are read from there" >&2
        return 1
    fi
    for dep in ${deps//,/ }; do
        case "${dep//-/_}" in
            nvidia | nvidia_modeset | nvidia_drm | nvidia_uvm) ;;
            *) printf '%s\n' "${dep}" ;;
        esac
    done
}
# Whether every dependency of the stock module PATH (nv_rs_stock_deps) can be loaded on kernel KVER: modprobe resolves
# it for that kernel without loading anything (--show-depends), and each module file it would insert is readable (its
# index can still name a file that was deleted since the last depmod) or it is built in. The Stage 1 hook loads them at
# boot (nv_rs_load_stock_deps) and stops before nvidia_rs when one is missing. Prints which and fails otherwise.
nv_rs_stock_deps_installed() { # nv_rs_stock_deps_installed KVER PATH
    local deps dep plan line found ko
    deps="$(nv_rs_stock_deps "$2")" || return 1
    for dep in ${deps}; do
        found=0
        if plan="$(modprobe --dry-run --show-depends --set-version="$1" "${dep}" 2> /dev/null)"; then
            found=1
            while IFS= read -r line; do
                case "${line}" in
                    "insmod "*)
                        ko="${line#insmod }"
                        ko="${ko%% *}"
                        [ -r "${ko}" ] || found=0
                        ;;
                    "builtin "*) ;;
                esac
            done <<< "${plan}"
            [ -n "${plan}" ] || found=0
        fi
        if [ "${found}" = 0 ]; then
            echo "error: ${dep}, a dependency of $2, cannot be loaded on $1 (modprobe --show-depends" \
                "--set-version=$1 ${dep}: not found, or a module file it names is missing); Stage 1 would stop" \
                "before loading nvidia_rs" >&2
            return 1
        fi
    done
}

nv_rs_load_stock_deps() { # nv_rs_load_stock_deps PATH (as nv_rs_stock_deps)
    local deps dep
    deps="$(nv_rs_stock_deps "$1")" || return 1
    for dep in ${deps}; do
        if ! modprobe "${dep}"; then
            echo "error: modprobe ${dep} (a dependency of $1) failed" >&2
            return 1
        fi
    done
}

# The compressed firmware suffixes kernel KVER's loader decompresses, one per line, as nv_rs_firmware_installed in
# kernel-open/nvidia/ga10x_adapter.c decides at build time: .zst with CONFIG_FW_LOADER_COMPRESS_ZSTD, .xz with
# CONFIG_FW_LOADER_COMPRESS_XZ (or CONFIG_FW_LOADER_COMPRESS before 5.19). Read from KVER's kernel configuration
# (/boot/config-KVER, the build tree's .config, or /proc/config.gz for the running kernel). Fails (1), printing nothing,
# when no configuration can be read: whether the kernel decompresses is then unknown, which is not the same as "no".
# NV_RS_FW_COMPRESSION (e.g. "zst xz", or empty) is the operator's statement instead of a configuration;
# NV_RS_KERNEL_CONFIG names the configuration for the offline tests.
nv_rs_fw_suffixes() { # nv_rs_fw_suffixes KVER
    local config="" candidate text major minor word
    if [ "${NV_RS_FW_COMPRESSION+set}" = set ]; then
        for word in ${NV_RS_FW_COMPRESSION}; do
            case "${word#.}" in zst | xz) printf '.%s\n' "${word#.}" ;; esac
        done
        return 0
    fi
    for candidate in "${NV_RS_KERNEL_CONFIG:-}" "/boot/config-$1" "/lib/modules/$1/build/.config" "/lib/modules/$1/config"; do
        if [ -n "${candidate}" ] && [ -r "${candidate}" ]; then config="${candidate}"; break; fi
    done
    if [ -n "${config}" ]; then
        text=$'\n'"$(cat "${config}" 2>/dev/null)" || return 1
    elif [ "$1" = "$(uname -r)" ] && [ -r /proc/config.gz ]; then
        text=$'\n'"$(gzip -dc /proc/config.gz 2>/dev/null)" || return 1
    else
        return 1
    fi
    [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS_ZSTD=y* ]] && echo .zst
    if [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS_XZ=y* ]]; then
        echo .xz
    elif [[ "${text}" == *$'\n'CONFIG_FW_LOADER_COMPRESS=y* ]]; then
        major="${1%%.*}" minor="${1#*.}" minor="${minor%%[!0-9]*}"
        if [[ "${major}" =~ ^[0-9]+$ ]] && [[ "${minor}" =~ ^[0-9]+$ ]] &&
           { [ "${major}" -lt 5 ] || { [ "${major}" = 5 ] && [ "${minor}" -lt 19 ]; }; }; then
            echo .xz
        fi
    fi
}

# Whether request_firmware finds RELATIVE_PATH for kernel KVER: first in firmware_class.path when it is set (the boot's
# command line: NV_RS_FW_CLASS_PATH when the caller set it, else the running kernel's parameter), then in
# the firmware root's updates/KVER, updates, KVER and the root itself (drivers/base/firmware_loader/main.c, fw_path),
# each as the file itself or in a compressed form KVER's loader decompresses (nv_rs_fw_suffixes).
# NV_RS_FIRMWARE_DIR overrides the root and NV_RS_FW_PATH_PARAM the parameter's file for the offline tests, whose
# sandbox cannot write /lib/firmware.
fw_file_exists() { # fw_file_exists KVER RELATIVE_PATH
    local dir suffix custom="" root="${NV_RS_FIRMWARE_DIR:-/lib/firmware}" suffixes
    # the installer sets NV_RS_FW_CLASS_PATH (empty: none) for the kernel it installs for; otherwise the running one's
    if [ "${NV_RS_FW_CLASS_PATH+set}" = set ]; then
        custom="${NV_RS_FW_CLASS_PATH}"
    else
        custom="$(cat "${NV_RS_FW_PATH_PARAM:-/sys/module/firmware_class/parameters/path}" 2>/dev/null || true)"
    fi
    # the kernel opens it from init's root, not from this script's working directory
    case "${custom}" in "" | /*) ;; *) custom="/${custom}" ;; esac
    local text known=1
    text="$(nv_rs_fw_suffixes "$1")" || known=0
    mapfile -t suffixes <<< "${text}"
    for dir in ${custom:+"${custom}"} "${root}/updates/$1" "${root}/updates" "${root}/$1" "${root}"; do
        for suffix in "" "${suffixes[@]}"; do
            if [ -r "${dir}/$2${suffix}" ]; then
                return 0
            fi
        done
    done
    # Only a compressed file, and whether KVER decompresses it is unknown: not "missing". Said so, and refused (2),
    # so the operator checks the kernel instead of the firmware.
    if [ "${known}" = 0 ]; then
        for dir in ${custom:+"${custom}"} "${root}/updates/$1" "${root}/updates" "${root}/$1" "${root}"; do
            for suffix in .zst .xz; do
                if [ -r "${dir}/$2${suffix}" ]; then
                    local option=XZ
                    [ "${suffix}" = .zst ] && option=ZSTD
                    echo "note: ${dir}/$2${suffix} is compressed, and whether kernel $1 decompresses ${suffix#.}" \
                        "firmware is unknown (no /boot/config-$1); install that configuration, or state it with" \
                        "NV_RS_FW_COMPRESSION=${suffix#.} if the kernel has CONFIG_FW_LOADER_COMPRESS_${option}=y" >&2
                    return 2
                fi
            done
        done
    fi
    return 1
}

# Prints the firmware files of the release that are missing (empty for 580: its files are checked per chip by
# the callers). A driver profile's release: GSP-RM and its ucodes, both required on AD10x (src/nvidia/kernel/
# ga10x_gsp.rs, RmFetchGspRmImages; the same names in 615.71.09, 620.85.02 and 621.73.03 nv-firmware.h), installed
# by that driver itself.
nv_rs_release_fw_missing() { # nv_rs_release_fw_missing KVER FORM RELEASE
    local fw
    [ "$2" != 580 ] || return 0
    for fw in gsp_ga10x.bin ucodes_ga10x.bin; do
        nv_rs_fw_problem "$1" "nvidia/$3/${fw}" "nvidia/$3/${fw}"
    done
}

# Prints LABEL (with a leading space) when firmware RELATIVE is not usable on kernel KVER: missing, or present only
# compressed while whether KVER decompresses it is unknown (fw_file_exists status 2), which is said as such. Prints
# nothing when it is usable. Several RELATIVE paths are alternatives: usable when one is.
nv_rs_fw_problem() { # nv_rs_fw_problem KVER RELATIVE... LABEL
    local kver="$1" label="${*: -1}" rel rc unknown=0
    shift
    for rel in "${@:1:$#-1}"; do
        rc=0
        fw_file_exists "${kver}" "${rel}" || rc=$?
        case "${rc}" in
            0) return 0 ;;
            2) unknown=1 ;;
        esac
    done
    if [ "${unknown}" = 1 ]; then
        printf ' %s (only compressed; whether %s decompresses it is unknown)' "${label}" "${kver}"
    else
        printf ' %s (missing)' "${label}"
    fi
}

# Checks the 580 boot ucodes a cold boot of PCI_BDF's chip needs, whatever the release (the AD10x SEC2 scrubber with
# the GSP bootloader and booters, the Blackwell GSP-FMC; src/nvidia/kernel/ga10x_gsp.rs). Prints what is missing and
# how to extract it and fails, unless NV_RS_ALLOW_MISSING_FW=1. WHAT says what the caller would do next.
# NV_RS_PCI_SYSFS overrides the PCI device directory (the offline tests).
nv_rs_boot_ucode_ok() { # nv_rs_boot_ucode_ok KVER PCI_BDF DRIVER_VER REPO_ROOT WHAT
    local dev_file="${NV_RS_PCI_SYSFS:-/sys/bus/pci/devices}/$2/device" dev_hex dev chip kind what missing="" fw hint
    [ -r "${dev_file}" ] || return 0
    dev_hex="$(cat "${dev_file}" 2>/dev/null || echo 0)"
    dev=$((dev_hex))
    if [ "${dev}" -ge $((0x2680)) ] && [ "${dev}" -le $((0x28ff)) ]; then
        chip=ad102 kind="Ada Lovelace" what="GSP boot/scrubber"
        for fw in bootloader-580.bin booter_load-580.bin booter_unload-580.bin; do
            missing+="$(nv_rs_fw_problem "$1" "nvidia/ad102/gsp/${fw}" "${fw}")"
        done
        missing+="$(nv_rs_fw_problem "$1" nvidia/ad102/gsp/scrubber-580.bin nvidia/ad102/sec2/scrubber-580.bin \
            scrubber-580.bin)"
    elif { [ "${dev}" -ge $((0x2b80)) ] && [ "${dev}" -le $((0x2dff)) ]; } ||
         { [ "${dev}" -ge $((0x2f00)) ] && [ "${dev}" -le $((0x2fff)) ]; }; then
        chip=gb202 kind="Blackwell" what="GSP-FMC"
        for fw in bootloader-580.bin fmc-580.bin; do
            missing+="$(nv_rs_fw_problem "$1" "nvidia/gb202/gsp/${fw}" "${fw}")"
        done
    fi
    [ -n "${missing}" ] || return 0
    hint="/usr/src/nvidia-$3/nvidia/nv-kernel.o_binary"
    if [ "${3#580}" = "$3" ] || [ ! -r "${hint}" ]; then
        hint="$(find /usr/src -maxdepth 3 -path '/usr/src/nvidia-580*/nvidia/nv-kernel.o_binary' 2>/dev/null | head -n 1 || true)"
        [ -n "${hint}" ] || hint="/usr/src/nvidia-580.178.04/nvidia/nv-kernel.o_binary"
    fi
    echo "error: ${kind} GPU ($2, dev=${dev_hex}) cannot use its cold-boot ucode in /lib/firmware/nvidia/${chip}/:${missing}" >&2
    echo "       Extract the 580 ${kind} ${what} ucode before $5:" >&2
    echo "         sudo python3 $4/tools/extract_gsp_boot_ucode.py --rm-object \"${hint}\" --chip ${chip} --out-dir /lib/firmware/nvidia" >&2
    if [ "${NV_RS_ALLOW_MISSING_FW:-0}" = 1 ]; then
        echo "       NV_RS_ALLOW_MISSING_FW=1: going on without it" >&2
        return 0
    fi
    echo "       Stage 1 cannot cold-boot the GPU without it (set NV_RS_ALLOW_MISSING_FW=1 to override)." >&2
    return 1
}

# --- The machine around the desktop: init system, display manager, module signatures ---
# Ubuntu runs systemd and GDM with Secure Boot and a MOK; Void Linux runs runit and its display manager as a runit
# service. The scripts differ only in how the boot hook is started, how the display manager is stopped and
# started, and whether the modules must be signed.

# Under runit the boot hook is started from a core service of its own: runit stage 1 (/etc/runit/1) sources every
# /etc/runit/core-services/*.sh once udev and the file systems are up, and stage 2 starts the display manager after
# that. /etc/rc.local stays as the administrator left it.
# shellcheck disable=SC2034 # read by the scripts that source this file
NV_RS_RUNIT_HOOK=/etc/runit/core-services/99-nvidia-rs-boot.sh

# install_desktop_boot.sh, uninstall_desktop_boot.sh and reload_stage1.sh share the boot hook, the menu and the
# installed nvidia_rs modules: one runs at a time (an exclusive lock held until the script exits), so none removes
# or replaces what another has just published.
nv_rs_desktop_lock() {
    exec 9> /run/nvidia-rs-desktop.lock || return 1
    if ! flock -n 9; then
        echo "error: another install_desktop_boot.sh / uninstall_desktop_boot.sh / reload_stage1.sh is running" >&2
        return 1
    fi
}

# From here on the script runs to its own end: Ctrl+C, a closed SSH session or terminal (which a stopped display
# manager may take along), and SIGTERM no longer stop it half way, where it has withdrawn the boot entries without
# publishing new ones, or torn the stack down with the display manager stopped. INT, TERM and HUP are ignored by the
# script and by the commands it starts (an ignored signal stays ignored across exec); every failure path the script
# has restores what it changed.
#
# Writes to a terminal that has gone fail, and under `set -e` such a failed echo would stop the script, so its
# standard output and standard error go, in order, through one pipe to a reader of its own that appends them to this
# run's log, PREFIX.XXXXXX (mktemp: a file of its own per run, which no later run truncates). The reader writes a
# regular file, so it neither stalls the script nor goes away with the terminal; it does not hold the lock (fd 9). It
# writes at most NV_RS_RUN_LOG_MAX bytes (the run writes a few KiB), and the logs of earlier runs of the same script
# are removed first (under the lock; one still being shown stays readable to that run), so the logs take little of
# /run. Should the log stop taking writes (the limit, or a full /run), the reader drains the rest, the script still
# runs to its end, and nv_rs_show_log says that the log is incomplete. The log is created and written once before the
# script changes anything: if that fails, this returns 1 and the caller stops with nothing changed. The operator can
# follow the log with tail -f; nv_rs_show_log, from the script's EXIT trap, shows it on the original standard error
# when the run ends. The last run's log stays in /run until the next run or boot.
NV_RS_RUN_LOG_MAX="${NV_RS_RUN_LOG_MAX:-262144}"
nv_rs_finish_uninterrupted() { # nv_rs_finish_uninterrupted PREFIX
    local log note
    rm -f -- "$1".??????
    if ! log="$(mktemp -- "$1.XXXXXX" 2>/dev/null)"; then
        echo "error: cannot create a log $1.XXXXXX; stopping before any change" >&2
        return 1
    fi
    note="note: from here on this run ignores Ctrl+C and a closed terminal and finishes on its own; its output goes to ${log} (follow it with: tail -f ${log}) and is shown here when the run ends"
    if ! printf '%s\n' "${note}" >> "${log}"; then
        echo "error: cannot write ${log}; stopping before any change" >&2
        return 1
    fi
    (echo "${note}" >&2) || true # a subshell: a reader that has gone may end it with SIGPIPE, not the script
    trap '' INT TERM HUP
    # the original standard error for nv_rs_show_log; /dev/null when the caller closed it (the failed dup's message
    # goes to that closed descriptor)
    exec 7>&2 || exec 7>/dev/null
    NV_RS_FINISH_LOG="${log}"
    # the reader's status: 0 when everything the script wrote is in the log
    exec > >(
        exec 9>&- 7>&-
        st=0
        head -c "${NV_RS_RUN_LOG_MAX}" >> "${log}" 2>/dev/null || st=$?
        [ "$(wc -c)" -eq 0 ] && [ "${st}" -eq 0 ]
    ) 2>&1
    NV_RS_FINISH_PID=$!
}

# The EXIT trap of a script that called nv_rs_finish_uninterrupted: waits until the log's reader is done, opens the log
# (fd 6) while the lock still keeps the next run from removing it, releases the lock, and copies the log through fd 6,
# past the note already shown, to the original standard error, followed by a note if the log is incomplete. All work is
# done by then: each of these writes is a process of its own that Ctrl+C, SIGTERM or a hangup ends (the script catches
# them for that, skips what is left of the report and stays to exit), so a stalled terminal or a caller's timeout cuts
# the report short but never changes the script's exit status. A terminal that has gone is ignored, and no diagnostic
# of this trap goes to it (a reader that has gone would end the shell with SIGPIPE). Nothing before that call.
nv_rs_show_log() {
    [ -n "${NV_RS_FINISH_LOG:-}" ] || return 0
    local complete=1 copy="" cut=0
    exec >&7 2>&7
    wait "${NV_RS_FINISH_PID}" 2>/dev/null || complete=0
    { exec 6< "${NV_RS_FINISH_LOG}"; } 2>/dev/null || { complete=0; exec 6< /dev/null; }
    exec 9>&-
    # caught, not ignored, before a write starts: the write gets the default action, and the script ends only it
    trap 'cut=1; [ -z "${copy}" ] || kill -TERM "${copy}" 2>/dev/null || true' INT TERM HUP
    tail -n +2 <&6 >&7 2>/dev/null &
    nv_rs_wait_report $!
    exec 6<&-
    if [ "${complete}" -eq 0 ] && [ "${cut}" -eq 0 ]; then
        printf '%s\n' "note: ${NV_RS_FINISH_LOG} is incomplete: it took no more writes (${NV_RS_RUN_LOG_MAX} bytes, or /run is full); the exit status is the run's" >&7 2>/dev/null &
        nv_rs_wait_report $!
    fi
}
nv_rs_wait_report() { # nv_rs_wait_report PID: waits for one write of nv_rs_show_log (its `copy`)
    copy="$1"
    # a signal that came before `copy` named the write found none to end: it ends the write now
    if [ "${cut}" -ne 0 ]; then
        kill -TERM "${copy}" 2>/dev/null || true
    fi
    while kill -0 "${copy}" 2>/dev/null; do
        wait "${copy}" 2>/dev/null || true
    done
    copy=""
}

# A file that GRUB, runit or a boot runs is replaced in one step, so a crash or a concurrent grub-mkconfig never sees
# part of it: the script writes the new content to the hidden copy beside FILE that nv_rs_staged prints (.NAME.new,
# which none of the globs of GRUB's /etc/grub.d or runit's core-services matches), as a command of its own under
# `set -e`, and nv_rs_publish then renames the copy over FILE. A write that fails stops the script before
# nv_rs_publish, with FILE unchanged; a later run overwrites the stale copy. A FILE that is a directory fails the rename
# (mv -T) rather than taking the copy inside it.
nv_rs_staged() { # nv_rs_staged FILE
    printf '%s/.%s.new\n' "$(dirname -- "$1")" "$(basename -- "$1")"
}
nv_rs_publish() { # nv_rs_publish FILE MODE
    local staged
    staged="$(nv_rs_staged "$1")"
    chmod "$2" "${staged}" && mv -fT -- "${staged}" "$1"
}
nv_rs_pair_keep() { # nv_rs_pair_keep FILE: where nv_rs_publish_pair keeps the FILE that goes with the installed SECOND
    printf '%s/.%s.old\n' "$(dirname -- "$1")" "$(basename -- "$1")"
}
# nv_rs_publish_pair FIRST SECOND MODE [PAIRS]: nv_rs_publish of both, as a pair. The FIRST that goes with the
# installed SECOND is kept beside it (nv_rs_pair_keep, a hard link: no copy, no space) until SECOND is in place; when a
# rename fails, that FIRST is put back, or FIRST removed when there was none. The kept file is removed only once FIRST
# and SECOND are a pair again (published, or put back): a call whose putting back failed leaves it, and the next call
# takes that file as the FIRST that goes with SECOND instead of linking the FIRST it finds, which is the failed call's
# new one. PAIRS, a command run as PAIRS SECOND CANDIDATE that exits 0 when CANDIDATE goes with SECOND and 1 when it
# does not, is asked which file that is: a kept file is taken only when it goes with the installed SECOND and the
# installed FIRST does not (a kept file a later install outdated, or one that goes with neither, is removed first), and
# a putting back that restores a FIRST PAIRS refused reports that the pair is not whole. Any other exit of PAIRS is a
# check that could not be made, not a mismatch: nothing is changed then, the kept file included. Without PAIRS a kept
# file counts as the one.
# 0: both replaced; 1: neither new file is installed, and FIRST goes with SECOND (the previous pair, or the one a
# failed call left apart, put back together); 2: FIRST does not go with SECOND, and the FIRST that does is kept at
# nv_rs_pair_keep FIRST (when there was one); 3: nothing changed, PAIRS could not check a file.
nv_rs_publish_pair() {
    local keep had=0 left=0 back=1 checked=0 first_goes=1 kept_goes=0
    keep="$(nv_rs_pair_keep "$1")"
    if [ -n "${4:-}" ] && [ -e "$2" ]; then
        checked=1
        if [ -e "$1" ]; then
            "$4" "$2" "$1" && first_goes=0 || first_goes=$?
        fi
        if [ -e "${keep}" ]; then
            "$4" "$2" "${keep}" && kept_goes=0 || kept_goes=$?
        fi
        if [ "${first_goes}" -gt 1 ] || [ "${kept_goes}" -gt 1 ]; then
            return 3
        fi
        if [ -e "${keep}" ] && [ "${first_goes}" -eq 0 ]; then
            rm -f -- "${keep}" || return 1
        elif [ -e "${keep}" ] && [ "${kept_goes}" -ne 0 ]; then
            rm -f -- "${keep}" || return 2
        fi
    fi
    if [ -e "${keep}" ]; then
        had=1
        left=1
    elif [ -e "$1" ]; then
        # the installed pair was apart already: putting it back does not make it whole
        if [ "${checked}" -eq 1 ] && [ "${first_goes}" -ne 0 ]; then
            back=2
        fi
        ln -- "$1" "${keep}" || return "${back}"
        had=1
    fi
    if ! nv_rs_publish "$1" "$3"; then
        if [ "${left}" -eq 0 ]; then
            rm -f -- "${keep}"
            return "${back}"
        fi
        mv -fT -- "${keep}" "$1" && return 1
        return 2
    fi
    if nv_rs_publish "$2" "$3"; then
        rm -f -- "${keep}"
        return 0
    fi
    if [ "${had}" -eq 1 ]; then
        mv -fT -- "${keep}" "$1" && return "${back}"
    else
        rm -f -- "$1" && return 1
    fi
    return 2
}

# PAIRS for nv_rs_publish_pair: whether the module CORE provides what BRIDGE imports (tools/check_module_pair.py),
# quietly: 0 yes, 1 no, 2 (or 127 without python3) when the modules could not be read. Needs python3 and readelf
# (nv_rs_check_module_pair refuses without them).
nv_rs_core_goes_with() { # nv_rs_core_goes_with BRIDGE CORE [PROVIDER...]
    python3 -I "$(dirname -- "${BASH_SOURCE[0]}")/check_module_pair.py" "$@" >/dev/null 2>&1
}

NV_RS_BOOT_HOOK=/usr/local/sbin/nvidia-rs-boot.sh
# A copy of the bridge running now, for this boot only (/run): the build reload_stage1.sh restores when a teardown
# fails and the installed bridge is not the one running (written by reload_stage1.sh and by install_desktop_boot.sh).
# Assigned here, never inherited: reload_stage1.sh removes its .new copy on exit.
NV_RS_RUNNING_BRIDGE=/run/nvidia-rs-running-bridge.ko
# Prints the form the installed boot hook loads and, for a driver profile's form, its release ("580 " or
# "615 615.71.09"); nothing without a hook. Read from the hook's own assignments, which install_desktop_boot.sh writes
# with printf %q (FORM= and, for a driver profile, DRIVER_VER=); the hook is never executed. A hook without FORM= was
# written by the 580-only scripts.
nv_rs_hook_release() {
    local form ver=""
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    form="$(sed -n 's/^FORM=\([0-9][0-9]*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1)"
    form="${form:-580}"
    if [ "${form}" != 580 ]; then
        ver="$(sed -n 's/^DRIVER_VER=\([0-9][0-9.]*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1)"
    fi
    printf '%s %s\n' "${form}" "${ver}"
}

# Prints the kernel release the installed boot hook was written for (its INSTALL_KVER=), nothing without one.
nv_rs_hook_kernel() {
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    sed -n 's/^INSTALL_KVER=\(.*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1
}

# Prints the GPU the installed boot hook binds (its PCI_BDF=), nothing without one.
nv_rs_hook_target() {
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 0
    sed -n 's/^PCI_BDF=\(.*\)$/\1/p' "${NV_RS_BOOT_HOOK}" | head -n 1
}

# 0 when an installed boot hook loads another form than FORM, or for a driver profile's form another release than
# RELEASE: it would refuse a bridge of FORM/RELEASE. Sets HOOK_FORM and HOOK_VER (empty without a hook).
nv_rs_hook_differs() { # nv_rs_hook_differs FORM RELEASE
    read -r HOOK_FORM HOOK_VER <<< "$(nv_rs_hook_release)"
    [ -n "${HOOK_FORM}" ] || return 1
    [ "${HOOK_FORM}" != "$1" ] || { [ "$1" != 580 ] && [ "${HOOK_VER}" != "$2" ]; }
}

# 0 when an installed 580 boot hook does not know how to resolve stock modules under STOCK_DIR
# (e.g. an older hook that only searches kernel/nvidia-580-open on a host using nvidia-580srv-open
# or proprietary nvidia-580). Matches complete directory tokens so nvidia-580 never matches nvidia-580-open.
nv_rs_hook_missing_580_dir() { # nv_rs_hook_missing_580_dir STOCK_DIR
    [ -f "${NV_RS_BOOT_HOOK}" ] || return 1
    [ "$1" = "nvidia-580-open" ] && return 1
    ! grep -Eq -- "(^|[[:space:]/\"'])$1([[:space:]/\"';]|$)" "${NV_RS_BOOT_HOOK}"
}

# 0 when a kernel-loadable GSP-RM firmware file for VER matching PCI_BDF's chip family is
# found by fw_file_exists; 2 when only a compressed file exists and kernel decompression
# support is unknown (preserving fw_file_exists's note on stderr); 1 when absent.
# Maps 580.x driver versions onto the exact GSP-RM release directory the R580 runtime loads
# (`580.196.07` for 580.196.07 except GA100 whose bundled Booters are 580.178.04-only, and
# `580.178.04` for all other 580.x releases; see ga10x_gsp.rs and gsp_ucode.rs).
nv_rs_gsp_image_present() { # nv_rs_gsp_image_present KVER VER PCI_BDF
    local kver="$1" ver="$2" bdf="$3" fw_ver="$2" dev_id=0 name rc unknown=0
    local dev_file="${NV_RS_PCI_SYSFS:-/sys/bus/pci/devices}/${bdf}/device"
    local names=(gsp_ga10x.bin gsp_tu10x.bin)
    case "${ver}" in
        580.196.07) fw_ver="580.196.07" ;;
        580.*)      fw_ver="580.178.04" ;;
    esac
    if [ -r "${dev_file}" ]; then
        dev_id=$(( $(cat "${dev_file}" 2>/dev/null || echo 0) ))
        if [ "${dev_id}" -ge $((0x2080)) ] && [ "${dev_id}" -le $((0x20ff)) ]; then
            names=(gsp_tu10x.bin)
            [ "${fw_ver}" = "580.196.07" ] && fw_ver="580.178.04"
        elif [ "${dev_id}" -ge $((0x1e00)) ] && [ "${dev_id}" -le $((0x21ff)) ]; then
            names=(gsp_tu10x.bin)
        elif [ "${dev_id}" -ge $((0x2200)) ]; then
            names=(gsp_ga10x.bin)
        fi
    fi
    for name in "${names[@]}"; do
        rc=0
        fw_file_exists "${kver}" "nvidia/${fw_ver}/${name}" || rc=$?
        if [ "${rc}" -eq 0 ]; then
            return 0
        elif [ "${rc}" -eq 2 ]; then
            # Stock path exists compressed with unknown kernel decompression;
            # match firmware_store.h (only falls back to nvdriver/ on -ENOENT).
            unknown=1
            continue
        fi
        rc=0
        fw_file_exists "${kver}" "nvdriver/${fw_ver}/${name}" || rc=$?
        case "${rc}" in
            0) return 0 ;;
            2) unknown=1 ;;
        esac
    done
    [ "${unknown}" = 1 ] && return 2
    return 1
}

# 0 when the nvidia_rs entries the menu offers are withdrawn before an install of FORM/RELEASE for kernel KVER
# replaces anything: the installed hook would refuse what the install puts in its place (nv_rs_hook_differs), there is
# no hook (an interrupted uninstall removes it first: the entries left have no known owner and may select a kernel the
# new hook refuses), or both are of a driver profile and the hook was written for another kernel (such a hook loads
# nothing in a kernel other than its INSTALL_KVER, whose stock modules it pins). A 580 hook loads from the booted kernel's module tree
# whatever kernel it was written for, so the entries of another kernel keep working with the hook a 580 install
# writes and stay published until its final regeneration, as long as that hook binds the same GPU (PCI_BDF): with
# another target an entry of another kernel would run a hook that may not bind there, so they are withdrawn. Sets
# HOOK_FORM, HOOK_VER, HOOK_KVER and HOOK_TARGET.
nv_rs_entries_withdrawn() { # nv_rs_entries_withdrawn FORM RELEASE KVER PCI_BDF
    HOOK_KVER="$(nv_rs_hook_kernel)"
    HOOK_TARGET="$(nv_rs_hook_target)"
    if nv_rs_hook_differs "$1" "$2" || [ ! -f "${NV_RS_BOOT_HOOK}" ]; then
        return 0
    fi
    if [ "$1" = 580 ]; then
        [ "${HOOK_TARGET}" != "$4" ]
    else
        [ "${HOOK_KVER}" != "$3" ] || [ "${HOOK_TARGET}" != "$4" ]
    fi
}

# Filter the managed GRUB source. Only a compatible 580 hook can keep booting another kernel while modules
# change. Keep an entry only if its single linux line names that other kernel explicitly.
nv_rs_filter_entries() { # nv_rs_filter_entries all|modules|stage2 FORM KVER
    awk -v mode="$1" -v form="$2" -v kver="$3" '
        /^menuentry \047/ && (mode != "stage2" || / \(Stage 2\)\047/) {
            entry = $0 ORS
            images = other = 0
            next
        }
        !entry { print; next }
        {
            entry = entry $0 ORS
            if ($1 ~ /^linux(16|efi)?$/) {
                images++
                image = $2
                other = sub(/^\/(boot\/)?vmlinuz-/, "", image) && image ~ /^[[:alnum:]_.+~-]+$/ && image != kver
            }
        }
        /^}/ {
            if (mode == "modules" && form == "580" && images == 1 && other)
                printf "%s", entry
            entry = ""
        }
    '
}

nv_rs_init_system() { # prints systemd or runit
    if [ -d /run/systemd/system ]; then
        echo systemd
    elif [ -d /run/runit ] || [ "$(readlink /sbin/init 2>/dev/null)" = runit-init ]; then
        echo runit
    else
        echo "error: neither systemd nor runit runs this machine" >&2
        return 1
    fi
}

# The display manager service: gdm3 under systemd; under runit the first enabled one in /var/service.
nv_rs_dm_service() { # nv_rs_dm_service INIT
    local dm
    case "$1" in
        systemd) echo gdm3 ;;
        runit)
            for dm in sddm gdm lightdm lxdm greetd ly; do
                if [ -e "/var/service/${dm}" ]; then
                    echo "${dm}"
                    return 0
                fi
            done
            echo "error: no display manager service enabled in /var/service" >&2
            return 1
            ;;
        *) echo "error: unknown init system '$1'" >&2; return 1 ;;
    esac
}

nv_rs_dm() { # nv_rs_dm INIT is-active|stop|start SERVICE
    case "$1:$2" in
        systemd:is-active) systemctl is-active --quiet "$3" ;;
        systemd:stop | systemd:start) systemctl "$2" "$3" ;;
        runit:is-active) sv status "$3" 2>/dev/null | grep -q '^run:' ;;
        runit:stop | runit:start) sv "$2" "$3" ;;
        *) echo "error: nv_rs_dm $*" >&2; return 1 ;;
    esac
}

# Prints the running kernel's lockdown file (securityfs brackets the active level, e.g. "none [integrity]
# confidentiality"), read from /sys/kernel/security or, when securityfs is not mounted there, from a private securityfs
# mount; prints "absent" when securityfs is readable but has no lockdown file (no lockdown LSM), and nothing when
# securityfs cannot be read at all.
nv_rs_lockdown_state() {
    local mnt
    if [ -r /sys/kernel/security/lockdown ]; then
        cat /sys/kernel/security/lockdown
        return 0
    fi
    if [ -d /sys/kernel/security ] && grep -qs ' /sys/kernel/security securityfs ' /proc/mounts; then
        echo absent
        return 0
    fi
    mnt="$(mktemp -d /run/nvidia-rs-securityfs.XXXXXX 2>/dev/null)" || return 0
    if mount -t securityfs securityfs "${mnt}" 2>/dev/null; then
        if [ -r "${mnt}/lockdown" ]; then cat "${mnt}/lockdown"; else echo absent; fi
        umount "${mnt}" 2>/dev/null || true
    fi
    rmdir "${mnt}" 2>/dev/null || true
}

# 0 when the running kernel loads only signed modules, or when that cannot be established: module.sig_enforce, an
# active lockdown at integrity or above (module_sig_check: LOCKDOWN_MODULE_SIGNATURE), a lockdown state that cannot be
# read (securityfs neither mounted nor mountable), or Secure Boot.
nv_rs_signature_required() {
    local sb
    if [ "$(cat /sys/module/module/parameters/sig_enforce 2>/dev/null)" = Y ]; then
        return 0
    fi
    case "$(nv_rs_lockdown_state)" in
        *"[none]"* | absent) ;;
        *) return 0 ;;
    esac
    # mokutil's answer when it gives one; when it fails (no EFI variable access, no shim), the EFI variable itself
    if command -v mokutil >/dev/null 2>&1 && sb="$(mokutil --sb-state 2>/dev/null)"; then
        case "${sb}" in
            *'SecureBoot enabled'*) return 0 ;;
            *) return 1 ;;
        esac
    fi
    sb="$(od -An -tu1 -j4 -N1 /sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c \
        2>/dev/null | tr -d ' ')"
    [ "${sb}" = 1 ]
}

# The words GRUB's `linux` command receives from its argument text TEXT, in NV_RS_GRUB_WORDS, as GRUB evaluates them
# (grub-core/script/yylex.l and grub_script_arglist_to_argv in script/execute.c): blanks (space, tab) separate words,
# a word that starts with # starts a comment to the end of the line; single quotes keep their text, double quotes
# take \$ \\ \" (and drop \newline), keep any other backslash; outside quotes \c is c. Quoted text is wildcard-escaped
# and the whole word unescaped again (\xHH stays), so quoted text arrives unchanged. Sets NV_RS_GRUB_WHY and fails (2)
# for text
# whose words depend on GRUB's state when the entry boots, which this cannot know: a variable ($, also in double
# quotes), an unterminated quote, a line break or a trailing backslash, the control characters | & ; < > { }, and a
# word GRUB may expand as a path pattern (it starts with / ( or * and has a wildcard or a backslash: commands/
# wildcard.c, whose unescape differs in \xHH at the end).
nv_rs_grub_words() { # nv_rs_grub_words TEXT
    local LC_ALL=C s="$1" i=0 j n c q e w
    n=${#s}
    NV_RS_GRUB_WORDS=()
    NV_RS_GRUB_WHY=""
    while :; do
        while [ "${i}" -lt "${n}" ] && [[ "${s:i:1}" == [$' \t'] ]]; do i=$((i + 1)); done
        if [ "${i}" -ge "${n}" ] || [ "${s:i:1}" = "#" ]; then return 0; fi
        e=""
        while [ "${i}" -lt "${n}" ]; do
            c="${s:i:1}"
            q=""
            case "${c}" in
                ' ' | $'\t') break ;;
                \\)
                    if [ $((i + 1)) -ge "${n}" ] || [ "${s:i+1:1}" = $'\n' ]; then
                        NV_RS_GRUB_WHY="a trailing backslash"
                        return 2
                    fi
                    e+="${s:i:2}"
                    i=$((i + 2))
                    continue
                    ;;
                "'")
                    j=$((i + 1))
                    while [ "${j}" -lt "${n}" ] && [ "${s:j:1}" != "'" ]; do q+="${s:j:1}"; j=$((j + 1)); done
                    if [ "${j}" -ge "${n}" ]; then NV_RS_GRUB_WHY="an unterminated quote"; return 2; fi
                    i=$((j + 1))
                    ;;
                '"')
                    j=$((i + 1))
                    while :; do
                        if [ "${j}" -ge "${n}" ]; then NV_RS_GRUB_WHY="an unterminated quote"; return 2; fi
                        c="${s:j:1}"
                        case "${c}" in
                            '"') break ;;
                            '$') NV_RS_GRUB_WHY="a GRUB variable"; return 2 ;;
                            \\)
                                case "${s:j+1:1}" in
                                    '$' | '"' | \\) q+="${s:j+1:1}"; j=$((j + 2)); continue ;;
                                    $'\n') j=$((j + 2)); continue ;;
                                esac
                                ;;
                        esac
                        q+="${c}"
                        j=$((j + 1))
                    done
                    i=$((j + 1))
                    ;;
                '$') NV_RS_GRUB_WHY="a GRUB variable"; return 2 ;;
                '|' | '&' | ';' | '<' | '>' | '{' | '}' | $'\n') NV_RS_GRUB_WHY="GRUB syntax (${c@Q})"; return 2 ;;
                *)
                    e+="${c}"
                    i=$((i + 1))
                    continue
                    ;;
            esac
            # wildcard_escape: \ * ? escaped, \xHH kept
            j=0
            while [ "${j}" -lt "${#q}" ]; do
                c="${q:j:1}"
                if [ "${c}" = \\ ] && [[ "${q:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                    e+="${q:j:4}"
                    j=$((j + 4))
                    continue
                fi
                case "${c}" in \\ | '*' | '?') e+=\\ ;; esac
                e+="${c}"
                j=$((j + 1))
            done
        done
        if [[ "${e}" == [/\(*]* && "${e}" == *[\\*?]* ]]; then
            NV_RS_GRUB_WHY="a GRUB path pattern (${e@Q})"
            return 2
        fi
        # wildcard_unescape: \c is c, \xHH stays
        w=""
        j=0
        while [ "${j}" -lt "${#e}" ]; do
            c="${e:j:1}"
            if [ "${c}" = \\ ]; then
                if [[ "${e:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                    w+="${e:j:4}"
                    j=$((j + 4))
                    continue
                fi
                j=$((j + 1))
                c="${e:j:1}"
            fi
            w+="${c}"
            j=$((j + 1))
        done
        NV_RS_GRUB_WORDS+=("${w}")
    done
}

# The kernel command line GRUB's `linux` command builds from the words WORD... (the image first): BOOT_IMAGE= and the
# words separated by spaces, each \ ' " escaped with a backslash (\xHH stays) and a word with a space in double quotes
# (grub_create_loader_cmdline, grub-core/lib/cmdline.c; loader/i386/linux.c).
nv_rs_grub_loader_cmdline() { # nv_rs_grub_loader_cmdline WORD...
    local LC_ALL=C w out="BOOT_IMAGE=" sep="" j c x
    for w in "$@"; do
        x=""
        j=0
        while [ "${j}" -lt "${#w}" ]; do
            c="${w:j:1}"
            if [ "${c}" = \\ ] && [[ "${w:j+1:3}" == x[0-9a-fA-F][0-9a-fA-F] ]]; then
                x+="${w:j:4}"
                j=$((j + 4))
                continue
            fi
            case "${c}" in \\ | "'" | '"') x+=\\ ;; esac
            x+="${c}"
            j=$((j + 1))
        done
        case "${w}" in *' '*) x="\"${x}\"" ;; esac
        out+="${sep}${x}"
        sep=" "
    done
    printf '%s' "${out}"
}

# The kernel's parameters on command line CMDLINE, in order, into NV_RS_KERNEL_PARAM_NAMES, NV_RS_KERNEL_PARAM_VALUES
# and NV_RS_KERNEL_PARAM_HAS_VALUE (1 when the argument has an =). The arguments are split as the kernel splits them
# (next_arg, lib/cmdline.c: spaces as isspace reads them, Latin-1 0xa0 included; double quotes group, one around the
# argument and one around the value are dropped) up to the first bare --, after which they belong to init
# (parse_args, kernel/params.c).
nv_rs_kernel_params() { # nv_rs_kernel_params CMDLINE
    local LC_ALL=C s="$1" n p=0 i c start quoted inq equals arg cut vs param value has_value sp
    printf -v sp ' \t\n\v\f\r\240'
    NV_RS_KERNEL_PARAM_NAMES=()
    NV_RS_KERNEL_PARAM_VALUES=()
    NV_RS_KERNEL_PARAM_HAS_VALUE=()
    n=${#s}
    while :; do
        while [ "${p}" -lt "${n}" ] && [[ "${sp}" == *"${s:p:1}"* ]]; do p=$((p + 1)); done
        [ "${p}" -lt "${n}" ] || return 0
        quoted=0
        inq=0
        if [ "${s:p:1}" = '"' ]; then
            p=$((p + 1))
            quoted=1
            inq=1
        fi
        start=${p}
        i=0
        equals=0
        while [ $((start + i)) -lt "${n}" ]; do
            c="${s:start+i:1}"
            if [ "${inq}" = 0 ] && [[ "${sp}" == *"${c}"* ]]; then break; fi
            if [ "${equals}" = 0 ] && [ "${c}" = = ]; then equals=${i}; fi
            if [ "${c}" = '"' ]; then inq=$((1 - inq)); fi
            i=$((i + 1))
        done
        arg="${s:start:i}"
        p=$((start + i + 1))
        cut=${i}
        if [ "${equals}" = 0 ]; then
            has_value=0
        else
            has_value=1
            vs=$((equals + 1))
            if [ "${arg:vs:1}" = '"' ]; then
                vs=$((vs + 1))
                if [ "${arg:i-1:1}" = '"' ]; then cut=$((i - 1)); fi
            fi
        fi
        if [ "${quoted}" = 1 ] && [ "${i}" -gt 0 ] && [ "${arg:i-1:1}" = '"' ]; then cut=$((i - 1)); fi
        if [ "${has_value}" = 0 ]; then
            param="${arg:0:cut}"
            [ "${param}" != "--" ] || return 0
            value=""
        else
            param="${arg:0:equals}"
            value=""
            if [ "${cut}" -gt "${vs}" ]; then value="${arg:vs:cut-vs}"; fi
        fi
        NV_RS_KERNEL_PARAM_NAMES+=("${param}")
        NV_RS_KERNEL_PARAM_VALUES+=("${value}")
        NV_RS_KERNEL_PARAM_HAS_VALUE+=("${has_value}")
    done
}

# Prints the first parameter of the kernel command line CMDLINE that makes that boot load only signed modules, and
# fails (1) when there is none. The parameters are the kernel's (nv_rs_kernel_params). Names compare with - and _
# alike (parameq). Enforcing: module.sig_enforce, bare (true) or with a value kstrtobool reads as true; it is
# bool_enable_only, so a later false does not clear it (kernel/module/signing.c, kernel/params.c); or
# lockdown=integrity|confidentiality (security/lockdown/lockdown.c; module_sig_check refuses unsigned modules from
# integrity up).
nv_rs_kernel_cmdline_enforces_signatures() { # nv_rs_kernel_cmdline_enforces_signatures CMDLINE
    local k param value has_value
    local -a NV_RS_KERNEL_PARAM_NAMES=() NV_RS_KERNEL_PARAM_VALUES=() NV_RS_KERNEL_PARAM_HAS_VALUE=()
    nv_rs_kernel_params "$1"
    for k in "${!NV_RS_KERNEL_PARAM_NAMES[@]}"; do
        param="${NV_RS_KERNEL_PARAM_NAMES[k]}"
        value="${NV_RS_KERNEL_PARAM_VALUES[k]}"
        has_value="${NV_RS_KERNEL_PARAM_HAS_VALUE[k]}"
        case "${param//-/_}" in
            module.sig_enforce)
                if [ "${has_value}" = 1 ]; then
                    case "${value}" in [eEyYtT1]* | [oO][nN]*) ;; *) continue ;; esac
                fi
                ;;
            lockdown)
                [ "${has_value}" = 1 ] || continue
                case "${value}" in integrity | confidentiality) ;; *) continue ;; esac
                ;;
            *) continue ;;
        esac
        if [ "${has_value}" = 1 ]; then printf '%s=%s\n' "${param}" "${value}"; else printf '%s\n' "${param}"; fi
        return 0
    done
    return 1
}

# Prints the first kernel parameter that makes a boot of the GRUB `linux` command with the argument text TEXT (the
# image first, as on the entry's linux line) load only signed modules, and fails (1) when there is none: the text as
# GRUB evaluates it (nv_rs_grub_words), the command line GRUB builds from it (nv_rs_grub_loader_cmdline), the
# parameters the kernel reads from that (nv_rs_kernel_cmdline_enforces_signatures). Prints why and fails (2) when
# the text cannot be evaluated without booting it. Secure Boot and CONFIG_MODULE_SIG_FORCE are not on the command
# line: nv_rs_signature_required reads them from the running kernel, the one the entries boot.
nv_rs_cmdline_enforces_signatures() { # nv_rs_cmdline_enforces_signatures TEXT
    local -a NV_RS_GRUB_WORDS=()
    local NV_RS_GRUB_WHY=""
    if ! nv_rs_grub_words "$1"; then
        printf '%s\n' "${NV_RS_GRUB_WHY}"
        return 2
    fi
    nv_rs_kernel_cmdline_enforces_signatures "$(nv_rs_grub_loader_cmdline "${NV_RS_GRUB_WORDS[@]}")"
}

# Prints the firmware_class.path a boot of the GRUB `linux` command with the argument text TEXT sets (empty when none),
# evaluated as nv_rs_cmdline_enforces_signatures evaluates it. A later value replaces an earlier one, but only one the
# kernel accepts: the parameter is a 256-byte module_param_string (drivers/base/firmware_loader/main.c), whose
# param_set_copystring refuses a value of 256 bytes or more and keeps the one before. A relative path is resolved
# from the root, as the kernel opens firmware from init's root (kernel_read_file_from_path_initns). Fails (2) when the
# text cannot be evaluated without booting it.
nv_rs_cmdline_firmware_path() { # nv_rs_cmdline_firmware_path TEXT
    local -a NV_RS_GRUB_WORDS=() NV_RS_KERNEL_PARAM_NAMES=() NV_RS_KERNEL_PARAM_VALUES=() NV_RS_KERNEL_PARAM_HAS_VALUE=()
    local NV_RS_GRUB_WHY="" k path="" value
    nv_rs_grub_words "$1" || return 2
    nv_rs_kernel_params "$(nv_rs_grub_loader_cmdline "${NV_RS_GRUB_WORDS[@]}")"
    for k in "${!NV_RS_KERNEL_PARAM_NAMES[@]}"; do
        if [ "${NV_RS_KERNEL_PARAM_NAMES[k]//-/_}" = firmware_class.path ] && [ "${NV_RS_KERNEL_PARAM_HAS_VALUE[k]}" = 1 ]; then
            value="${NV_RS_KERNEL_PARAM_VALUES[k]}"
            if [ "$(LC_ALL=C; printf '%s' "${#value}")" -lt 256 ]; then
                path="${value}"
            fi
        fi
    done
    case "${path}" in "" | /*) ;; *) path="/${path}" ;; esac
    printf '%s' "${path}"
}

# Adds to NV_RS_ENTRY_CMDLINES the argument text of the linux command (the image first, as GRUB reads it:
# nv_rs_cmdline_enforces_signatures) of each nvidia_rs desktop entry (nv_rs_desktop=) of the menu GRUB boots and of
# the managed source its next regeneration publishes: the entries that load the installed modules. The text is kept
# as written, without the command word: quoting and blanks are GRUB's to evaluate. GRUB reads a command on as long as
# a line ends in an unescaped backslash (an odd number of them), so the lines of such a command are taken together,
# with their backslash and line break, which nv_rs_cmdline_enforces_signatures evaluates as GRUB does or refuses. A
# comment line (its first word begins with #) ends at its line break whatever it ends in, as GRUB's does.
# Fails with a message when a menu file exists but cannot be read: a scan that missed its entries would let the
# unsigned opt-out pass an entry that enforces signatures. A scan without managed entries adds nothing and succeeds.
nv_rs_add_published_cmdlines() {
    local file
    for file in "${NV_RS_GRUB_CFG:-}" /boot/grub/grub.cfg /boot/grub2/grub.cfg /etc/grub.d/42_nvidia_rs; do
        if [ -z "${file}" ] || [ ! -f "${file}" ]; then continue; fi
        if ! nv_rs_add_published_from "${file}" 2>/dev/null; then
            echo "error: cannot read ${file}, whose boot entries may load these modules" >&2
            return 1
        fi
    done
}

# nv_rs_add_published_cmdlines for one menu file; fails when FILE cannot be opened.
nv_rs_add_published_from() { # nv_rs_add_published_from FILE
    local line cmd="" more=0 trail
    {
        while IFS= read -r line || [ -n "${line}" ]; do
            if [ "${more}" = 1 ]; then
                cmd+=$'\n'"${line}"
            else
                cmd="${line}"
                if [[ "${line}" =~ ^[[:blank:]]*# ]]; then
                    continue
                fi
            fi
            trail="${line##*[!\\]}"
            if [ $((${#trail} % 2)) = 1 ]; then
                more=1
                continue
            fi
            more=0
            nv_rs_add_published_command "${cmd}"
        done
        # a command whose last line ends in a backslash still counts
        if [ "${more}" = 1 ]; then nv_rs_add_published_command "${cmd}"; fi
    } < "${file}"
}

# Adds the argument text of the GRUB command CMD (its lines joined) when it is a linux command of an nvidia_rs entry.
nv_rs_add_published_command() { # nv_rs_add_published_command CMD
    local rest="${1#"${1%%[![:blank:]]*}"}" word
    word="${rest%%[[:space:]]*}"
    case "${word}" in
        linux | linux16 | linuxefi) ;;
        *) return 0 ;;
    esac
    [[ "$1" == *nv_rs_desktop=* ]] || return 0
    rest="${rest#"${word}"}"
    NV_RS_ENTRY_CMDLINES+=("${rest#"${rest%%[![:blank:]]*}"}")
}

# The linux-command argument text (nv_rs_cmdline_enforces_signatures) of the boot entries that load the modules the
# caller installs: the ones it publishes and nv_rs_add_published_cmdlines. Set by the caller before
# nv_rs_unsigned_allowed.
NV_RS_ENTRY_CMDLINES=()

# Signing is required. NV_RS_ALLOW_UNSIGNED=1 is the operator's explicit statement that the modules may stay
# unsigned: it is honored only on a running kernel that loads unsigned modules (nv_rs_signature_required), and only
# when no boot entry that loads these modules (NV_RS_ENTRY_CMDLINES) enforces signatures on its kernel command line
# (nv_rs_cmdline_enforces_signatures), nor has a linux line whose evaluation depends on GRUB's state at boot. Prints
# why and fails when unsigned modules are not allowed; the callers stop then, before anything is replaced.
nv_rs_unsigned_allowed() {
    local cmdline enforcing rc
    [ "${NV_RS_ALLOW_UNSIGNED:-0}" = 1 ] || return 1
    if nv_rs_signature_required; then
        echo "error: NV_RS_ALLOW_UNSIGNED=1, but the running kernel loads only signed modules" \
            "(module.sig_enforce, lockdown or Secure Boot)" >&2
        return 1
    fi
    for cmdline in "${NV_RS_ENTRY_CMDLINES[@]}"; do
        rc=0
        enforcing="$(nv_rs_cmdline_enforces_signatures "${cmdline}")" || rc=$?
        if [ "${rc}" = 0 ]; then
            echo "error: NV_RS_ALLOW_UNSIGNED=1, but a boot entry that loads these modules enforces signatures" \
                "(${enforcing} on its kernel command line): sign the modules (MOK_KEY/MOK_CERT) and run without" \
                "NV_RS_ALLOW_UNSIGNED, or remove it from GRUB_CMDLINE_LINUX* and regenerate the menu" >&2
            return 1
        elif [ "${rc}" != 1 ]; then
            echo "error: NV_RS_ALLOW_UNSIGNED=1, but whether a boot entry that loads these modules enforces" \
                "signatures depends on how GRUB evaluates its linux line (${enforcing}): sign the modules" \
                "(MOK_KEY/MOK_CERT) and run without NV_RS_ALLOW_UNSIGNED" >&2
            return 1
        fi
    done
}

# Selects how the GRUB menu is regenerated, before anything is changed: update-grub where the distribution has it
# (Debian/Ubuntu; Void ships one too; it writes /boot/grub/grub.cfg, which that GRUB reads), else grub-mkconfig (or
# grub2-mkconfig) writing the configuration file GRUB reads. That file must be unambiguous: with both
# /boot/grub/grub.cfg and /boot/grub2/grub.cfg present, writing the one GRUB does not read would let an uninstall remove
# the hook while the active menu still offers its entries, so the operator names it (NV_RS_GRUB_MENU). Sets
# NV_RS_GRUB_CFG and NV_RS_GRUB_MKCONFIG (empty for update-grub); fails when there is neither tool, no menu, or two.
nv_rs_grub_select() {
    local mk cfg
    local -a menus=()
    NV_RS_GRUB_MKCONFIG=""
    if command -v update-grub >/dev/null 2>&1; then
        NV_RS_GRUB_CFG=/boot/grub/grub.cfg
        return 0
    fi
    for mk in grub-mkconfig grub2-mkconfig; do
        if command -v "${mk}" >/dev/null 2>&1; then
            NV_RS_GRUB_MKCONFIG="${mk}"
            break
        fi
    done
    if [ -z "${NV_RS_GRUB_MKCONFIG}" ]; then
        echo "error: no update-grub, and no grub-mkconfig/grub2-mkconfig" >&2
        return 1
    fi
    for cfg in /boot/grub/grub.cfg /boot/grub2/grub.cfg; do
        if [ -f "${cfg}" ]; then menus+=("${cfg}"); fi
    done
    if [ -n "${NV_RS_GRUB_MENU:-}" ]; then
        for cfg in "${menus[@]}"; do
            if [ "${cfg}" = "${NV_RS_GRUB_MENU}" ]; then
                NV_RS_GRUB_CFG="${cfg}"
                return 0
            fi
        done
        echo "error: NV_RS_GRUB_MENU=${NV_RS_GRUB_MENU} is not an existing /boot/grub/grub.cfg or /boot/grub2/grub.cfg" >&2
        return 1
    fi
    case "${#menus[@]}" in
        1)
            NV_RS_GRUB_CFG="${menus[0]}"
            return 0
            ;;
        0) echo "error: ${NV_RS_GRUB_MKCONFIG} found, but no /boot/grub/grub.cfg or /boot/grub2/grub.cfg" >&2 ;;
        *)
            echo "error: both /boot/grub/grub.cfg and /boot/grub2/grub.cfg exist; set NV_RS_GRUB_MENU to the one GRUB" \
                "boots from (its prefix: grub-editenv list, or the 'prefix' GRUB shows), nothing was changed" >&2
            ;;
    esac
    return 1
}

# Regenerates the GRUB menu the way nv_rs_grub_select chose.
nv_rs_grub_update() {
    if [ -z "${NV_RS_GRUB_MKCONFIG}" ]; then
        update-grub
    else
        "${NV_RS_GRUB_MKCONFIG}" -o "${NV_RS_GRUB_CFG}"
    fi
}

# Signs the modules with tools/sign_modules.sh. A missing signing key is an error unless nv_rs_unsigned_allowed.
nv_rs_sign_modules() { # nv_rs_sign_modules REPO_ROOT KO...
    local root="$1" optional=0
    shift
    if nv_rs_unsigned_allowed 2>/dev/null; then
        optional=1
    fi
    NV_RS_SIGN_OPTIONAL="${optional}" bash "${root}/tools/sign_modules.sh" "$@"
}

# Unsigned 32-bit decimal check (0..4294967295) without Bash 64-bit wraparound or octal parsing.
nv_rs_is_u32_dec() {
    local v="$1"
    local LC_ALL=C
    [[ "$v" =~ ^[0-9]+$ ]] || return 1
    v="${v#"${v%%[!0]*}"}"
    [ -n "$v" ] || return 0
    [ "${#v}" -lt 10 ] && return 0
    [ "${#v}" -eq 10 ] && [[ ! "$v" > "4294967295" ]]
}

# Parses an unsigned 32-bit integer in Linux kstrtouint(val, 0, ...) format (optional leading '+',
# decimal, 0-octal, or 0x-hex) without Bash 64-bit wraparound and prints its canonical decimal value.
nv_rs_parse_u32_any() {
    local v="$1" body
    local LC_ALL=C
    v="${v#+}"
    [ -n "$v" ] || return 1
    if [[ "$v" =~ ^0[xX] ]]; then
        [[ "$v" =~ ^0[xX][0-9a-fA-F]+$ ]] || return 1
        body="${v:2}"
        body="${body#"${body%%[!0]*}"}"
        if [ -z "$body" ]; then
            printf '0\n'
            return 0
        fi
        [ "${#body}" -le 8 ] || return 1
        printf '%u\n' "$(( 16#$body ))"
        return 0
    fi
    if [[ "$v" =~ ^0. ]]; then
        # Once octal syntax is selected (leading '0' followed by more characters), reject
        # non-octal digits such as '08' instead of falling back to decimal.
        [[ "$v" =~ ^0[0-7]+$ ]] || return 1
        body="${v#"${v%%[!0]*}"}"
        if [ -z "$body" ]; then
            printf '0\n'
            return 0
        fi
        if [ "${#body}" -lt 11 ] || { [ "${#body}" -eq 11 ] && [[ ! "$body" > "37777777777" ]]; }; then
            printf '%u\n' "$(( 8#$body ))"
            return 0
        fi
        return 1
    fi
    nv_rs_is_u32_dec "$v" || return 1
    printf '%u\n' "$(( 10#$v ))"
}

# Splits a modprobe options line into whitespace-separated tokens while keeping single- or
# double-quoted values intact as single tokens. Fails closed (returns 1) on an unclosed quote.
nv_rs_split_option_tokens() {
    local line="$1"
    local i=0 len=${#line} ch quote="" tok=""
    NV_RS_OPT_TOKENS=()
    while [ "$i" -lt "$len" ]; do
        ch="${line:i:1}"
        if [ -n "$quote" ]; then
            if [ "$ch" = "$quote" ]; then
                quote=""
            else
                tok+="$ch"
            fi
        else
            case "$ch" in
                '"'|"'") quote="$ch" ;;
                [[:space:]])
                    if [ -n "$tok" ]; then
                        NV_RS_OPT_TOKENS+=("$tok")
                        tok=""
                    fi
                    ;;
                *) tok+="$ch" ;;
            esac
        fi
        i=$(( i + 1 ))
    done
    [ -z "$quote" ] || return 1
    if [ -n "$tok" ]; then
        NV_RS_OPT_TOKENS+=("$tok")
    fi
}

# Records the latest raw NVreg_DeviceFile{UID,GID,Mode} assignment so precedence (later
# modprobe.d files and /proc/cmdline) is resolved before validating the winning value.
nv_rs_record_devfile_opt() {
    local k="${1//-/_}" v="$2"
    case "$k" in
        NVreg_DeviceFileUID)  NV_RS_CFG_UID_SET=1;  NV_RS_CFG_UID_RAW="$v" ;;
        NVreg_DeviceFileGID)  NV_RS_CFG_GID_SET=1;  NV_RS_CFG_GID_RAW="$v" ;;
        NVreg_DeviceFileMode) NV_RS_CFG_MODE_SET=1; NV_RS_CFG_MODE_RAW="$v" ;;
    esac
}

# Parses a single modprobe.d .conf file for `options nvidia_rs ...` lines (handling
# backslash-newline continuations and full-line # comments per modprobe.d(5)).
nv_rs_parse_modprobe_conf_file() {
    local path="$1" raw="" logical="" trail="" trimmed="" kw="" mod="" rest="" tok="" eof=0
    if [ ! -r "$path" ]; then
        echo "error: cannot read modprobe config ${path}" >&2
        return 1
    fi
    while [ "$eof" -eq 0 ]; do
        if IFS= read -r raw; then
            raw="${raw%$'\r'}"
            trail="${raw##*[!\\]}"
            if [ $(( ${#trail} % 2 )) -eq 1 ]; then
                logical+="${raw%\\}"
                continue
            fi
            logical+="$raw"
        else
            eof=1
            raw="${raw%$'\r'}"
            logical+="$raw"
        fi
        trimmed="${logical#"${logical%%[![:space:]]*}"}"
        logical=""
        case "$trimmed" in
            ""|\#*) continue ;;
        esac
        read -r kw mod rest <<< "$trimmed"
        [ "$kw" = "options" ] || continue
        mod="${mod//-/_}"
        [ "$mod" = "nvidia_rs" ] || continue
        nv_rs_split_option_tokens "$rest" || {
            echo "error: malformed modprobe options line in ${path} for nvidia_rs" >&2
            return 1
        }
        for tok in "${NV_RS_OPT_TOKENS[@]}"; do
            if [[ "$tok" == *=* ]]; then
                nv_rs_record_devfile_opt "${tok%%=*}" "${tok#*=}"
            else
                nv_rs_record_devfile_opt "$tok" ""
            fi
        done
    done < "$path"
}

# Collects configured NVreg_DeviceFile{UID,GID,Mode} options for nvidia_rs from modprobe.d
# configuration files (without invoking modprobe --showconfig, which also parses /proc/cmdline
# past bare "--") and a kernel command line (either `--cmdline STR` or /proc/cmdline) into
# NV_RS_CONFIGURED_DEVFILE_ARGS (canonical decimal key=value arguments for insmod). Applies
# precedence before validating the winning values; fails closed on unreadable config files,
# invalid winning values, or the 4294967295 UID/GID sentinel.
nv_rs_collect_configured_devfile_args() {
    local use_explicit_cmdline=0 explicit_cmdline=""
    if [ "${1:-}" = "--cmdline" ]; then
        use_explicit_cmdline=1
        explicit_cmdline="${2:-}"
    fi
    local cmdline_file="${NV_RS_PROC_CMDLINE:-/proc/cmdline}"
    local -a cfg_paths=() bases=()
    local -A seen=() path_by_base=()
    local p="" f="" base="" parsed=""
    NV_RS_CFG_UID_SET=0
    NV_RS_CFG_GID_SET=0
    NV_RS_CFG_MODE_SET=0
    NV_RS_CFG_UID_RAW=""
    NV_RS_CFG_GID_RAW=""
    NV_RS_CFG_MODE_RAW=""
    NV_RS_CONFIGURED_DEVFILE_ARGS=()

    if [ -n "${NV_RS_MODPROBE_CONFIG_DIR:-}" ]; then
        IFS=: read -r -a cfg_paths <<< "${NV_RS_MODPROBE_CONFIG_DIR}"
    else
        cfg_paths=(/etc/modprobe.d /run/modprobe.d /usr/local/lib/modprobe.d /usr/lib/modprobe.d /lib/modprobe.d)
    fi
    for p in "${cfg_paths[@]}"; do
        if [ -d "$p" ]; then
            for f in "$p"/*.conf; do
                [ -e "$f" ] || [ -L "$f" ] || continue
                [ -d "$f" ] && continue
                base="${f##*/}"
                if [ -z "${seen["$base"]+x}" ]; then
                    seen["$base"]=1
                    if [ -e "$f" ]; then
                        path_by_base["$base"]="$f"
                        bases+=("$base")
                    fi
                fi
            done
        elif [ -e "$p" ] && [ ! -d "$p" ]; then
            nv_rs_parse_modprobe_conf_file "$p" || return 1
        fi
    done
    if [ "${#bases[@]}" -gt 1 ]; then
        local LC_ALL=C i j key
        for (( i = 1; i < ${#bases[@]}; i++ )); do
            key="${bases[i]}"
            j=$(( i - 1 ))
            while [ "$j" -ge 0 ] && [[ "${bases[j]}" > "$key" ]]; do
                bases[j + 1]="${bases[j]}"
                j=$(( j - 1 ))
            done
            bases[j + 1]="$key"
        done
    fi
    for base in "${bases[@]}"; do
        nv_rs_parse_modprobe_conf_file "${path_by_base["$base"]}" || return 1
    done

    local cmdline=""
    if [ "$use_explicit_cmdline" -eq 1 ]; then
        cmdline="$explicit_cmdline"
    elif [ -e "$cmdline_file" ]; then
        if [ ! -r "$cmdline_file" ]; then
            echo "error: cannot read ${cmdline_file} for configured DeviceFile options" >&2
            return 1
        fi
        IFS= read -r cmdline < "$cmdline_file" || true
    fi
    if [ -n "$cmdline" ]; then
        local k param value has_value
        local -a NV_RS_KERNEL_PARAM_NAMES=() NV_RS_KERNEL_PARAM_VALUES=() NV_RS_KERNEL_PARAM_HAS_VALUE=()
        # Parse kernel cmdline identically to Linux lib/cmdline.c next_arg() + kernel/params.c
        # parse_args() (double quotes only, stopping at the first bare "--").
        nv_rs_kernel_params "$cmdline"
        for k in "${!NV_RS_KERNEL_PARAM_NAMES[@]}"; do
            param="${NV_RS_KERNEL_PARAM_NAMES[k]}"
            value="${NV_RS_KERNEL_PARAM_VALUES[k]}"
            has_value="${NV_RS_KERNEL_PARAM_HAS_VALUE[k]}"
            case "${param//-/_}" in
                nvidia_rs.NVreg_DeviceFileUID|nvidia_rs.NVreg_DeviceFileGID|nvidia_rs.NVreg_DeviceFileMode)
                    if [ "${has_value}" = 1 ]; then
                        nv_rs_record_devfile_opt "${param#*.}" "${value}"
                    else
                        nv_rs_record_devfile_opt "${param#*.}" ""
                    fi
                    ;;
            esac
        done
    fi

    if [ "$NV_RS_CFG_UID_SET" -eq 1 ]; then
        parsed="$(nv_rs_parse_u32_any "$NV_RS_CFG_UID_RAW")" || {
            echo "error: invalid configured NVreg_DeviceFileUID='${NV_RS_CFG_UID_RAW}'" >&2
            return 1
        }
        if [ "$parsed" -eq 4294967295 ]; then
            echo "error: unsupported sentinel NVreg_DeviceFileUID=4294967295" >&2
            return 1
        fi
        NV_RS_CONFIGURED_DEVFILE_ARGS+=("NVreg_DeviceFileUID=${parsed}")
    fi
    if [ "$NV_RS_CFG_GID_SET" -eq 1 ]; then
        parsed="$(nv_rs_parse_u32_any "$NV_RS_CFG_GID_RAW")" || {
            echo "error: invalid configured NVreg_DeviceFileGID='${NV_RS_CFG_GID_RAW}'" >&2
            return 1
        }
        if [ "$parsed" -eq 4294967295 ]; then
            echo "error: unsupported sentinel NVreg_DeviceFileGID=4294967295" >&2
            return 1
        fi
        NV_RS_CONFIGURED_DEVFILE_ARGS+=("NVreg_DeviceFileGID=${parsed}")
    fi
    if [ "$NV_RS_CFG_MODE_SET" -eq 1 ]; then
        parsed="$(nv_rs_parse_u32_any "$NV_RS_CFG_MODE_RAW")" || {
            echo "error: invalid configured NVreg_DeviceFileMode='${NV_RS_CFG_MODE_RAW}'" >&2
            return 1
        }
        NV_RS_CONFIGURED_DEVFILE_ARGS+=("NVreg_DeviceFileMode=${parsed}")
    fi
    return 0
}

# Reads live NVreg_DeviceFile{UID,GID,Mode} parameters from /sys/module/nvidia_rs/parameters
# into NV_RS_DEVFILE_{UID,GID,MODE_RAW,MODE_OCT}. Sets NV_RS_DEVFILE_POLICY_PRESENT=1 when all
# three exist and are valid decimal u32 values (rejecting the 4294967295 UID/GID sentinel).
# Succeeds with NV_RS_DEVFILE_POLICY_PRESENT=0 when none of the three files exist (e.g. stock
# nvidia.ko boot or an older nvidia_rs.ko predating these parameters); fails closed (returns 1)
# if any of the three files exists while another is missing, unreadable, or invalid.
nv_rs_load_devnode_policy_sysfs() {
    local pdir="${NV_RS_MODULE_PARAMS_DIR:-/sys/module/nvidia_rs/parameters}"
    local any=0 p pfile val parsed uid="" gid="" mode_dec=""
    NV_RS_DEVFILE_UID=0
    NV_RS_DEVFILE_GID=0
    NV_RS_DEVFILE_MODE_RAW=384
    NV_RS_DEVFILE_MODE_OCT="0600"
    NV_RS_DEVFILE_POLICY_PRESENT=0
    for p in NVreg_DeviceFileUID NVreg_DeviceFileGID NVreg_DeviceFileMode; do
        if [ -e "${pdir}/${p}" ]; then
            any=1
            break
        fi
    done
    [ "$any" -eq 1 ] || return 0
    for p in NVreg_DeviceFileUID NVreg_DeviceFileGID NVreg_DeviceFileMode; do
        pfile="${pdir}/${p}"
        if [ ! -r "${pfile}" ]; then
            echo "error: cannot read live ${p} from ${pfile}" >&2
            return 1
        fi
        val="$(cat "${pfile}" 2>/dev/null || true)"
        if ! nv_rs_is_u32_dec "${val}"; then
            echo "error: invalid live ${p}='${val}' in ${pfile}" >&2
            return 1
        fi
        parsed="$(( 10#$val ))"
        if { [ "$p" = "NVreg_DeviceFileUID" ] || [ "$p" = "NVreg_DeviceFileGID" ]; } && [ "$parsed" -eq 4294967295 ]; then
            echo "error: unsupported sentinel live ${p}=4294967295 in ${pfile}" >&2
            return 1
        fi
        case "$p" in
            NVreg_DeviceFileUID)  uid="$parsed" ;;
            NVreg_DeviceFileGID)  gid="$parsed" ;;
            NVreg_DeviceFileMode) mode_dec="$parsed" ;;
        esac
    done
    NV_RS_DEVFILE_UID="$uid"
    NV_RS_DEVFILE_GID="$gid"
    NV_RS_DEVFILE_MODE_RAW="$mode_dec"
    # Match kernel nv_rs_devnode_initial_mode masking: keep only rw bits (0666).
    NV_RS_DEVFILE_MODE_OCT="$(printf '%04o' "$(( mode_dec & 0666 ))")"
    NV_RS_DEVFILE_POLICY_PRESENT=1
}

# Emits udev IMPORT{program} KEY=VALUE properties for nvidia_rs character devices on ACTION=="add".
# Reads only /sys/module/nvidia_rs/parameters so stock nvidia.ko boots are untouched and events
# firing before procfs init or under CONFIG_PROC_FS=n still see the live policy. Emits
# NV_RS_DEVFILE_APPLY=1 for every valid live policy with a non-zero rw mode (both non-root
# ownership and root-owned modes, so install-time add triggers also tighten stale 0666 nodes);
# Mode=0 delegates permission management entirely to administrator udev rules.
nv_rs_udev_devnode_policy() {
    nv_rs_load_devnode_policy_sysfs || return 1
    if [ "${NV_RS_DEVFILE_POLICY_PRESENT:-0}" -ne 1 ] \
        || [ "${NV_RS_DEVFILE_MODE_OCT}" = "0000" ]; then
        return 0
    fi
    printf 'NV_RS_DEVFILE_APPLY=1\n'
    printf 'NV_RS_DEVFILE_UID=%s\n' "${NV_RS_DEVFILE_UID}"
    printf 'NV_RS_DEVFILE_GID=%s\n' "${NV_RS_DEVFILE_GID}"
    printf 'NV_RS_DEVFILE_MODE=%s\n' "${NV_RS_DEVFILE_MODE_OCT}"
}

# Reads DeviceFile{UID,GID,Mode} from /proc/driver/nvidia/params (kernel-formatted decimal u32)
# into NV_RS_DEVFILE_{UID,GID,MODE_OCT}. Sets NV_RS_DEVFILE_POLICY_PRESENT=1 on success.
# If the params file is absent (e.g. CONFIG_PROC_FS=n), falls back to live nvidia_rs sysfs
# parameters unless a caller explicitly pointed NV_RS_PROC_PARAMS at a missing file alone;
# otherwise leaves fail-closed 0:0/0600 defaults with NV_RS_DEVFILE_POLICY_PRESENT=0 and returns 0.
# If the params file exists but is unreadable or malformed, fails closed (returns 1).
nv_rs_load_devnode_policy() {
    local params="${NV_RS_PROC_PARAMS:-/proc/driver/nvidia/params}"
    local uid="" gid="" mode_dec="" key val
    NV_RS_DEVFILE_UID=0
    NV_RS_DEVFILE_GID=0
    NV_RS_DEVFILE_MODE_RAW=384
    NV_RS_DEVFILE_MODE_OCT="0600"
    NV_RS_DEVFILE_POLICY_PRESENT=0
    if [ ! -e "$params" ]; then
        if [ -z "${NV_RS_PROC_PARAMS:-}" ] || [ -n "${NV_RS_MODULE_PARAMS_DIR:-}" ]; then
            nv_rs_load_devnode_policy_sysfs || return 1
        fi
        return 0
    fi
    if [ ! -r "$params" ]; then
        echo "error: cannot read ${params} for device-file policy" >&2
        return 1
    fi
    while IFS=: read -r key val; do
        val="${val#"${val%%[![:space:]]*}"}"
        val="${val%"${val##*[![:space:]]}"}"
        case "$key" in
            DeviceFileUID)  uid="$val" ;;
            DeviceFileGID)  gid="$val" ;;
            DeviceFileMode) mode_dec="$val" ;;
        esac
    done < "$params"
    # Reject invalid values and the (uid_t)/(gid_t)-1 sentinel (4294967295) that GNU chown rejects.
    if ! nv_rs_is_u32_dec "$uid" || ! nv_rs_is_u32_dec "$gid" || ! nv_rs_is_u32_dec "$mode_dec" \
        || [ "$(( 10#$uid ))" -eq 4294967295 ] || [ "$(( 10#$gid ))" -eq 4294967295 ]; then
        echo "error: incomplete or invalid DeviceFile policy in ${params}" >&2
        return 1
    fi
    NV_RS_DEVFILE_UID="$(( 10#$uid ))"
    NV_RS_DEVFILE_GID="$(( 10#$gid ))"
    NV_RS_DEVFILE_MODE_RAW="$(( 10#$mode_dec ))"
    # Match kernel nv_rs_devnode_initial_mode masking: keep only rw bits (0666).
    NV_RS_DEVFILE_MODE_OCT="$(printf '%04o' "$(( 10#$mode_dec & 0666 ))")"
    NV_RS_DEVFILE_POLICY_PRESENT=1
}

# Applies NV_RS_DEVFILE_{UID,GID,MODE_OCT} to a freshly mknod'd character device node created at
# mode 0000 by the caller (never follows symlinks). Removes the half-created node if chown/chmod
# fails so callers never leave a stranded 0000 inode behind. Kernel-created nvidia_rs nodes are
# provisioned on ACTION=="add" by udev (72-nvidia-rs.rules + nvidia-rs-devnode-policy), never
# mutated imperatively here.
nv_rs_apply_devnode_policy() {
    local dst="$1"
    local target_uid="${NV_RS_DEVFILE_UID:-0}"
    local target_gid="${NV_RS_DEVFILE_GID:-0}"
    local target_mode="${NV_RS_DEVFILE_MODE_OCT:-0600}"
    local policy_present="${NV_RS_DEVFILE_POLICY_PRESENT:-0}"
    [ -c "$dst" ] && [ ! -L "$dst" ] || return 0
    # Newly created nodes start at 0000; if policy is absent or mode is 0 (udev-only),
    # leave root-only 0600 until an administrator or udev rule adjusts it.
    if [ "$policy_present" -eq 0 ] || [ "$target_mode" = "0000" ]; then
        target_uid=0
        target_gid=0
        target_mode="0600"
    fi
    # Drop access before chown so there is no window where a stale mode exposes the node.
    # Explicit || return 1 preserves fail-closed semantics even if a caller uses || true.
    if ! chmod 0000 "$dst" \
        || ! chown --no-dereference "${target_uid}:${target_gid}" "$dst" \
        || ! chmod "$target_mode" "$dst"; then
        rm -f "$dst" 2>/dev/null || true
        return 1
    fi
}

# Captures live NVreg_DeviceFile{UID,GID,Mode} parameters from sysfs before unloading nvidia_rs.
# Succeeds with empty SAVED_DEVFILE_ARGS when nvidia_rs is not loaded or predates these parameters;
# fails closed if any of the three parameter files exists while another is missing or invalid.
nv_rs_save_live_devfile_args() {
    SAVED_DEVFILE_ARGS=()
    nv_rs_load_devnode_policy_sysfs || return 1
    if [ "${NV_RS_DEVFILE_POLICY_PRESENT:-0}" -eq 1 ]; then
        SAVED_DEVFILE_ARGS=(
            "NVreg_DeviceFileUID=${NV_RS_DEVFILE_UID}"
            "NVreg_DeviceFileGID=${NV_RS_DEVFILE_GID}"
            "NVreg_DeviceFileMode=${NV_RS_DEVFILE_MODE_RAW}"
        )
    fi
}

# Succeeds (returns 0) when every NVreg_DeviceFile* argument in the nameref array equals its
# stock default (UID=0, GID=0, Mode=438); returns 1 if any non-default policy value is present.
nv_rs_devfile_args_are_defaults() {
    local -n _def_ref="$1"
    local arg
    for arg in "${_def_ref[@]}"; do
        case "$arg" in
            NVreg_DeviceFileUID=0|NVreg_DeviceFileGID=0|NVreg_DeviceFileMode=438) ;;
            *) return 1 ;;
        esac
    done
    return 0
}

# Succeeds (returns 0) when module KO exposes every named parameter via `modinfo -F parm`.
# Returns 2 if modinfo cannot inspect KO, or 1 if any named parameter is absent.
nv_rs_ko_has_params() { # nv_rs_ko_has_params KO PARAM...
    local ko="$1" parms="" p
    shift
    parms="$(modinfo -F parm "$ko" 2>/dev/null)" || return 2
    for p in "$@"; do
        printf '%s\n' "$parms" | grep -qE "^${p}(:|$)" || return 1
    done
    return 0
}

# Checks whether module KO declares every NVreg_DeviceFile* parameter in the nameref array
# (or drops default-only arguments when KO predates those parameters). Fails closed if KO
# cannot be inspected or lacks parameters needed to enforce a non-default policy.
nv_rs_filter_devfile_args_for_ko() {
    local ko="$1" arr_name="$2" context="$3"
    local -n _args_ref="$arr_name"
    local -a param_names=()
    local arg rc=0
    [ "${#_args_ref[@]}" -gt 0 ] || return 0
    for arg in "${_args_ref[@]}"; do
        param_names+=("${arg%%=*}")
    done
    nv_rs_ko_has_params "$ko" "${param_names[@]}" || rc=$?
    if [ "$rc" -eq 2 ]; then
        echo "error: cannot inspect module parameters of ${ko} via modinfo" >&2
        return 1
    elif [ "$rc" -ne 0 ]; then
        if nv_rs_devfile_args_are_defaults "$arr_name"; then
            _args_ref=()
            return 0
        fi
        echo "error: ${ko} does not support NVreg_DeviceFile* parameters required for ${context} policy (${_args_ref[*]})" >&2
        return 1
    fi
}

# Checks whether an already-loaded nvidia_rs module exposes and matches every configured
# NVreg_DeviceFile* parameter in sysfs before nvidia-rs-boot.sh loads dependencies or writes
# the runtime stock-module mask: drops default-only args for a compatible older loaded core
# that predates those parameters, and fails closed on missing parameters for non-default
# policy, partial/unreadable sysfs, or live value mismatches.
nv_rs_filter_loaded_devfile_args() {
    local pdir="${NV_RS_MODULE_PARAMS_DIR:-/sys/module/nvidia_rs/parameters}"
    local arg p expected actual missing=0 present=0
    [ "${#NV_RS_CONFIGURED_DEVFILE_ARGS[@]}" -gt 0 ] || return 0
    for arg in "${NV_RS_CONFIGURED_DEVFILE_ARGS[@]}"; do
        p="${arg%%=*}"
        expected="${arg#*=}"
        if [ ! -e "${pdir}/${p}" ]; then
            missing=1
            continue
        fi
        present=1
        if [ ! -r "${pdir}/${p}" ] || ! actual="$(cat "${pdir}/${p}" 2>/dev/null)"; then
            echo "error: cannot read loaded nvidia_rs parameter '${p}' (${pdir}/${p})" >&2
            return 1
        fi
        if [ "$actual" != "$expected" ]; then
            echo "error: loaded nvidia_rs parameter ${p}='${actual}' does not match configured '${expected}'" >&2
            return 1
        fi
    done
    [ "$missing" -eq 0 ] || {
        if [ "$present" -eq 0 ] && nv_rs_devfile_args_are_defaults NV_RS_CONFIGURED_DEVFILE_ARGS; then
            NV_RS_CONFIGURED_DEVFILE_ARGS=()
            return 0
        fi
        echo "error: loaded nvidia_rs does not support NVreg_DeviceFile* parameters required for configured policy (${NV_RS_CONFIGURED_DEVFILE_ARGS[*]})" >&2
        return 1
    }
}

# Checks whether staged replacement KO supports the live SAVED_DEVFILE_ARGS before publishing
# or teardown, dropping default-only args for older compatible modules.
nv_rs_filter_saved_devfile_args() {
    nv_rs_filter_devfile_args_for_ko "$1" SAVED_DEVFILE_ARGS "live"
}

# Checks whether KO supports configured NV_RS_CONFIGURED_DEVFILE_ARGS (from modprobe.d /
# kernel command line), dropping default-only args for older compatible modules.
nv_rs_filter_configured_devfile_args() {
    nv_rs_filter_devfile_args_for_ko "$1" NV_RS_CONFIGURED_DEVFILE_ARGS "configured"
}

# Verifies that staged module KO supports the effective NVreg_DeviceFile* options from
# modprobe.d combined with each published/target GRUB linux command line passed as ENTRY...
# When an entry cannot be statically evaluated (e.g. a GRUB $variable), refuses immediately
# if KO lacks NVreg_DeviceFile* support (since the expanded line could require them), and
# otherwise validates bare modprobe.d so a supporting core is not blocked by unrelated GRUB
# variables. When no ENTRY is passed, checks modprobe.d + /proc/cmdline if the running boot
# uses nv_rs_desktop=, else bare modprobe.d.
nv_rs_check_entry_devfile_compat() { # nv_rs_check_entry_devfile_compat KO [ENTRY...]
    local ko="$1" entry="" evaluated="" skipped_unmatched=0
    local -a NV_RS_GRUB_WORDS=()
    local NV_RS_GRUB_WHY=""
    shift
    if [ "$#" -eq 0 ]; then
        local cmdline_file="${NV_RS_PROC_CMDLINE:-/proc/cmdline}" proc_cmdline="" tok=""
        local -a proc_toks=()
        if [ -r "$cmdline_file" ]; then
            IFS= read -r proc_cmdline < "$cmdline_file" || true
        fi
        read -r -a proc_toks <<< "$proc_cmdline" || true
        for tok in "${proc_toks[@]}"; do
            case "$tok" in
                nv_rs_desktop=*)
                    nv_rs_collect_configured_devfile_args || return 1
                    nv_rs_filter_configured_devfile_args "$ko" || return 1
                    return 0
                    ;;
            esac
        done
        nv_rs_collect_configured_devfile_args --cmdline "" || return 1
        nv_rs_filter_configured_devfile_args "$ko" || return 1
        return 0
    fi
    for entry in "$@"; do
        NV_RS_GRUB_WORDS=()
        NV_RS_GRUB_WHY=""
        if ! nv_rs_grub_words "$entry"; then
            if ! nv_rs_ko_has_params "$ko" NVreg_DeviceFileUID NVreg_DeviceFileGID NVreg_DeviceFileMode; then
                echo "error: cannot statically evaluate GRUB entry (${NV_RS_GRUB_WHY}) and ${ko} lacks NVreg_DeviceFile* support; cannot verify NVreg_DeviceFile* compatibility" >&2
                return 1
            fi
            skipped_unmatched=1
            continue
        fi
        evaluated="$(nv_rs_grub_loader_cmdline "${NV_RS_GRUB_WORDS[@]}")"
        nv_rs_collect_configured_devfile_args --cmdline "$evaluated" || return 1
        nv_rs_filter_configured_devfile_args "$ko" || return 1
    done
    if [ "$skipped_unmatched" -eq 1 ]; then
        nv_rs_collect_configured_devfile_args --cmdline "" || return 1
        nv_rs_filter_configured_devfile_args "$ko" || return 1
    fi
}

# Returns 0 when udev rules FILE contains literal PATTERN on a non-comment line.
# Udev only treats full-line `#` comments as comments; ENVIRON avoids awk -v escape handling
# and single-process awk avoids SIGPIPE under pipefail.
nv_rs_udev_rules_has() {
    local rules="$1" pat="$2"
    NV_RS_UDEV_PAT="$pat" awk '!/^[[:space:]]*#/ && index($0, ENVIRON["NV_RS_UDEV_PAT"]) { found = 1; exit 0 } END { exit !found }' "$rules"
}

# Verifies that the installed udev policy helper, 72-nvidia-rs.rules, live udev daemon, and
# udev event queue are compatible with the live DeviceFile policy before Stage 1 reload replaces
# modules or stops the display manager: rejects legacy MODE="0666" rules when a stricter mode or
# Mode=0 is active, and requires executable helper + updated rules + live udev daemon + settled
# queue whenever a live non-root DeviceFile UID/GID policy (with non-zero rw mode) is in effect.
nv_rs_check_udev_devnode_integration() {
    local helper="${NV_RS_UDEV_HELPER:-/usr/local/sbin/nvidia-rs-devnode-policy}"
    local rules="${NV_RS_UDEV_RULES:-/etc/udev/rules.d/72-nvidia-rs.rules}"
    local helper_ref="${NV_RS_UDEV_HELPER_REF:-/usr/local/sbin/nvidia-rs-devnode-policy}"
    if [ "${NV_RS_DEVFILE_POLICY_PRESENT:-0}" -ne 1 ]; then
        return 0
    fi
    if [ "${NV_RS_DEVFILE_MODE_OCT:-0600}" != "0666" ] \
        && [ -r "$rules" ] \
        && nv_rs_udev_rules_has "$rules" 'MODE="0666"'; then
        echo "error: live DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT}) conflicts with legacy MODE=\"0666\" in ${rules}; rerun tools/install_desktop_boot.sh first" >&2
        return 1
    fi
    if [ "${NV_RS_DEVFILE_MODE_OCT:-0600}" = "0000" ]; then
        return 0
    fi
    if [ "${NV_RS_DEVFILE_UID:-0}" -eq 0 ] && [ "${NV_RS_DEVFILE_GID:-0}" -eq 0 ]; then
        return 0
    fi
    if [ ! -f "$helper" ] || [ ! -x "$helper" ]; then
        echo "error: live non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT}) requires executable ${helper}; rerun tools/install_desktop_boot.sh first" >&2
        return 1
    fi
    if [ ! -r "$rules" ] \
        || ! nv_rs_udev_rules_has "$rules" "IMPORT{program}=\"${helper_ref}\"" \
        || ! nv_rs_udev_rules_has "$rules" 'ENV{NV_RS_DEVFILE_APPLY}=="1"'; then
        echo "error: live non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT}) requires updated ${rules} referencing ${helper_ref}; rerun tools/install_desktop_boot.sh first" >&2
        return 1
    fi
    if ! command -v udevadm >/dev/null 2>&1; then
        echo "error: udevadm is unavailable; cannot rely on udev to apply non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT})" >&2
        return 1
    fi
    # Check daemon liveness separately from settle (systemd udevadm settle can return 0 when no
    # daemon is reachable); pass --timeout=5 before the action for eudev v3.2.14 option ordering.
    if udevadm control --help 2>&1 | grep -q -- '--ping'; then
        if ! udevadm control --timeout=5 --ping >/dev/null 2>&1; then
            echo "error: udev daemon did not respond to ping; cannot rely on udev to apply non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT})" >&2
            return 1
        fi
    elif ! udevadm control --timeout=5 --reload-rules >/dev/null 2>&1; then
        echo "error: udev daemon is unavailable; cannot rely on udev to apply non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT})" >&2
        return 1
    fi
    if ! udevadm settle --timeout=5 >/dev/null 2>&1; then
        echo "error: udev event queue did not settle; cannot rely on udev to apply non-root DeviceFile policy (${NV_RS_DEVFILE_UID}:${NV_RS_DEVFILE_GID}/${NV_RS_DEVFILE_MODE_OCT})" >&2
        return 1
    fi
}
