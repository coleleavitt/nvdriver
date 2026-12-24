%global debug_package %{nil}

Name:           nvdriver-dkms
# Bump Version and dkms.conf's PACKAGE_VERSION for any change to the DKMS build inputs.
Version:        0.4.0
Release:        1%{?dist}
Summary:        Open-source Rust Linux kernel driver for NVIDIA GPUs (DKMS)

License:        MIT
URL:            https://github.com/nvdriver/nvdriver
Source0:        nvdriver-%{version}.tar.gz
Source1:        nvdriver.conf

ExclusiveArch:  x86_64 aarch64

BuildRequires:  systemd-rpm-macros

Requires:       dkms
Requires(post): dkms
Requires(post): python3
Requires(post): rpm
Requires(preun): dkms
Requires:       gcc
Requires:       make
Requires:       binutils
Requires:       kmod
Requires:       python3
Requires:       zstd
Requires:       elfutils-libelf-devel
Requires:       openssl
Recommends:     mokutil
Recommends:     kernel-devel

%description
nvdriver builds clean-room #![no_std] Rust kernel modules (nvidia_rs,
nvidia_rs_modeset, nvidia_rs_drm, and nvidia_rs_peermem) for Maxwell
through Blackwell and Rubin GPUs, targeting unmodified NVIDIA userspace.

By default this package installs module options only and does NOT
blacklist or disable the stock nvidia driver at boot (matching
install.sh's safe AUTOLOAD=0 default). Building via DKMS requires the
pinned Rust toolchain specified in rust-toolchain.toml and matching
NVIDIA userspace libraries.

%prep
%autosetup -n nvdriver-%{version}

%build
# DKMS compiles modules against each target kernel at install time.

%install
SRC_DEST="%{buildroot}%{_usrsrc}/nvdriver-%{version}"
install -d -m 0755 "$SRC_DEST" "$SRC_DEST/tools" "$SRC_DEST/reports"
install -m 0644 Makefile utils.mk version.mk Cargo.toml Cargo.lock rust-toolchain.toml "$SRC_DEST/"
cp -a src kernel-open "$SRC_DEST/"
find "$SRC_DEST" \( -name target -o -name .git \) -prune -exec rm -rf {} +
find "$SRC_DEST" -type f \( -name '*.o' -o -name '*.ko' -o -name '*.a' -o -name '*.rlib' -o -name '*.mod' -o -name '*.mod.c' -o -name '*.cmd' -o -name '*.o.d' -o -name '*.o_binary' -o -name 'Module.symvers' -o -name 'modules.order' \) -delete
install -m 0755 tools/check_kernel_module.py tools/check_uvm_symbol_conformance.py tools/check_modeset_symbol_conformance.py tools/timer-timeout-build-product.py tools/prepare_kernel_archive.py "$SRC_DEST/tools/"
install -m 0644 tools/bridge_modversions.py tools/stock_abi.py "$SRC_DEST/tools/"
awk -v ver="%{version}" 'BEGIN { count = 0 } /^PACKAGE_VERSION=/ { if ($0 != "PACKAGE_VERSION=\"" ver "\"") exit 1; count++; print; next } { print } END { if (count != 1) exit 1 }' dkms.conf > "$SRC_DEST/dkms.conf"
chmod 0644 "$SRC_DEST/dkms.conf"
awk 'BEGIN { in_block = 0; blocks = 0; lines = 0; opener = "/etc/udev/rules\\.d/70-nvdriver\\.rules.*<<" sprintf("%%c", 39) "EOF" sprintf("%%c", 39) "$" } !in_block && /\/etc\/udev\/rules\.d\/70-nvdriver\.rules.*<</ && $0 !~ opener { exit 1 } $0 ~ opener { if (in_block) exit 1; in_block = 1; blocks++; next } in_block && /^EOF$/ { in_block = 0; next } in_block { if (/^# Managed by nvdriver/) { print "# Managed by nvdriver-dkms (generated from install.sh 70-nvdriver.rules)"; next } print; if (!/^[[:space:]]*(#|$)/) lines++ } END { if (in_block || blocks != 1 || lines == 0) exit 1 }' install.sh > 70-nvdriver.rules.tmp
install -D -m 0644 70-nvdriver.rules.tmp "%{buildroot}%{_udevrulesdir}/70-nvdriver.rules"
rm -f 70-nvdriver.rules.tmp
install -D -m 0644 "%{SOURCE1}" "%{buildroot}%{_sysconfdir}/modprobe.d/nvdriver.conf"

%post
if command -v dkms >/dev/null 2>&1; then
    # Keep DKMS's drop-in order and status messages consistent with the verifier.
    export LC_ALL=C
    state_dir="/var/lib/nvdriver-dkms"
    marker="${state_dir}/.rpm_upgrade_keep"
    rm -f "$marker"
    dkms_ready=1
    if ! registration="$(dkms status -m nvdriver -v "%{version}")"; then
        echo "nvdriver-dkms: cannot determine registration; skipping build." >&2
        dkms_ready=0
    elif [ -z "$registration" ]; then
        add_rc=0
        dkms add -m nvdriver -v "%{version}" || add_rc=$?
        if [ "$add_rc" -ne 0 ]; then
            echo "nvdriver-dkms: dkms add failed (exit ${add_rc}); register manually with: dkms add -m nvdriver -v %{version}" >&2
            dkms_ready=0
        fi
    fi
    if [ "$dkms_ready" -eq 1 ]; then
        force_arg=""
        if [ "${1:-0}" -ge 2 ]; then
            force_arg="--force"
        fi
        running_kver="$(uname -r)"
        targets=""
        status_ok=1
        if [ "${1:-0}" -ge 2 ]; then
            status_out=""
            status_rc=0
            status_out="$(dkms status -m nvdriver 2>/dev/null)" || status_rc=$?
            if [ "$status_rc" -ne 0 ]; then
                status_ok=0
                echo "nvdriver-dkms: warning: dkms status -m nvdriver failed (exit ${status_rc}); keeping outgoing version." >&2
            elif [ -n "$status_out" ]; then
                # Both RPMs are registered during the incoming package's post-install.
                if ! rpm_versions="$(rpm -q --qf '%%{VERSION}\n' nvdriver-dkms)" ||
                   ! printf '%s\n' "$rpm_versions" | grep -Fxq "%{version}"; then
                    status_ok=0
                    echo "nvdriver-dkms: cannot identify RPM versions; keeping outgoing version." >&2
                fi
                if ! targets="$(printf '%s\n' "$status_out" | LC_ALL=C awk -F',' '
                    /: installed([[:space:]]|\(|$)/ {
                        if (NF >= 3 && $1 ~ /^nvdriver\// && $3 ~ /: installed([[:space:]]|\(|$)/) {
                            v = substr($1, 10)
                            k = $2
                        } else if (NF >= 4 && $1 == "nvdriver" && $4 ~ /: installed([[:space:]]|\(|$)/) {
                            v = $2
                            k = $3
                        } else {
                            bad = 1
                            next
                        }
                        gsub(/^[[:space:]]+|[[:space:]]+$/, "", k)
                        gsub(/^[[:space:]]+|[[:space:]]+$/, "", v)
                        if (!valid(k) || !valid(v) || v ~ /@/ || (k in seen && seen[k] != v)) {
                            bad = 1
                            next
                        }
                        if (!(k in seen)) print k ":" v
                        seen[k] = v
                    }
                    function valid(s) { return s != "" && s != "." && s != ".." && s !~ /^-/ && s !~ /[^A-Za-z0-9._+~^@-]/ }
                    END { exit bad + 0 }
                ')"; then
                    status_ok=0
                    echo "nvdriver-dkms: warning: could not parse dkms status -m nvdriver output; keeping outgoing version." >&2
                fi
            fi
        fi
        # DKMS can ignore copy failures in both mktarball and ldtarball.
        verify_backup() {
            python3 -I - "$backup" "$previous" "$kver" <<'PY'
import os
from pathlib import Path
import re
import shlex
import sys
import tarfile

archive, version, kernel = sys.argv[1:]

# Scan one assignment word, without evaluating substitutions in unrelated settings.
def value_end(text, pos, *, cache_path):
    ends = []
    while pos < len(text):
        ch = text[pos]
        end = ends[-1] if ends else None
        if ch == end:
            ends.pop()
        elif end == "'":
            pass
        elif ch == "\\":
            pos += 1
        elif cache_path and not ends and text.startswith(":~", pos):
            raise ValueError("expected a literal dkms_tree")
        elif text.startswith(("$((", "${dkms_tree=", "${dkms_tree:=", "${dkms_tree["), pos):
            # Arithmetic and parameter assignments can change dkms_tree in this shell.
            raise ValueError("unsupported assignment expansion")
        elif text.startswith("$(", pos):
            ends.append(")")
            pos += 1
        elif ch == "`" or (ch in "'\"" and end not in ('"', "`")):
            ends.append(ch)
        elif end in ('"', "`"):
            pass
        elif end == ")":
            if ch == "(":
                ends.append(")")
            elif ch == "#" and text[pos - 1] in " \t\n(;":
                pos = text.index("\n", pos)
            elif text.startswith("<<", pos):
                raise ValueError("unsupported here-document")
        elif ch in " \t\n;&|<>()":
            break
        pos += 1
    if ends or pos > len(text):
        raise ValueError("unfinished assignment")
    return pos


def read_cache(path, cache):
    text = path.read_text()
    if "dkms_tree" not in text.replace("\\\n", ""):
        return cache
    pos = 0
    while pos < len(text):
        skip = re.compile(r"[ \t\n]+|#[^\n]*").match(text, pos)
        if skip:
            pos = skip.end()
            continue
        assignment = re.compile(r"(?:export[ \t]+)?([a-zA-Z_]\w*)=").match(text, pos)
        if not assignment:
            raise ValueError("expected an assignment")
        cache_path = assignment[1] == "dkms_tree"
        end = value_end(text, assignment.end(), cache_path=cache_path)
        # A comment starts between words, never inside a path like /var/lib/dkms#x.
        tail = re.compile(r"(?:[ \t]+(?:#[^\n]*)?)?(?:\n|\Z)").match(text, end)
        if not tail:
            raise ValueError("expected one assignment per line")
        pos = tail.end()
        if cache_path:
            value = text[assignment.end():end]
            if any(c in value for c in "$`\n"):
                raise ValueError("expected a literal dkms_tree")
            cache, = shlex.split(value)
            if not cache.startswith("/"):
                raise ValueError("expected an absolute dkms_tree")
    return cache


config = Path("/etc/dkms")
cache = "/var/lib/dkms"
for path in [config / "framework.conf", *sorted((config / "framework.conf.d").glob("*.conf"))]:
    if path.name.startswith(".") or not path.exists():
        continue
    try:
        cache = read_cache(path, cache)
    except (OSError, ValueError) as err:
        sys.exit(f"Cannot determine DKMS cache directory: {path}: {err}")
tree = Path(cache) / "nvdriver" / version
relative = Path(kernel) / os.uname().machine / "module"
conf = tree / "source/dkms.conf"
names = re.findall(r'^BUILT_MODULE_NAME\[\d+\]="(\w+)"$', conf.read_text(), re.M)
files = [p for p in (tree / relative).iterdir() if p.name != "Module.symvers"]
if (not names or any(not re.fullmatch(r"\w+\.ko(?:\.(?:gz|xz|zst))?", p.name) for p in files)
        or sorted(p.name.split(".")[0] for p in files) != sorted(names)):
    sys.exit("Incomplete DKMS module cache")
expected = {Path("dkms_main_tree") / relative / p.name: p for p in files}
expected[Path("dkms_binaries_only/dkms.conf")] = conf
with tarfile.open(archive, "r:gz") as tar:
    for member in tar:
        path = Path(member.name)
        if path.is_absolute() or ".." in path.parts or not (member.isfile() or member.isdir()):
            sys.exit("Unexpected DKMS archive entry")
        if member.isdir():
            continue
        if path not in expected:
            if path in (Path("dkms_binaries_only/PACKAGE_NAME"), Path("dkms_binaries_only/PACKAGE_VERSION"),
                        Path("dkms_main_tree") / relative / "Module.symvers"):
                continue
            if path.parent == Path("dkms_main_tree") / relative.parent / "log":
                continue
            sys.exit("Unexpected DKMS backup file: " + member.name)
        source = expected.pop(path)
        if source.is_symlink() or not source.is_file() or not member.size or source.stat().st_size != member.size:
            sys.exit("Invalid DKMS backup file: " + member.name)
        with tar.extractfile(member) as saved, source.open("rb") as cached:
            for block in iter(lambda: saved.read(1024 * 1024), b""):
                if block != cached.read(len(block)):
                    sys.exit("DKMS backup mismatch: " + member.name)
if expected:
    sys.exit("Incomplete DKMS backup")
PY
        }
        restore_previous() {
            if [ -n "$backup" ]; then
                # DKMS 3.2.2 imports the binaries, then tries to add the existing registration.
                rc=0
                output="$(LC_ALL=C dkms ldtarball --force --archive="$backup" 2>&1)" || rc=$?
                case "$rc:$output" in
                    0:*|3:*"DKMS tree already contains: nvdriver/$previous"*) ;;
                    *) echo "$output" >&2; return 1 ;;
                esac
                verify_backup || return 1
            fi
            # A failed build never reached install. Leave the installed files alone.
            [ "$install_attempted" -eq 0 ] || dkms install --force -m nvdriver -v "$previous" -k "$kver"
        }
        all_ok=1
        running_seen=0
        for target in $targets "$running_kver:"; do
            [ "$status_ok" -eq 1 ] || break
            kver="${target%%:*}"
            previous="${target#*:}"
            if [ "$kver" = "$running_kver" ]; then
                [ "$running_seen" -eq 0 ] || continue
                running_seen=1
            fi
            if [ -n "$previous" ] && ! printf '%s\n' "$rpm_versions" | grep -Fxq "$previous" &&
               ! grep -Fxq "$previous" "$state_dir/.rpm_retained_versions" 2>/dev/null &&
               ! { [ -d "$state_dir/.retained-src/$previous" ] && [ ! -L "$state_dir/.retained-src/$previous" ]; }; then
                echo "nvdriver-dkms: skipping separately managed ${previous} on ${kver}." >&2
                continue
            fi
            if [ -d "/lib/modules/${kver}/build" ]; then
                backup=""
                # A forced build replaces the old binary cache even before installation.
                if [ "$previous" = "%{version}" ]; then
                    if ! mkdir -p "$state_dir" || ! tmp="$(mktemp -d "$state_dir/rollback.XXXXXXXX")"; then
                        all_ok=0
                        echo "nvdriver-dkms: cannot create rollback directory; skipping ${kver}." >&2
                        continue
                    fi
                    backup="$tmp/previous.tar.gz"
                    if ! dkms mktarball --binaries-only -m nvdriver -v "$previous" -k "$kver" --archive="$backup" || ! verify_backup; then
                        all_ok=0
                        echo "nvdriver-dkms: cannot back up installed modules; skipping ${kver}." >&2
                        rm -f "$backup"
                        rmdir "$tmp"
                        continue
                    fi
                fi
                install_attempted=0
                if ! { dkms build $force_arg -m nvdriver -v "%{version}" -k "${kver}" &&
                       install_attempted=1 &&
                       dkms install $force_arg -m nvdriver -v "%{version}" -k "${kver}"; }; then
                    all_ok=0
                    echo "nvdriver-dkms: DKMS build/install for kernel ${kver} did not complete." >&2
                    if [ -n "$previous" ] && ! restore_previous; then
                        echo "nvdriver-dkms: rollback of ${previous} on ${kver} failed. Repair before reboot.${backup:+ Backup: $backup}" >&2
                        continue
                    fi
                    echo "nvdriver-dkms: check kernel-devel-${kver} and root's Rust toolchain, then run: dkms build --force -m nvdriver -v %{version} -k ${kver} && dkms install --force -m nvdriver -v %{version} -k ${kver}" >&2
                fi
                if [ -n "$backup" ]; then
                    rm -f "$backup"
                    rmdir "$tmp"
                fi
            else
                all_ok=0
                echo "nvdriver-dkms: install kernel-devel-${kver}, then force a DKMS build and install for ${kver} (see packaging/fedora/README.md)." >&2
            fi
        done
    fi
    if [ "${1:-0}" -ge 2 ]; then
        marker_val="keep:%{version}"
        if [ "$dkms_ready" -eq 1 ] && [ "$all_ok" -eq 1 ] && [ "$status_ok" -eq 1 ]; then
            marker_val="replace:%{version}"
        fi
        tmp_marker="${marker}.tmp.$$"
        if ! mkdir -p "$state_dir" || \
           ! printf '%s\n' "$marker_val" > "$tmp_marker" || \
           ! mv -f "$tmp_marker" "$marker"; then
            rm -f "$tmp_marker" "$marker"
            echo "nvdriver-dkms: warning: could not write upgrade marker ${marker}." >&2
        fi
    fi
fi

%preun
if command -v dkms >/dev/null 2>&1; then
    state_dir="/var/lib/nvdriver-dkms"
    marker="${state_dir}/.rpm_upgrade_keep"
    retained_file="${state_dir}/.rpm_retained_versions"
    retained_src="${state_dir}/.retained-src"
    marker_val=""
    if [ -f "$marker" ]; then
        marker_val="$(cat "$marker" 2>/dev/null || :)"
        rm -f "$marker"
    fi
    do_remove=0
    clean_retained=0
    preserve_old=0
    new_ver=""
    if [ "${1:-0}" -eq 0 ]; then
        do_remove=1
        clean_retained=1
    else
        case "$marker_val" in
            "keep:%{version}")
                : # Same-version release upgrade did not finish building; keep %{version} and retained versions.
                ;;
            "replace:%{version}")
                clean_retained=1
                new_ver="%{version}"
                ;;
            replace:?*)
                do_remove=1
                clean_retained=1
                new_ver="${marker_val#replace:}"
                ;;
            *)
                preserve_old=1
                ;;
        esac
    fi
    if [ "$preserve_old" -eq 1 ]; then
        echo "nvdriver-dkms: preserving DKMS version %{version} because the incoming package did not finish building/installing." >&2
        # A failed status query cannot rule out a registration that still needs these sources.
        if [ -d "%{_usrsrc}/nvdriver-%{version}" ] && \
           { ! old_status="$(dkms status -m nvdriver -v "%{version}" 2>/dev/null)" || [ -n "$old_status" ]; }; then
            backup_dir="${retained_src}/%{version}"
            backup_tmp="${retained_src}/.tmp.%{version}.$$"
            if mkdir -p "$retained_src" && \
               rm -rf "$backup_tmp" && \
               cp -a "%{_usrsrc}/nvdriver-%{version}" "$backup_tmp" && \
               rm -rf "$backup_dir" && \
               mv "$backup_tmp" "$backup_dir"; then
                if ! [ -f "$retained_file" ] || ! grep -Fxq "%{version}" "$retained_file"; then
                    if ! printf '%s\n' "%{version}" >> "$retained_file"; then
                        echo "nvdriver-dkms: warning: could not record retained version %{version} in ${retained_file}." >&2
                    fi
                fi
            else
                rm -rf "$backup_tmp"
                echo "nvdriver-dkms: error: could not back up %{_usrsrc}/nvdriver-%{version}; aborting pre-uninstall to avoid erasing sources under preserved DKMS registration %{version}." >&2
                exit 1
            fi
        fi
    fi
    if [ "$clean_retained" -eq 1 ] && { [ -f "$retained_file" ] || [ -d "$retained_src" ]; }; then
        retained_tmp="${retained_file}.tmp.$$"
        retained_write_err=0
        retained_candidates=""
        seen_retained=" "
        record_candidate() {
            cand="$1"
            if ! (LC_ALL=C; case "$cand" in ""|.|..|-*|*[!A-Za-z0-9._+~^-]*) exit 1 ;; esac); then
                return 0
            fi
            case "$seen_retained" in
                *" $cand "*) return 0 ;;
            esac
            seen_retained="${seen_retained}${cand} "
            retained_candidates="${retained_candidates}${cand} "
        }
        if [ -f "$retained_file" ]; then
            while IFS= read -r rver || [ -n "$rver" ]; do
                record_candidate "$rver"
            done < "$retained_file"
        fi
        if [ -d "$retained_src" ]; then
            for entry in "$retained_src"/*; do
                [ -d "$entry" ] && [ ! -L "$entry" ] || continue
                record_candidate "${entry##*/}"
            done
        fi
        if ! mkdir -p "$state_dir" || ! : > "$retained_tmp"; then
            retained_write_err=1
            echo "nvdriver-dkms: warning: could not create ${retained_tmp}; keeping existing retained state." >&2
        else
            for rver in $retained_candidates; do
                if [ "$rver" = "%{version}" ] || [ "$rver" = "$new_ver" ]; then
                    # Without its source tree, the backup is the only copy left.
                    if [ ! -d "%{_usrsrc}/nvdriver-${rver}" ]; then
                        continue
                    fi
                    if [ -d "${retained_src}/${rver}" ] && ! rm -rf "${retained_src}/${rver}"; then
                        echo "nvdriver-dkms: warning: could not delete stale backup ${retained_src}/${rver}." >&2
                    fi
                    continue
                fi
                if [ ! -e "%{_usrsrc}/nvdriver-${rver}" ] && [ -d "${retained_src}/${rver}" ] && [ ! -L "${retained_src}/${rver}" ]; then
                    restore_tmp="%{_usrsrc}/nvdriver-${rver}.restore.$$"
                    if ! mkdir -p "%{_usrsrc}" || \
                       ! rm -rf "$restore_tmp" || \
                       ! cp -a "${retained_src}/${rver}" "$restore_tmp" || \
                       ! mv "$restore_tmp" "%{_usrsrc}/nvdriver-${rver}"; then
                        rm -rf "$restore_tmp"
                        echo "nvdriver-dkms: warning: could not restore retained sources for ${rver}; keeping record for retry." >&2
                        if ! printf '%s\n' "$rver" >> "$retained_tmp"; then
                            retained_write_err=1
                        fi
                        continue
                    fi
                fi
                status_rc=0
                rver_status="$(dkms status -m nvdriver -v "$rver" 2>/dev/null)" || status_rc=$?
                if [ "$status_rc" -ne 0 ]; then
                    echo "nvdriver-dkms: warning: dkms status -m nvdriver -v ${rver} failed (exit ${status_rc}); keeping source tree for retry." >&2
                    if ! printf '%s\n' "$rver" >> "$retained_tmp"; then
                        retained_write_err=1
                    fi
                    continue
                fi
                if [ -n "$rver_status" ]; then
                    if ! dkms remove -m nvdriver -v "$rver" --all; then
                        echo "nvdriver-dkms: warning: dkms remove -m nvdriver -v ${rver} --all failed; keeping source tree for retry." >&2
                        if ! printf '%s\n' "$rver" >> "$retained_tmp"; then
                            retained_write_err=1
                        fi
                        continue
                    fi
                fi
                if ! rm -rf "%{_usrsrc}/nvdriver-${rver}" || ! rm -rf "${retained_src}/${rver}"; then
                    echo "nvdriver-dkms: warning: could not delete retained sources for ${rver}; keeping record for retry." >&2
                    if ! printf '%s\n' "$rver" >> "$retained_tmp"; then
                        retained_write_err=1
                    fi
                fi
            done
            if [ "$retained_write_err" -ne 0 ]; then
                rm -f "$retained_tmp"
                echo "nvdriver-dkms: warning: failed updating ${retained_file}; keeping existing file for retry." >&2
            elif [ -s "$retained_tmp" ]; then
                if ! mv -f "$retained_tmp" "$retained_file"; then
                    rm -f "$retained_tmp"
                    echo "nvdriver-dkms: warning: could not replace ${retained_file}; keeping existing file for retry." >&2
                fi
            else
                rm -f "$retained_tmp" "$retained_file"
            fi
        fi
        rmdir "$retained_src" "$state_dir" 2>/dev/null || :
    fi
    if [ "$do_remove" -eq 1 ]; then
        if ! current_status="$(dkms status -m nvdriver -v "%{version}")"; then
            echo "nvdriver-dkms: dkms status -m nvdriver -v %{version} failed; keeping the package sources. Fix DKMS and retry removal." >&2
            exit 1
        fi
        if [ -n "$current_status" ] && ! dkms remove -m nvdriver -v "%{version}" --all; then
            echo "nvdriver-dkms: dkms remove -m nvdriver -v %{version} --all failed; keeping the package sources. Fix DKMS and retry removal." >&2
            exit 1
        fi
        # Nothing is registered any more, so %%postun must not bring the sources back.
        rm -rf "${retained_src}/%{version}"
        rmdir "$retained_src" "$state_dir" 2>/dev/null || :
    fi
else
    echo "nvdriver-dkms: dkms is missing; reinstall dkms and retry removal." >&2
    exit 1
fi

%postun
if [ "${1:-0}" -ge 1 ]; then
    state_dir="/var/lib/nvdriver-dkms"
    retained_file="${state_dir}/.rpm_retained_versions"
    retained_src="${state_dir}/.retained-src"
    backup_dir="${retained_src}/%{version}"
    dest_dir="%{_usrsrc}/nvdriver-%{version}"
    if [ -d "$backup_dir" ]; then
        restored=0
        if [ ! -e "$dest_dir" ]; then
            restore_tmp="${dest_dir}.restore.$$"
            if mkdir -p "%{_usrsrc}" && \
               rm -rf "$restore_tmp" && \
               cp -a "$backup_dir" "$restore_tmp" && \
               mv "$restore_tmp" "$dest_dir"; then
                restored=1
            else
                rm -rf "$restore_tmp"
                echo "nvdriver-dkms: warning: could not restore retained sources from ${backup_dir} to ${dest_dir}." >&2
            fi
        elif [ -d "$dest_dir" ] && [ ! -L "$dest_dir" ]; then
            if cp -an "$backup_dir"/. "$dest_dir"/; then
                restored=1
            else
                echo "nvdriver-dkms: warning: could not overlay retained sources from ${backup_dir} into ${dest_dir}." >&2
            fi
        else
            echo "nvdriver-dkms: warning: destination ${dest_dir} blocks restoring retained sources from ${backup_dir}." >&2
        fi
        if [ "$restored" -eq 1 ]; then
            if { [ -f "$retained_file" ] && grep -Fxq "%{version}" "$retained_file"; } || \
               printf '%s\n' "%{version}" >> "$retained_file"; then
                rm -rf "$backup_dir"
            else
                echo "nvdriver-dkms: warning: could not record %{version} in ${retained_file}; keeping ${backup_dir} for cleanup discovery." >&2
            fi
        fi
        rmdir "$retained_src" "$state_dir" 2>/dev/null || :
    fi
fi

%files
%license LICENSE
%{_usrsrc}/nvdriver-%{version}
%{_udevrulesdir}/70-nvdriver.rules
%config(noreplace) %{_sysconfdir}/modprobe.d/nvdriver.conf

%changelog
* Thu Dec 24 2026 nvdriver maintainers <eric@quixi.ai> - 0.4.0-1
- Initial Fedora/RHEL DKMS RPM packaging matching safe AUTOLOAD=0 defaults.
