# Sourced by install.sh before it stops services or unloads drivers.
stage_ad102_firmware() (
  set -euo pipefail
  local pci=$1 sources=$2 firmware=$3 params=$4
  local target='*' native=1 runtime=1 bringup=0 arg dev id ada=0
  local -a args
  strip_quotes() {
    local v=$1
    if [[ ( $v == \"*\" && ${#v} -ge 2 ) || ( $v == \'*\' && ${#v} -ge 2 ) ]]; then
      v=${v:1:${#v}-2}
    fi
    printf '%s' "$v"
  }
  read -r -a args <<< "${params//$'\n'/ }"
  for arg in "${args[@]}"; do
    arg=$(strip_quotes "$arg")
    case "$arg" in
      pci[-_]target=*) target=$(strip_quotes "${arg#*=}") ;;
      runtime[-_]engines=*) runtime=$(strip_quotes "${arg#*=}") ;;
      runtime[-_]engines) runtime=1 ;;
      bringup=*) bringup=$(strip_quotes "${arg#*=}") ;;
      ga10x[-_]gsp=*) native=$(strip_quotes "${arg#*=}") ;;
      ga10x[-_]gsp) native=1 ;;
    esac
  done
  case "${native,,}" in 0|n|no|false|off) return 0 ;; esac
  if [[ $bringup =~ ^(0+|0[xX]0+)$ ]]; then
    case "${runtime,,}" in 0|n|no|false|off) return 0 ;; esac
  fi
  for dev in "$pci"/*; do
    [[ -r "$dev/vendor" && -r "$dev/class" && -r "$dev/device" ]] || continue
    [[ "$target" == '*' || ",$target," == *",${dev##*/},"* ]] || continue
    [[ $(<"$dev/vendor") == 0x10de && $(<"$dev/class") == 0x03* ]] || continue
    id=$(<"$dev/device")
    # AD102, AD103, AD104, AD106 and AD107 all request nvidia/ad102/gsp/.
    case "$id" in 0x26[89a-f]?|0x27??|0x28??) ada=1; break ;; esac
  done
  (( ada )) || return 0

  local dest="$firmware/nvidia/ad102/gsp" name obj stage publish=''
  local release=${KREL:-$(uname -r)}
  local -a missing=() candidates=()
  # request_firmware searches updates and release-specific directories first.
  # The driver also accepts the scrubber under the older sec2 directory.
  local custom_fw_path=${FIRMWARE_CLASS_PATH:-}
  if [[ -z "$custom_fw_path" && -r /sys/module/firmware_class/parameters/path ]]; then
    custom_fw_path=$(< /sys/module/firmware_class/parameters/path)
  fi
  local fw_zst=1 fw_xz=1 kcfg="" kconfig=${NV_RS_KERNEL_CONFIG:-}
  if [[ -n "$kconfig" ]]; then
    if [[ ! -f "$kconfig" || ! -r "$kconfig" ]]; then
      echo "ERROR: NV_RS_KERNEL_CONFIG is not a readable file: $kconfig" >&2
      return 1
    fi
    kcfg=$(< "$kconfig")
    if [[ -z "$kcfg" ]]; then
      echo "ERROR: NV_RS_KERNEL_CONFIG is empty: $kconfig" >&2
      return 1
    fi
  elif [[ -r "/boot/config-$release" ]]; then
    kcfg=$(< "/boot/config-$release")
  elif [[ "$release" == "$(uname -r)" && -r /proc/config.gz ]] && command -v gzip >/dev/null 2>&1; then
    kcfg=$(gzip -dc /proc/config.gz 2>/dev/null || true)
  fi
  if [[ -n "$kcfg" ]]; then
    [[ "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS_ZSTD=y"* ]] || fw_zst=0
    [[ "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS_XZ=y"* || ( "$kcfg" == *"CONFIG_FW_LOADER_COMPRESS=y"* && "$kcfg" != *"CONFIG_FW_LOADER_COMPRESS_XZ"* ) ]] || fw_xz=0
  fi
  firmware_present() {
    local part=$1 root dir
    local -a dirs=(nvidia/ad102/gsp)
    local -a roots=()
    [[ -n "$custom_fw_path" ]] && roots+=("$custom_fw_path")
    roots+=("$firmware/updates/$release" "$firmware/updates" "$firmware/$release" "$firmware")
    [[ "$part" != scrubber-580.bin ]] || dirs+=(nvidia/ad102/sec2)
    for root in "${roots[@]}"; do
      for dir in "${dirs[@]}"; do
        [[ -f "$root/$dir/$part" ]] && return 0
        (( fw_zst )) && [[ -f "$root/$dir/$part.zst" ]] && return 0
        (( fw_xz )) && [[ -f "$root/$dir/$part.xz" ]] && return 0
      done
    done
    return 1
  }
  for name in bootloader-580.bin booter_load-580.bin booter_unload-580.bin scrubber-580.bin; do
    firmware_present "$name" || missing+=("$name")
  done
  (( ${#missing[@]} )) || return 0
  if [[ -n ${GSP_RM_OBJECT:-} ]]; then
    candidates=("$GSP_RM_OBJECT")
  else
    candidates=("$sources"/nvidia*580.178.04/{kernel-open/nvidia,nvidia}/nv-kernel.o_binary)
  fi
  local extractor=tools/extract_gsp_boot_ucode.py input out
  local -a reader=()
  stage=$(mktemp -d /tmp/nvdriver-ad102.XXXXXXXX)
  trap 'rm -rf -- "$stage"; if [[ -n "$publish" ]]; then sudo rm -rf -- "$publish"; fi' EXIT
  out=$stage
  if (( EUID == 0 )); then
    # A root-run installer may live under /root. Isolate the parser and its output
    # directory under an unused dynamic UID (not shared `nobody`) so no other local
    # process can tamper with extracted firmware before publication.
    local priv_id="" cand
    for cand in $(seq 61184 65519); do
      if ! getent passwd "$cand" >/dev/null 2>&1 && ! getent group "$cand" >/dev/null 2>&1; then
        priv_id=$cand
        break
      fi
    done
    if [[ -z "$priv_id" ]]; then
      echo 'ERROR: no unused dynamic UID/GID available for isolated Ada firmware extraction.' >&2
      return 1
    fi
    reader=(setpriv --reuid="$priv_id" --regid="$priv_id" --clear-groups --no-new-privs)
    out=$stage/out
    install -d -m 0700 -o "$priv_id" -g "$priv_id" "$out"
    install -m 0444 "$extractor" "$stage/extract.py"
    extractor=$stage/extract.py
    chmod 0711 "$stage"
  fi
  for obj in "${candidates[@]}"; do
    [[ -r "$obj" ]] || continue
    input=$obj
    if (( EUID == 0 )); then
      input=$stage/nv-kernel.o_binary
      install -m 0400 -o "$priv_id" -g "$priv_id" "$obj" "$input"
    fi
    if "${reader[@]}" python3 -I "$extractor" --chip ad102 --rm-object "$input" --out-dir "$out"; then
      # Publish complete files with a no-replace link on the destination filesystem.
      [[ -d "$dest" ]] || sudo install -d -m 0755 "$dest"
      publish=$(sudo mktemp -d "$dest/.nvdriver-XXXXXXXX")
      for name in "${missing[@]}"; do
        # Open parser output as its writer, including on a root-run install.
        "${reader[@]}" cat -- "$out/ad102/gsp/$name" | sudo tee -- "$publish/$name" >/dev/null
        sudo chmod 0644 "$publish/$name"
      done
      for name in "${missing[@]}"; do
        firmware_present "$name" && continue
        sudo ln -T -- "$publish/$name" "$dest/$name" || [[ -f "$dest/$name" ]] || return 1
      done
      return 0
    fi
  done
  echo 'Missing Ada firmware. Set GSP_RM_OBJECT to kernel-open/nvidia/nv-kernel.o_binary from the 580.178.04 open-kernel package.' >&2
  return 1
)
