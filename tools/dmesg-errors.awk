# SPDX-License-Identifier: MIT
# Count actionable driver errors and suppressed diagnostics in a scanout-gate
# dmesg window.
#
# The modeset driver probes every DP connector while it brings a head up. An
# unconnected DP port (or a second connected DP port) can log DPCD/AUX read
# failures while the selected connector completes its modeset cleanly. When
# CONNECTOR_MAP (nv_conn_probe output) names the selected connector, suppress
# those DPCD caps and AUX read diagnostics only for other connectors whose name
# is DP-*. DP AUX write failures stay actionable: they may be DSC/FEC or
# teardown programming, not a probe of an idle port. Every other error, and
# every failure for the selected connector or an unknown dpy, still counts.
# Without a usable map, nothing is suppressed. The result is "errors ignored":
# suppressed lines are reported separately, never counted as errors.

function normalize_hex(raw) {
    sub(/^0[xX]/, "", raw)
    sub(/^0+/, "", raw)
    if (raw == "")
        raw = "0"
    return tolower(raw)
}

function ignored_line(line,    dpy, name) {
    if (!filter_enabled)
        return 0
    dpy = ""
    if (line ~ /nvidia_rs_modeset:[ \t]+dpy 0x[0-9a-fA-F]+[ \t]+DPCD caps:/) {
        if (match(line, /dpy 0x[0-9a-fA-F]+[ \t]+DPCD caps:/)) {
            dpy = substr(line, RSTART + 4, RLENGTH - 4)
            sub(/[ \t]+DPCD caps:$/, "", dpy)
        }
    } else if (line ~ /nvidia_rs_modeset:[ \t]+DP AUX rd / &&
               match(line, /dpy=0x[0-9a-fA-F]+/)) {
        dpy = substr(line, RSTART + 4, RLENGTH - 4)
    }
    if (dpy == "")
        return 0
    dpy = normalize_hex(dpy)
    if (!(dpy in connector_name))
        return 0
    name = connector_name[dpy]
    return name ~ /^DP-/ && name != selected
}

BEGIN {
    error_re = "nvidia_rs[a-z_]*: .*(\\*ERROR\\*|[Rr]eject|[Ff]ail|[Tt]imeout)"
    selected = ENVIRON["SELECTED_CONNECTOR"]
    map = ENVIRON["CONNECTOR_MAP"]
    filter_enabled = 0
    if (selected != "" && map != "") {
        selected_seen = 0
        while ((rc = (getline line < map)) > 0) {
            if (line ~ /^BIT[ \t]+[0-9]+[ \t]+dpyId=0x[0-9a-fA-F]+/ &&
                match(line, /dpyId=0x[0-9a-fA-F]+/)) {
                dpy = substr(line, RSTART, RLENGTH)
                dpy = substr(dpy, 7)
                dpy = normalize_hex(dpy)
                if (match(line, /name=[^ \t]+/)) {
                    name = substr(line, RSTART, RLENGTH)
                    name = substr(name, 6)
                    connector_name[dpy] = name
                    if (name == selected)
                        selected_seen = 1
                }
            }
        }
        close(map)
        if (selected_seen)
            filter_enabled = 1
    }
    count = 0
    ignored = 0
}

$0 ~ error_re {
    if (ignored_line($0))
        ignored++
    else
        count++
}

END {
    print count + 0, ignored + 0
}
