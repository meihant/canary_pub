#!/bin/bash
# Source before Apptainer: preserve the host's native-architecture sandbox binary.
# Data and binaries are cached on work; never execute generated code on the host.
canary_tools_root=${1:?run root required}/environment/$(uname -m)
mkdir -p "$canary_tools_root/bin" "$canary_tools_root/libexec"
if command -v bwrap >/dev/null 2>&1; then
    canary_bwrap_source=$(command -v bwrap)
    (
        flock -x 9
        if [ -e "$canary_tools_root/libexec/bwrap" ]; then
            cmp "$canary_bwrap_source" "$canary_tools_root/libexec/bwrap"
        else
            cp "$canary_bwrap_source" "$canary_tools_root/libexec/bwrap.partial"
            chmod 755 "$canary_tools_root/libexec/bwrap.partial"
            mv "$canary_tools_root/libexec/bwrap.partial" "$canary_tools_root/libexec/bwrap"
        fi
        cp "$(dirname "${BASH_SOURCE[0]}")/bwrap.sh" "$canary_tools_root/bin/bwrap.partial"
        chmod 755 "$canary_tools_root/bin/bwrap.partial"
        mv "$canary_tools_root/bin/bwrap.partial" "$canary_tools_root/bin/bwrap"
        sha256sum "$canary_tools_root/bin/bwrap" "$canary_tools_root/libexec/bwrap" > "$canary_tools_root/bwrap.sha256"
    ) 9>"$canary_tools_root/bwrap.lock"
    export APPTAINERENV_PREPEND_PATH="$canary_tools_root/bin${APPTAINERENV_PREPEND_PATH:+:$APPTAINERENV_PREPEND_PATH}"
fi
