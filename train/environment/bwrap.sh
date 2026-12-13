#!/bin/sh
# Apptainer marks its root unbindable. Change propagation only in a fresh
# user+mount namespace, then let bubblewrap build the isolated grading root.
set -eu
exec unshare --user --map-root-user --mount /bin/sh -ec '
    mount --make-rprivate /
    exec "$@"
' canary-bwrap "$(dirname "$0")/../libexec/bwrap" "$@"
