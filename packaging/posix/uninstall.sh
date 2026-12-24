#!/bin/sh
# Removes the program. Settings, keys and downloaded models stay unless you ask.
#
#   uninstall.sh                     remove the program only
#   uninstall.sh --delete-models     also delete the downloaded models
#   uninstall.sh --delete-all-data   also delete models, settings, keys and measurements
set -eu

fail() { echo "$1" >&2; exit 1; }

# In a function, so that the shell has read everything before this file deletes itself.
main() {
    root=$(cd "$(dirname "$0")" && pwd -P)
    [ -f "$root/build-info.json" ] || fail "Run the uninstall.sh of an installed program."
    prefix=$(cd "$root/../.." && pwd -P)
    case ${1:-} in
        "") data="" ;;
        --delete-models) data=models ;;
        --delete-all-data) data=all ;;
        *) fail "Usage: uninstall.sh [--delete-models | --delete-all-data]" ;;
    esac
    if [ -n "$data" ] && [ "$(id -u)" = 0 ] && [ -n "${SUDO_USER:-}" ]; then
        fail "Run this without sudo. Otherwise it would look for the data of another user."
    fi
    if pgrep -f "$root/python/bin" >/dev/null 2>&1; then
        fail "The engine is running. Stop it first."
    fi
    "$root/python/bin/python3.12" -I -B "$root/user_data.py" "${data:-show}"
    [ "$data" != models ] || "$root/python/bin/python3.12" -I -B "$root/user_data.py" show
    sudo=""
    [ -w "$root" ] && [ -w "$prefix/lib" ] && [ -w "$prefix/bin" ] || sudo=sudo
    link=$prefix/bin/engine
    if [ "$(readlink "$link" 2>/dev/null)" = "../lib/${root##*/}/bin/engine" ]; then
        $sudo rm -f "$link"
    fi
    $sudo rm -rf "$root"
    # macOS keeps a record of installed packages.
    [ "$(uname -s)" != Darwin ] || $sudo pkgutil --forget memory-aware-engine >/dev/null 2>&1 || true
    echo "Removed the program."
}
main "$@"
exit
