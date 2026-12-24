#!/bin/sh
# Checks a package on macOS or Linux: install, offline start, upgrade and removal.
# Use a clean machine or a new user account. It stops if data of the engine already exists.
#
#   sh check.sh PACKAGE [--from OLDER_PACKAGE] [--model ALIAS]
#
# --from   upgrade from an older package. Without it, the same package is installed twice.
# --model  also download, measure and serve a real model. Takes long and needs the network first.
set -eu

package=${1:?Usage: sh check.sh PACKAGE [--from OLDER_PACKAGE] [--model ALIAS]}
shift
older=$package
model=""
while [ $# -gt 0 ]; do
    case $1 in
        --from) older=${2:?--from needs a package} ;;
        --model) model=${2:?--model needs an alias} ;;
        *) echo "Unknown option $1" >&2; exit 2 ;;
    esac
    shift 2
done
system=$(uname -s)
if [ "$system" = Darwin ]; then prefix=/usr/local; else prefix=$HOME/.local; fi
program=$prefix/lib/memory-aware-engine
engine=$prefix/bin/engine
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
skipped=""

step() { printf '\n== %s\n' "$1"; }
fail() { echo "FAILED: $1" >&2; exit 1; }
skip() { skipped="$skipped
  - $1"; }
as_owner() { if [ -w "$prefix/lib" ]; then "$@"; else sudo "$@"; fi; }

install() {
    if [ "$system" = Darwin ]; then
        sudo installer -pkg "$1" -target /
    else
        rm -rf "$work/package"
        mkdir "$work/package"
        tar -xzf "$1" -C "$work/package"
        sh "$work"/package/*/install.sh --prefix "$prefix"
    fi
}

selftest() { "$program/python/bin/python3.12" -I -B "$program/selftest.py" "$@"; }

models_folder() {
    "$program/python/bin/python3.12" -I -B -c \
        'from engine_app.platforms.common.directories import standard_paths as p; print(p().models)'
}

offline_selftest() {
    # A separate network without a connection, where Linux allows it.
    if [ "$system" = Linux ] && unshare -rn true 2>/dev/null; then
        unshare -rn "$program/python/bin/python3.12" -I -B "$program/selftest.py" --offline "$@"
    elif [ -t 0 ]; then
        printf 'Disconnect this computer from every network, then press Enter. '
        read -r _
        selftest --offline "$@"
        printf 'You can connect it again. Press Enter. '
        read -r _
    else
        skip "offline start: nobody could disconnect the network"
        selftest "$@"
    fi
}

[ ! -e "$program" ] || fail "The engine is already installed. Remove it first."

step "Install"
install "$older"
models=$(models_folder)
if [ -e "$(dirname "$models")" ]; then
    "$program/uninstall.sh"
    fail "$(dirname "$models") already exists. Use a new user account, so that nothing is lost."
fi
"$engine" version
"$engine" --help >/dev/null

step "Doctor. Missing keys and models are expected here"
(cd / && "$engine" doctor) || fail "engine doctor found a problem"

if [ -n "$model" ]; then
    step "Download and measure $model"
    "$engine" pull "$model"
    "$engine" calibrate "$model"
else
    skip "a real model: run again with --model ALIAS"
fi

step "Start offline"
if [ -n "$model" ]; then offline_selftest --serve "$model"; else offline_selftest; fi

step "Upgrade"
[ "$older" != "$package" ] || skip "upgrade from an older version: the same package was used twice"
mkdir -p "$models"
echo keep >"$models/marker"
as_owner touch "$program/python/file-of-the-old-version"
install "$package"
[ ! -e "$program/python/file-of-the-old-version" ] || fail "files of the old version are left"
[ -f "$models/marker" ] || fail "the upgrade deleted the models folder"
selftest

step "Remove and keep the models"
"$program/uninstall.sh"
[ ! -e "$program" ] || fail "$program is left"
[ ! -L "$engine" ] || fail "$engine is left"
[ -f "$models/marker" ] || fail "the models folder is gone"

step "Install again, then remove with the models"
install "$package"
"$program/uninstall.sh" --delete-models
[ ! -e "$models" ] || fail "the models folder is left"
[ ! -e "$program" ] || fail "$program is left"

printf '\nAll checks passed.\n'
[ -z "$skipped" ] || echo "NOT TESTED:$skipped"
