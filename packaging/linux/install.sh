#!/bin/sh
# Installs or upgrades the engine for the current user. Needs no administrator rights.
#
#   ./install.sh [--prefix DIR]      default: ~/.local
set -eu

fail() { echo "$1" >&2; exit 1; }

prefix=${HOME:?}/.local
case ${1:-} in
    "") ;;
    --prefix) [ -n "${2:-}" ] || fail "--prefix needs a folder."; prefix=$2 ;;
    *) fail "Usage: ./install.sh [--prefix DIR]" ;;
esac
here=$(cd "$(dirname "$0")" && pwd -P)
name=memory-aware-engine

[ "$(uname -s) $(uname -m)" = "Linux x86_64" ] || fail "This package is for Linux on x86_64."
needed=$(cat "$here/glibc-version")
found=$(getconf GNU_LIBC_VERSION 2>/dev/null | cut -d' ' -f2)
[ -n "$found" ] || fail "This package needs a Linux system with glibc $needed or newer."
oldest=$(printf '%s\n%s\n' "$needed" "$found" | sort -V | head -n 1)
[ "$oldest" = "$needed" ] || fail "This package needs glibc $needed or newer. Found: $found."
grep -qw avx2 /proc/cpuinfo || fail "This package needs a processor with AVX2."

mkdir -p "$prefix/lib" "$prefix/bin"
prefix=$(cd "$prefix" && pwd -P)
target=$prefix/lib/$name
link=$prefix/bin/engine
wanted=../lib/$name/bin/engine
if [ -e "$target" ] && [ ! -f "$target/build-info.json" ]; then
    fail "$target exists and is not an installed engine. Nothing was changed."
fi
if [ -e "$link" ] || [ -L "$link" ]; then
    [ "$(readlink "$link")" = "$wanted" ] || fail "Another program is at $link. Nothing was changed."
fi
if pgrep -f "$target/python/bin" >/dev/null 2>&1; then
    fail "The engine is running. Stop it first."
fi

# The old version stays in place until the new one has started once.
rm -rf "$target.new"
trap 'rm -rf "$target.new"' EXIT
cp -RP "$here/engine" "$target.new"
version=$("$target.new/bin/engine" version) || fail "The program does not start on this system."
rm -rf "$target.old"
[ ! -e "$target" ] || mv "$target" "$target.old"
mv "$target.new" "$target"
rm -rf "$target.old"
ln -sfn "$wanted" "$link"

echo "Installed version $version in $target"
echo "To remove it: $target/uninstall.sh"
case ":$PATH:" in
    *":$prefix/bin:"*) echo "Next: engine doctor" ;;
    *) echo "$prefix/bin is not in PATH. Add it, or run: $link doctor" ;;
esac
