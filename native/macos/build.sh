#!/bin/sh
# Builds the pressure helper. Usage: build.sh [OUTPUT]
set -eu
here=$(cd "$(dirname "$0")" && pwd)
output=${1:-"$here/build/engine-pressure-helper"}
mkdir -p "$(dirname "$output")"
swiftc -O -swift-version 5 -module-name PressureHelper \
  -target arm64-apple-macos15.0 -o "$output" "$here/main.swift"
