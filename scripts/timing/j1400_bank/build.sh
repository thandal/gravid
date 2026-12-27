#!/usr/bin/env bash
# Build the TEMPO2 binary-delay tool used by common.native_delays.
set -eu
src_dir=$(cd "$(dirname "$0")" && pwd)
repo_dir=$(cd "$src_dir/../../.." && pwd)
prefix=${J1400_TEMPO2_PREFIX:-"$repo_dir/.conda"}
out=${J1400_WORK:-"$repo_dir/results/timing/j1400_bank"}/bin
mkdir -p "$out"
g++ -O2 "-I$prefix/include" "-L$prefix/lib" "-Wl,-rpath,$prefix/lib" \
    "$src_dir/../o4ab_targets/native/delays.C" -ltempo2 -o "$out/delays"
echo "built $out/delays"
