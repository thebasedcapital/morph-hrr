#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
RUSTFLAGS="-C target-cpu=native" cargo build --release
for ext in so dylib dll; do
  if [ -f "target/release/libmorph_hrr_native.${ext}" ]; then
    cp "target/release/libmorph_hrr_native.${ext}" "../src/morph_hrr/"
    echo "Installed ../src/morph_hrr/libmorph_hrr_native.${ext}"
  fi
done
