#!/bin/sh
set -eu

crate_dir=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
repo_dir=$(CDPATH= cd -- "$crate_dir/../.." && pwd)
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-/tmp/oboro-target/ffi}"
case "$CARGO_TARGET_DIR" in
    /*) ;;
    *) CARGO_TARGET_DIR="$PWD/$CARGO_TARGET_DIR" ;;
esac
export PYTHONDONTWRITEBYTECODE=1
cd "$repo_dir"

python3 "$crate_dir/generate_header.py" --check
cargo fmt --manifest-path "$crate_dir/Cargo.toml" -- --check
cargo clippy --locked --offline --manifest-path "$crate_dir/Cargo.toml" --all-targets -- -D warnings
cargo test --locked --offline --manifest-path "$crate_dir/Cargo.toml"
cargo build --release --locked --offline --manifest-path "$crate_dir/Cargo.toml"
lib_dir="$CARGO_TARGET_DIR/release"
case "$(uname -s)" in
    Darwin) lib_suffix=dylib ;;
    Linux) lib_suffix=so ;;
    *) echo "C and ctypes smoke supports macOS and Linux" >&2; exit 1 ;;
esac
"${CC:-cc}" -std=c11 -Wall -Wextra -Werror -I"$crate_dir/include" "$crate_dir/tests/smoke.c" \
    -L"$lib_dir" -loboro_bridge_ffi "-Wl,-rpath,$lib_dir" -o "$tmp_dir/smoke"
"$tmp_dir/smoke"
OBORO_BRIDGE_LIBRARY="$lib_dir/liboboro_bridge_ffi.$lib_suffix" \
    PYTHONPATH="$repo_dir/python" \
    python3 -m unittest discover -s "$repo_dir/python/oboro_bridge/tests" -v
