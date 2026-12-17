#!/usr/bin/env bash
# Run in the directory containing PackingWire.olean.
set -euo pipefail
export LEAN_PATH="$PWD${LEAN_PATH:+:$LEAN_PATH}"
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d /tmp/oboro-packing.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
git -C "$root" archive HEAD | tar -xf - -C "$tmp"
cat > "$tmp/PackingCases.lean" <<'LEAN'
import PackingWire
open PackingWire

def hex (c : Char) := if c.isDigit then c.toNat-48 else c.toNat-87

def check (line : String) : Bool := Id.run do
  let rows::width::wire::words := line.trimAscii.toString.splitOn " " | return false
  let r := rows.toNat!
  let w := width.toNat!
  let digits := wire.toList.toArray
  let mut buf := ByteArray.empty
  for i in [:digits.size/2] do
    buf := buf.push (16 * hex digits[2*i]! + hex digits[2*i+1]!).toUInt8
  let some ps := frame r 1 buf | return false
  let some p := ps[0]? | return false
  let sums := words.toArray
  if sums.size != r*w || ps.size != 1 then return false
  for i in [:r] do
    if rank p i != 0 then return false
    for j in [:w] do
      if claim p i j != sums[i*w+j]!.toInt! then return false
      if groupStart p 0 w j != some j then return false
    if claim p i w != 0 then return false
  let junk := (buf.push 0).set! 8 (buf[8]! + 1)
  return [buf.set! 7 1, buf.extract 0 (buf.size-1), buf.push 0, junk].all
    (fun b => (frame r 1 b).isNone) && (frame r 2 buf).isNone

def main (files : List String) : IO Unit := do
  for path in files do
    let lines := (← IO.FS.lines path)
    for i in [:lines.size] do
      unless check lines[i]! do throw <| IO.userError s!"mismatch at case {i}"
    unless lines.size == 26 do throw <| IO.userError s!"expected 26 cases, got {lines.size}"
    IO.println s!"{lines.size} matrices matched, {5*lines.size} malformed cases rejected"
LEAN
(
    cd "$tmp"
    python3 -B - <<'PY'
from pathlib import Path
src = Path("crates/oboro/src/public_bf16_projection/packed.rs")
text = src.read_text()
needle = "        assert_eq!(dirty, sums);"
assert text.count(needle) == 1
export = r"""
        // Emit the same canonical matrix as the only group in one OBIC frame.
        use std::{fs::OpenOptions, io::Write};
        let mut data = Vec::new();
        assert!(write(&mut data, &vec![0; rows], 1, usize::MAX));
        data.extend(((1u16 << width) - 1).to_le_bytes());
        data.extend(&encoded);
        let mut frame = b"OBIC\x01\0\0\0".to_vec();
        frame.extend((data.len() as u64).to_le_bytes());
        frame.extend(data);
        let mut out = OpenOptions::new().create(true).append(true).open("packing-cases").unwrap();
        write!(out, "{} {} ", rows, width).unwrap();
        for b in frame { write!(out, "{b:02x}").unwrap(); }
        for word in sums { write!(out, " {word}").unwrap(); }
        writeln!(out).unwrap();
"""
src.write_text(text.replace(needle, needle + export))
PY
    CARGO_TARGET_DIR="$tmp/target" cargo test --locked --offline --release -p oboro --lib \
        all_five_modes_selected_and_roundtripped_across_ragged_heights
)
lean --run "$tmp/PackingCases.lean" "$tmp/crates/oboro/packing-cases"
