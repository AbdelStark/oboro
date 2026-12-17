#!/usr/bin/env bash
# Run in the directory containing Bf16Grid.olean with its dependencies on LEAN_PATH.
set -euo pipefail
export LEAN_PATH="$PWD${LEAN_PATH:+:$LEAN_PATH}"
root=$(cd "$(dirname "$0")/.." && pwd)
tmp=$(mktemp -d /tmp/oboro-bf16.XXXXXXXX)
trap 'rm -rf "$tmp"' EXIT
git -C "$root" archive HEAD | tar -xf - -C "$tmp"
cat >> "$tmp/crates/oboro-ir/src/native_fp/digit_grid.rs" <<'RUST'

#[test]
fn export_grid_boundaries() {
    use std::{env, io::Write};
    let mut f =
        std::io::BufWriter::new(std::fs::File::create(env::var("PAIR_FOR_LEAN").unwrap()).unwrap());
    for v in u16::MIN..=u16::MAX {
        let (m, b) = decode(v).unwrap_or((1, 1));
        let t = if m == 0 {
            0
        } else {
            m.unsigned_abs().trailing_zeros()
        };
        for d in [0u32, 1, 6, 7, 48, 49, 55, 56, 70] {
            let g = ((b as u32) - 1 + t).saturating_sub(d).min(211);
            let plan = Bf16DigitGrid::from_descriptor(g as i32 - 133, 8).unwrap();
            let (j, l, h) = match plan.pair(v) {
                Ok(p) => (p.index, p.low, p.high),
                Err(_) => (8, 0, 0),
            };
            writeln!(f, "{v} {g} {t} {j} {l} {h}").unwrap();
        }
    }
    f.flush().unwrap();
    let mut r = std::io::BufWriter::new(
        std::fs::File::create(env::var("ROUND_FOR_LEAN").unwrap()).unwrap(),
    );
    let mut compare = |n: i128, e: i32| {
        let a = super::accumulator::round_dyadic(n, e);
        let mut b = ExactDot::default();
        if b.add(n, e).is_ok() {
            assert_eq!(a, b.round_bf16_detail::<false>().map(|x| x.0));
        } else {
            assert!(e > 196 && a == Err(NativeFpError::Overflow));
        }
        writeln!(r, "{n} {} {}", e + 266, a.unwrap_or(65535)).unwrap();
    };
    for v in 0u16..0x7f80 {
        let (m, b) = decode(v).unwrap();
        for d in 1..=3 {
            let n = i128::from(m) * 4 + d;
            for x in [n, -n] {
                compare(x, i32::from(b) - 136);
            }
        }
    }
    let mut z = 29u128;
    for e in -266..=254 {
        for n in [0, 1, -1, i128::MAX, i128::MIN, i128::MIN + 1, i128::MAX - 1] {
            compare(n, e);
        }
        for _ in 0..128 {
            z = z.wrapping_mul(0xda942042e4dd58b5).wrapping_add(1);
            let n = (z as i128) >> ((z >> 64) % 128);
            compare(n, e);
        }
    }
    r.flush().unwrap();
}
RUST
cat > "$tmp/GridChecker.lean" <<'LEAN'
import Bf16Grid
open Bf16Grid PlaneBounds

def checkRow (line : String) : Bool := Id.run do
  match line.trimAscii.toString.splitOn " " with
  | [n,e,r] =>
    return (BinaryRounding.round e.toNat! n.toInt!).getD 65535 == r.toNat!
  | [v,g,t,j,l,h] =>
    let word : Word := ⟨v.toNat!%65536, Nat.mod_lt _ (by decide)⟩
    match decode word g.toNat! t.toNat! with
    | none => return j == "8"
    | some p =>
      return p.start.val == j.toNat! &&
        sign p * (p.bits%128 : ℕ) == l.toInt! && sign p * (p.bits/128 : ℕ) == h.toInt!
  | _ => return false

def main (files : List String) : IO Unit := do
  for path in files do
    let f ← IO.FS.Handle.mk path .read
    let mut count := 0
    repeat
      let line ← f.getLine
      if line.isEmpty then break
      unless checkRow line do throw <| IO.userError s!"{path} {count} {line}"
      count := count + 1
    IO.println s!"{path} {count} rows matched"
LEAN
(
    cd "$tmp"
    CARGO_TARGET_DIR="$tmp/target" PAIR_FOR_LEAN="$tmp/pairs" ROUND_FOR_LEAN="$tmp/round" \
        cargo test --locked --offline --release -p oboro-ir --lib export_grid_boundaries
    test "$(wc -l < pairs)" -eq 589824
    test "$(wc -l < round)" -eq 266175
)
lean --run "$tmp/GridChecker.lean" "$tmp/round" "$tmp/pairs"
