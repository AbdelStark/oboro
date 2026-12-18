import FieldStream

/-! Raw SHA-512 inputs for the three public recursive transitions, their
symbol lists and the final coefficient vector. No hash implementation. -/
namespace BarrierStream
open FieldStream (put Block Tape)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def descriptor (src level rows cols blowup count : Nat) :=
  put 4 src ++ put 1 level ++ put 1 rows ++ put 1 cols ++ put 1 blowup ++
    put 1 6 ++ put 4 count

def header (src first : Nat) (i : Fin 3) :=
  "OBORO-PUBLIC-RECURSIVE-V1".toUTF8 ++
    put 1 0 ++ put 1 4 ++ put 1 i.val ++ put 1 16 ++
    descriptor src 0 first 18 1 1500 ++ descriptor (src+1) 1 4 14 2 1000 ++
    descriptor (src+2) 2 4 10 2 1000 ++ descriptor (src+3) 3 4 6 2 1000

def transition (src first : Nat) (i : Fin 3) (old new : Block) (data : ByteArray) :=
  header src first i ++ old.val ++ new.val ++ data

def symbols (i : Fin 3) (n : Nat) (values : ByteArray) :=
  put 1 i.val ++ put 1 16 ++ put 4 4 ++ put 8 n ++ values

def terminal (src : Nat) (old : Block) (data coeff : ByteArray) :=
  "OBORO-PUBLIC-CIRCLE-TERMINAL-V1".toUTF8 ++ put 1 16 ++ put 1 3 ++
    put 1 8 ++ put 1 6 ++ put 4 (src+3) ++ put 4 4 ++ put 4 6 ++ put 4 1000 ++
    old.val ++ data ++ coeff

def words (first : Nat) (i : Fin 3) :=
  (if i.val = 0 then 2^first else 16) + 2^(18-4*i.val) + 1

def limit (i : Fin 3) := if i.val = 0 then 1500 else 1000

def step (src first : Nat) (i : Fin 3) (old new : Block) (data : ByteArray)
    (n : Nat) (values : ByteArray) (root syms : Block) : Option Tape :=
  if src+3 < 2^32 ∧ first ≤ 31 ∧ data.size = words first i * 64 ∧
      0 < n ∧ n ≤ limit i ∧ values.size = n*64 then
    some [(transition src first i old new data,root),(symbols i n values,syms)]
  else none

def finish (src : Nat) (old : Block) (data coeff : ByteArray) (root : Block) : Option Tape :=
  if src+3 < 2^32 ∧ data.size = 81*64 ∧ coeff.size = 64*64 then
    some [(terminal src old data coeff,root)]
  else none

variable {src first n : Nat} {i : Fin 3} {old new root syms : Block}
    {data values : ByteArray} {l : Tape}

theorem stepped (ok : step src first i old new data n values root syms = some l) :
    l = [(transition src first i old new data,root),(symbols i n values,syms)] ∧
    src+3 < 2^32 ∧ first ≤ 31 ∧ data.size = words first i * 64 ∧
    0 < n ∧ n ≤ limit i ∧ values.size = n*64 := by
  unfold step at ok
  split at ok
  · exact ⟨(Option.some.inj ok).symm,by assumption⟩
  · contradiction

theorem finished (ok : finish src old data values root = some l) :
    l = [(terminal src old data values,root)] ∧
    src+3 < 2^32 ∧ data.size = 81*64 ∧ values.size = 64*64 := by
  unfold finish at ok
  split at ok
  · exact ⟨(Option.some.inj ok).symm,by assumption⟩
  · contradiction

end
end BarrierStream
