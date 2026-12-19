import EmbeddingStream
import RegistryStream

/-! The 9,348 bytes of a public embedding member. Its index must
match the next input token. The last prediction has no input row. -/
namespace EmbeddingWire
open FieldStream (Block Tape)
open QueryStream (Hash)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

abbrev Row := Fin 4096 → Fin 65536

def words (b : ByteArray) : Row := EmbeddingStream.row (b.extract 4 8196) 0

def salt (b : ByteArray) (h : b.size = 9348) := RegistryStream.block b 8196 (by omega)

def siblings (b : ByteArray) (h : b.size = 9348) :=
  List.ofFn fun i : Fin 17 => RegistryStream.block b (8260+64*i.val) (by omega)

def parent (i : Nat) (a b : Block) :=
  if i%2 = 0 then PathStream.parent a b else PathStream.parent b a

def ascend (hash : Hash) : Nat → Block → List Block → Block × Tape
  | _, a, [] => (a,[])
  | i, a, b::bs =>
    let p := RootStream.call hash (parent i a b)
    let upper := ascend hash (i/2) p.2 bs
    (upper.1,p::upper.2)

def message (i : Nat) (s : Block) (r : Row) :=
  RootStream.input ⟨12,1,1,4096⟩ 4 i s (Array.ofFn fun j => (r j).val)

def calls (hash : Hash) (i : Nat) (b : ByteArray) (h : b.size = 9348) :=
  let p := RootStream.call hash (message i (salt b h) (words b))
  let t := ascend hash i p.2 (siblings b h)
  (t.1,p::t.2)

def read (hash : Hash) (root : Block) (i : Nat) (b : ByteArray) : Option (Row × Tape) :=
  if h : b.size = 9348 then
    if i < 128256 ∧ BitWindow.little b 0 4 = i then
      let p := calls hash i b h
      if p.1 = root then some (words b,p.2) else none
    else none
  else none

def batch (hash : Hash) (root : Block) : List Nat → List ByteArray → Option (List Row × Tape)
  | [], [] => some ([],[])
  | i::rest, b::bs => do
    let x ← read hash root i b
    let y ← batch hash root rest bs
    return (x.1::y.1,x.2 ++ y.2)
  | _, _ => none

theorem depth (hash : Hash) (i : Nat) (a : Block) (xs : List Block) :
    (ascend hash i a xs).2.length = xs.length := by
  induction xs generalizing i a with
  | nil => rfl
  | cons b bs ih => simp only [ascend,List.length_cons,ih]

theorem framed {hash : Hash} {root : Block} {i : Nat} {b : ByteArray} {r : Row} {t : Tape}
    (ok : read hash root i b = some (r,t)) :
    ∃ h : b.size = 9348, i < 128256 ∧ BitWindow.little b 0 4 = i ∧ r = words b ∧
      (calls hash i b h).1 = root ∧ (calls hash i b h).2 = t ∧ t.length = 18 := by
  unfold read at ok
  split at ok
  · rename_i h
    split at ok
    · rename_i good
      dsimp only at ok
      split at ok
      · rename_i hit
        cases ok
        refine ⟨h,good.1,good.2,rfl,hit,rfl,?_⟩
        simp only [calls,List.length_cons,depth,siblings,List.length_ofFn]
      · cases ok
    · cases ok
  · cases ok

end
end EmbeddingWire
