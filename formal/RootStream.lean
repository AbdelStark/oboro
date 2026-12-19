import QueryStream

/-! A complete base tree has no sibling tape. Pair adjacent hashes in
increasing column order, keeping the input and answer of every call. -/
namespace RootStream
open FieldStream (Block Tape)
open QueryStream (Hash)
section

def call (hash : Hash) (b : ByteArray) := (b,hash b)

def pairs (hash : Hash) : List Block → Tape → Tape
  | a::b::xs, acc => pairs hash xs (call hash (PathStream.parent a b)::acc)
  | _, acc => acc.reverse

def level (hash : Hash) (xs : List Block) := pairs hash xs []

def fold (hash : Hash) : Nat → List Block → List Block × Tape
  | 0, xs => (xs,[])
  | n+1, xs =>
    let l := level hash xs
    let upper := fold hash n (l.map Prod.snd)
    (upper.1,l ++ upper.2)

def full (s : CellStream.Shape) : CellStream.Shape := ⟨s.high,s.height,s.height,2^s.high⟩

def input (s : CellStream.Shape) (src j : Nat) (salt : Block) (ws : Array Nat) :=
  CellStream.leaf src s.rows j salt (CellStream.body (full s) ws 0)

def leaves (hash : Hash) (n : Nat) (msg : Nat → ByteArray) :=
  (List.range (2^n)).map fun j => call hash (msg j)

def build (hash : Hash) (n : Nat) (msg : Nat → ByteArray) : List Block × Tape :=
  let l := leaves hash n msg
  let upper := fold hash n (l.map Prod.snd)
  (upper.1,l ++ upper.2)

theorem accumulated (hash : Hash) (xs : List Block) (acc : Tape) :
    pairs hash xs acc = acc.reverse ++ level hash xs := by
  match xs with
  | [] => simp [level,pairs]
  | [_] => simp [level,pairs]
  | a::b::t =>
    let e := call hash (PathStream.parent a b)
    change pairs hash t (e::acc) = acc.reverse ++ pairs hash t [e]
    rw [accumulated hash t (e::acc),accumulated hash t [e]]
    simp
termination_by xs.length

theorem paired (hash : Hash) (a b : Block) (xs : List Block) :
    level hash (a::b::xs) = call hash (PathStream.parent a b) :: level hash xs := by
  unfold level
  rw [pairs,accumulated]
  rfl

end
end RootStream
