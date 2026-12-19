import BarrierStream
import QueryStream

/-! Emit the canonical words from left to right. Require a real answer
from the same hash callback as the query paths for every emitted call. -/
namespace BarrierBuffer
open FieldStream (put store Tape)
open QueryStream (Hash replay)
section

def extend (b : ByteArray) (ns : List Nat) :=
  ns.foldl (fun a n => a ++ put 4 n) b

theorem packed (b : ByteArray) (ns : List Nat) :
    extend b ns = b ++ store ns := by
  induction ns generalizing b with
  | nil => simp [extend,store]
  | cons n rest ih =>
    change extend (b ++ put 4 n) rest = _
    rw [ih,ByteArray.append_assoc,store]

def encode (ns : List Nat) := extend ByteArray.empty ns

theorem encoded (ns : List Nat) : encode ns = store ns := by
  rw [encode,packed,ByteArray.empty_append]

def accept (hash : Hash) (calls : Option Tape) : Option Tape :=
  calls.filter (replay hash)

theorem checked {hash : Hash} {calls : Option Tape} {l : Tape}
    (ok : accept hash calls = some l) : calls = some l ∧ replay hash l = true := by
  exact Option.filter_eq_some_iff.mp ok

end
end BarrierBuffer
