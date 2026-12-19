import CausalTape

/-! Recover the arithmetic contribution to the seven exact preimages.
This is a projection of already checked calls, not a validator. -/
namespace BarrierPayload
open FieldStream (Block Tape put_size)
open BarrierStream (symbols transition header descriptor terminal)
open CausalDraw (Inputs Turn)
open CausalTape (pair finalCall)
section
set_option maxHeartbeats 950000
set_option maxRecDepth 8192

def suffix (start : Nat) (x : ByteArray) := x.extract start x.size

def payload (x y : ByteArray) : Turn := ⟨suffix 209 x,suffix 14 y⟩

def last (x : ByteArray) := x.extract 115 (115+81*64)

def read (t : Tape) : Option Inputs :=
  match t with
  | [(a,_),(x,_),(b,_),(y,_),(c,_),(z,_),(d,_)] =>
    some ⟨payload a x,payload b y,payload c z,last d⟩
  | _ => none

theorem suffix_eq {x y : ByteArray} {i : Nat} (h : x.size = i) :
    suffix i (x ++ y) = y :=
  ByteArray.extract_append_eq_right h.symm ByteArray.size_append

theorem emitted (src first : Nat) (i : Fin 3) (old next : Block) (n : Nat) (x : Turn) :
    payload (transition src first i old next x.data) (symbols i n x.values) = x := by
  unfold payload transition symbols
  rw [suffix_eq (by simp only [ByteArray.size_append,old.property,next.property,
      header,descriptor,put_size]; decide),
    suffix_eq (by simp only [ByteArray.size_append,put_size])]

theorem finalBytes (src : Nat) (old : Block) (x coeff : ByteArray) (h : x.size = 81*64) :
    last (terminal src old x coeff) = x := by
  unfold last terminal
  have slice (a : ByteArray) (sz : a.size = 115) :
      (a ++ x ++ coeff).extract 115 (115+81*64) = x := by
    have right : 115+81*64 = (a ++ x).size := by rw [ByteArray.size_append,sz,h]
    rw [right,ByteArray.extract_append_size_left]
    exact ByteArray.extract_append_eq_right sz.symm ByteArray.size_append
  apply slice
  simp only [ByteArray.size_append,old.property,put_size]
  decide

theorem issued {hash : QueryStream.Hash} {src first fuel n count : Nat}
    {s : CellStream.Shape} {old prev : Block} {q : Inputs} {body : ByteArray}
    {o : CausalTape.Receipt}
    (ok : CausalTape.issue hash src first s old q fuel prev n count body = some o) :
    read o.calls = some q := by
  simp only [CausalTape.issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,_,⟨_,_,_,_,_,_,_⟩,_,⟨_,_,_,_,_,_,_⟩,_,
    ⟨_,_,_,_,_,_,_⟩,_,⟨_,_,_,_,_⟩,done_,eq⟩ := ok
  cases eq
  have h := (BarrierStream.finished
    (BarrierBuffer.checked (CausalDraw.ended done_).1).1).2.2.1
  simp only [pair,finalCall,List.cons_append,List.nil_append,read,emitted,finalBytes _ _ _ _ h]

theorem same {hash : QueryStream.Hash} {src first fuel n count : Nat}
    {s : CellStream.Shape} {old prev : Block} {q : Inputs} {body : ByteArray}
    {o : CausalTape.Receipt} {t : Tape} {raw : Inputs}
    (ok : CausalTape.issue hash src first s old q fuel prev n count body = some o)
    (aligned : o.calls = t) (checked : read t = some raw) : q = raw := by
  rw [← aligned,issued ok] at checked
  exact Option.some.inj checked

end
end BarrierPayload
