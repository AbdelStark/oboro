import ColumnPacket
import CausalDraw

/-! Arrange for the state to fix the sampled column batch before the
field computation returns any symbols. Include the terminal layer. -/
namespace ColumnIssue
open FieldStream (Block Tape)
open QueryStream (Hash)
open CellStream (Shape)
open FoldStream (plan Step)
section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

def start (hash : Hash) (src first : Nat) (s : Shape) (i : Fin 3) (old : Block)
    (data body : ByteArray) (fuel : Nat) (prev : Block) (n : Nat) := do
  let (next,r,xs,v,j,t) ← CausalDraw.start hash src first i old data body fuel prev n
  let (_,u) ← SuffixStream.root body
  let bytes ← ColumnPacket.read hash s src i.castSucc xs old u
  return (next,r,xs,v,j,t,bytes)

def finish (hash : Hash) (src : Nat) (old : Block) (data body : ByteArray)
    (fuel : Nat) (prev : Block) (n : Nat) := do
  let (r,xs,v,j,t) ← CausalDraw.terminal hash src old data body fuel prev n
  let bytes ← ColumnPacket.read hash SuffixStream.folded src 3 xs old
    (body.extract 4096 body.size)
  return (r,xs,v,j,t,bytes)

variable {hash : Hash} {s : Shape} {i : Fin 3} {src first fuel n j k : Nat}
    {old next r prev v w : Block} {data body bytes vs rest : ByteArray}
    {xs : List Nat} {t u : Tape} {a : Step}

theorem issued
    (ok : start hash src first s i old data body fuel prev n = some (next,r,xs,v,j,t,bytes)) :
    CausalDraw.start hash src first i old data body fuel prev n = some (next,r,xs,v,j,t) ∧
    ∃ tail, SuffixStream.root body = some (next,tail) ∧
      ColumnPacket.read hash s src i.castSucc xs old tail = some bytes := by
  simp only [start,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_,_,_,_,_⟩,draw,⟨_,_⟩,front,_,packet,eq⟩ := ok
  cases eq
  refine ⟨draw,?_⟩
  simp only [CausalDraw.start,bind,Option.bind_eq_some_iff,front] at draw
  obtain ⟨⟨_,_⟩,same,_,_,_,_,eq⟩ := draw
  cases same
  cases eq
  exact ⟨_,front,packet⟩

theorem joined
    (ok : start hash src first s i old data body fuel prev n = some (next,r,xs,v,j,t,bytes))
    (done_ : CausalDraw.reply hash s i r xs vs body (fuel-t.length) v j = some (a,rest,w,k,u)) :
    (∃ tail, SuffixStream.root body = some (next,tail) ∧
      ColumnPacket.read hash s src i.castSucc xs old tail = some bytes) ∧
    FoldBody.level hash s i ⟨a.root,a.symbols⟩ fuel prev n body =
      some (a,xs,w,k,t++u,rest) :=
  ⟨(issued ok).2,(CausalDraw.joined (issued ok).1 done_).2.2⟩

theorem finished
    (ok : finish hash src old data body fuel prev n = some (r,xs,v,j,t,bytes)) :
    CausalDraw.terminal hash src old data body fuel prev n = some (r,xs,v,j,t) ∧
    ColumnPacket.read hash SuffixStream.folded src 3 xs old
      (body.extract 4096 body.size) = some bytes := by
  simp only [finish,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_,_,_,_⟩,draw,_,packet,eq⟩ := ok
  cases eq
  exact ⟨draw,packet⟩

end
end ColumnIssue
