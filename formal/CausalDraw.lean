import FoldBody
import BarrierHash

/-! No caller-supplied pins or indices. A barrier state fixes the next
query. A separate response fixes the weights and four coordinates.
The checked path and arithmetic routines remain necessary. -/
namespace CausalDraw
open FieldStream (Block Tape)
open QueryStream (Hash)
open FoldStream (Step plan)
open BarrierStream (transition symbols)
open BarrierBuffer (accept)
open CellStream (Shape)
section
set_option maxHeartbeats 1300000
set_option maxRecDepth 8192

def start (hash : Hash) (src first : Nat) (i : Fin 3) (old : Block)
    (data body : ByteArray) (fuel : Nat) (prev : Block) (n : Nat) := do
  let (next,_) ← SuffixStream.root body
  let r ← BarrierHash.request hash src first i old next data
  let (xs,v,j,t) ← IndexHash.issue hash i.castSucc r fuel prev n
  return (next,r,xs,v,j,t)

def reply (hash : Hash) (s : Shape) (i : Fin 3) (r : Block) (xs : List Nat)
    (vs body : ByteArray) (fuel : Nat) (v : Block) (j : Nat) := do
  let (words,rest) ← FoldBody.locate s i xs body
  let sym ← BarrierHash.respond hash i (plan xs).length vs
  let ((ws,rs),w,k,u) ← FoldHash.stage hash sym (plan xs).length words fuel v j
  return (Step.mk r sym ws rs,rest,w,k,u)

def terminal (hash : Hash) (src : Nat) (old : Block) (data body : ByteArray)
    (fuel : Nat) (prev : Block) (n : Nat) := do
  let _ ← SuffixStream.vector 64 body
  let r ← BarrierHash.terminalHash hash src old data (body.extract 0 4096)
  let (xs,v,j,t) ← IndexHash.issue hash 3 r fuel prev n
  let _ ← FoldBody.finish xs body
  return (r,xs,v,j,t)

variable {hash : Hash} {s : Shape} {i : Fin 3} {src first fuel n j k : Nat}
    {old next r prev v w : Block} {data body vs rest : ByteArray}
    {a : Step} {t u : Tape} {xs : List Nat}

theorem joined
    (beginning : start hash src first i old data body fuel prev n = some (next,r,xs,v,j,t))
    (end_ : reply hash s i r xs vs body (fuel-t.length) v j = some (a,rest,w,k,u)) :
    (∃ tail, SuffixStream.root body = some (next,tail)) ∧
    accept hash (BarrierStream.step src first i old next data (plan xs).length vs a.root a.symbols) =
      some [(transition src first i old next data,a.root),(symbols i (plan xs).length vs,a.symbols)] ∧
    FoldBody.level hash s i ⟨a.root,a.symbols⟩ fuel prev n body =
      some (a,xs,w,k,t++u,rest) := by
  simp only [start,bind,Option.bind_eq_some_iff] at beginning
  obtain ⟨⟨b,tail⟩,root,_,request,⟨_,_,_,_⟩,issued,eq⟩ := beginning
  cases eq
  simp only [reply,bind,Option.bind_eq_some_iff] at end_
  obtain ⟨⟨_,_⟩,located,_,symbol,⟨⟨_,_⟩,_,_,_⟩,stage,eq⟩ := end_
  cases eq
  refine ⟨⟨_,root⟩,BarrierHash.stage.mpr ⟨request,symbol,rfl⟩,?_⟩
  simp only [FoldBody.level,bind,Option.bind_eq_some_iff]
  exact ⟨_,issued,_,located,_,stage,rfl⟩

theorem ended
    (done_ : terminal hash src old data body fuel prev n = some (r,xs,v,j,t)) :
    accept hash (BarrierStream.finish src old data (body.extract 0 4096) r) =
      some [(BarrierStream.terminal src old data (body.extract 0 4096),r)] ∧
    IndexHash.issue hash 3 r fuel prev n = some (xs,v,j,t) ∧
    FoldBody.finish xs body = some () := by
  simp only [terminal,bind,Option.bind_eq_some_iff] at done_
  obtain ⟨_,_,_,closed,⟨_,_,_,_⟩,draw,⟨⟩,last,eq⟩ := done_
  cases eq
  exact ⟨BarrierHash.closed.mpr ⟨closed,rfl⟩,draw,last⟩

structure Turn where
  data : ByteArray
  values : ByteArray

def turn (hash : Hash) (src first : Nat) (s : Shape) (i : Fin 3) (old : Block)
    (x : Turn) (body : ByteArray) (fuel : Nat) (prev : Block) (n : Nat) := do
  let (next,r,xs,v,j,t) ← start hash src first i old x.data body fuel prev n
  let (a,rest,w,k,u) ← reply hash s i r xs x.values body (fuel-t.length) v j
  return (next,a,xs,w,k,t++u,rest)

def pins (a : Step) : FoldBody.Pins := ⟨a.root,a.symbols⟩

theorem completed {x : Turn}
    (ok : turn hash src first s i old x body fuel prev n = some (next,a,xs,w,k,t,rest)) :
    FoldBody.level hash s i (pins a) fuel prev n body = some (a,xs,w,k,t,rest) := by
  simp only [turn,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_,_,_,_,_⟩,h,⟨_,_,_,_,_⟩,g,eq⟩ := ok
  cases eq
  exact (joined h g).2.2

structure Inputs where
  a : Turn
  b : Turn
  c : Turn
  finalData : ByteArray

open SuffixStream (folded)

def build (hash : Hash) (src first : Nat) (s : Shape) (old : Block)
    (q : Inputs) (fuel : Nat) (prev : Block) (n count : Nat) (body : ByteArray) := do
  let b₀ ← SuffixStream.front count body
  let (h,a,xs,v,i,t,b₁) ← turn hash src first s 0 old q.a b₀ fuel prev n
  let (g,b,ys,w,j,u,b₂) ← turn hash src first folded 1 h q.b b₁ (fuel-t.length) v i
  let (p,c,zs,x,k,l,b₃) ← turn hash src first folded 2 g q.c b₂ (fuel-t.length-u.length) w j
  let (r,ts,y,f,z) ← terminal hash src p q.finalData b₃ (fuel-t.length-u.length-l.length) x k
  return (a,b,c,r,DrawStream.Draws.mk xs ys zs ts,y,f,t++u++l++z)

theorem recovered {q : Inputs} {b c : Step} {ds : DrawStream.Draws} {count : Nat}
    (ok : build hash src first s old q fuel prev n count body = some (a,b,c,r,ds,v,j,t)) :
    FoldBody.build hash s ⟨pins a,pins b,pins c,r⟩ fuel prev n count body =
      some (a,b,c,ds,v,j,t) := by
  simp only [build,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,front,⟨_,_,_,_,_,_,_⟩,a₁,⟨_,_,_,_,_,_,_⟩,a₂,
    ⟨_,_,_,_,_,_,_⟩,a₃,⟨_,_,_,_,_⟩,last,eq⟩ := ok
  cases eq
  obtain ⟨_,draw,done_⟩ := ended last
  simp only [FoldBody.build,bind,Option.bind_eq_some_iff]
  exact ⟨_,front,_,completed a₁,_,completed a₂,_,completed a₃,_,draw,_,done_,rfl⟩

end
end CausalDraw
