import CausalDraw

/-! Emit the exact preimages and answers used to generate the
state-dependent pins. Every successful turn has two calls. The
terminal call uses the coefficient bytes in the last suffix. -/
namespace CausalTape
open FieldStream (Block Tape)
open QueryStream (Hash replay)
open FoldStream (Step plan)
open BarrierStream (transition symbols)
open CellStream (Shape)
open CausalDraw (Turn Inputs turn pins)
open SuffixStream (folded)
section
set_option maxHeartbeats 1650000
set_option maxRecDepth 8192

def pair (src first : Nat) (i : Fin 3) (old next : Block)
    (x : Turn) (a : Step) (xs : List Nat) : Tape :=
  [(transition src first i old next x.data,a.root),
   (symbols i (plan xs).length x.values,a.symbols)]

def finalCall (src : Nat) (old : Block) (data body : ByteArray) (r : Block) : Tape :=
  [(BarrierStream.terminal src old data (body.extract 0 4096),r)]

variable {hash : Hash} {s : Shape} {i : Fin 3} {src first fuel n k count : Nat}
    {old next r prev w : Block} {body rest : ByteArray}
    {a : Step} {t : Tape} {xs : List Nat} {q : Inputs}

theorem played {x : Turn}
    (ok : turn hash src first s i old x body fuel prev n = some (next,a,xs,w,k,t,rest)) :
    replay hash (pair src first i old next x a xs) = true := by
  simp only [turn,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨_,_,_,_,_,_⟩,h,⟨_,_,_,_,_⟩,g,eq⟩ := ok
  cases eq
  exact (BarrierBuffer.checked (CausalDraw.joined h g).2.1).2

structure Receipt where
  states : FoldBody.States
  calls : Tape
  last : Block
  counter : Nat
  transcript : Tape

def issue (hash : Hash) (src first : Nat) (s : Shape) (old : Block)
    (q : Inputs) (fuel : Nat) (prev : Block) (n count : Nat) (body : ByteArray) :
    Option Receipt := do
  let b₀ ← SuffixStream.front count body
  let (h,a,xs,v,i,t,b₁) ← turn hash src first s 0 old q.a b₀ fuel prev n
  let (g,b,ys,w,j,u,b₂) ← turn hash src first folded 1 h q.b b₁ (fuel-t.length) v i
  let (p,c,zs,x,k,l,b₃) ← turn hash src first folded 2 g q.c b₂ (fuel-t.length-u.length) w j
  let (r,_,y,f,z) ← CausalDraw.terminal hash src p q.finalData b₃ (fuel-t.length-u.length-l.length) x k
  let calls := pair src first 0 old h q.a a xs ++ pair src first 1 h g q.b b ys ++
    pair src first 2 g p q.c c zs ++ finalCall src p q.finalData b₃ r
  return ⟨⟨pins a,pins b,pins c,r⟩,calls,y,f,t++u++l++z⟩

theorem issued {o : Receipt}
    (ok : issue hash src first s old q fuel prev n count body = some o) :
    o.calls.length = 7 ∧ replay hash o.calls = true ∧
    ∃ a b c ds, FoldBody.build hash s o.states fuel prev n count body =
      some (a,b,c,ds,o.last,o.counter,o.transcript) := by
  simp only [issue,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨_,front,⟨_,a,xs,_,_,_,_⟩,h,⟨_,b,ys,_,_,_,_⟩,g,
    ⟨_,c,zs,_,_,_,_⟩,p,⟨_,ts,_,_,_⟩,last,eq⟩ := ok
  cases eq
  obtain ⟨accepted,draw,done_⟩ := CausalDraw.ended last
  refine ⟨rfl,?_,a,b,c,⟨xs,ys,zs,ts⟩,?_⟩
  · have done := (BarrierBuffer.checked accepted).2
    dsimp only
    rw [QueryStream.appended,QueryStream.appended,QueryStream.appended,played h,played g,played p]
    exact done
  · simp only [FoldBody.build,bind,Option.bind_eq_some_iff]
    exact ⟨_,front,_,CausalDraw.completed h,_,CausalDraw.completed g,
      _,CausalDraw.completed p,_,draw,_,done_,rfl⟩

end
end CausalTape
