import SuffixStream

/-! Retain the ordered PCS queries before deduplication. Feed them directly
to the path reader. The fold scan still sees one weight per distinct leaf. -/
namespace DrawStream
open FieldStream (Block Tape)
open FoldStream (Step Output plan)
open SuffixStream (Trace)
section
set_option maxHeartbeats 550000
set_option maxRecDepth 8192

def read (m : Fin 4) (root h : Block) (n : Nat) (l : Tape) : Option Output := do
  let (raw,b,s) ← IndexStream.read m h root n l
  return (raw,b,n+(IndexStream.whole m+3),s)

def level (m : Fin 3) (step : Step) (h : Block) (n : Nat) (l : Tape) : Option Output := do
  let (raw,b,j,s) ← read m.castSucc step.root h n l
  guard (step.weights.length = (plan raw).length ∧ step.rows.length = 4)
  let (c,k,t) ← ProductStream.absorb "pcs-interlevel-symbols".toUTF8 ByteArray.empty step.symbols.val b j s
  let (d,q,u) ← FoldStream.batch step.weights 0 c k t
  let result ← FoldStream.rounds step.rows 0 d q u
  return (raw,result)

structure Draws where
  a : List Nat
  b : List Nat
  c : List Nat
  d : List Nat

def plans (x : Draws) := [plan x.a,plan x.b,plan x.c,plan x.d]

def scan (a b c : Step) (root h : Block) (n : Nat) (l : Tape) :
    Option (Draws × Block × Nat) := do
  let (xs,v,i,s) ← level 0 a h n l
  let (ys,w,j,t) ← level 1 b v i s
  let (zs,x,k,u) ← level 2 c w j t
  let (ts,y,f,r) ← read 3 root x k u
  guard r.isEmpty
  return (⟨xs,ys,zs,ts⟩,y,f)

variable {root h last : Block} {n f : Nat} {l t : Tape} {xs : List Nat}
  {a b c : Step} {ds : Draws}

theorem projected {m : Fin 4} (ok : read m root h n l = some (xs,last,f,t)) :
    FoldStream.read m root h n l = some (plan xs,last,f,t) := by
  simp only [read,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,b,s⟩,scan,rest⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at rest
  obtain ⟨rfl,rfl,rfl,rfl⟩ := rest
  simp [FoldStream.read,scan]

theorem stepped {m : Fin 3} (ok : level m a h n l = some (xs,last,f,t)) :
    FoldStream.level m a h n l = some (plan xs,last,f,t) := by
  simp only [level,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,b,i,s⟩,one,g,test,⟨c,j,r⟩,two,⟨d,k,u⟩,three,result,four,done⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at done
  obtain ⟨rfl,rfl⟩ := done
  simp only [FoldStream.level,bind,Option.bind_eq_some_iff]
  exact ⟨(plan ys,b,i,s),projected one,g,test,(c,j,r),two,(d,k,u),three,_,four,rfl⟩

theorem folded (ok : scan a b c root h n l = some (ds,last,f)) :
    FoldStream.check a b c root h n l = some (plans ds,last,f) := by
  simp only [scan,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨as,v,i,s⟩,one,⟨bs,w,j,t⟩,two,⟨cs,x,k,u⟩,three,⟨ts,y,g,r⟩,four,done⟩ := ok
  cases r <;> simp [guard] at done
  obtain ⟨rfl,rfl,rfl⟩ := done
  simp [FoldStream.check,stepped one,stepped two,stepped three,projected four,plans,guard]

abbrev Path := Tape × Tape

def trace (xs : List Nat) (p : Path) : Trace := ⟨xs,p.1,p.2⟩

def check (a b c : Step) (root h : Block) (n : Nat) (l : Tape)
    (rounds : Nat) (shape : CellStream.Shape) (src : Nat) (base : Block)
    (p q r s : Path) (body : ByteArray) : Option (Draws × Block × Nat) := do
  let (x,v,k) ← scan a b c root h n l
  let _ ← SuffixStream.check rounds shape src base
    (trace x.a p) (trace x.b q) (trace x.c r) (trace x.d s) body
  return (x,v,k)

theorem joined {rounds src : Nat} {shape : CellStream.Shape} {base : Block}
    {p q r s : Path} {body : ByteArray}
    (ok : check a b c root h n l rounds shape src base p q r s body = some (ds,last,f)) :
    scan a b c root h n l = some (ds,last,f) ∧
    FoldStream.check a b c root h n l = some (plans ds,last,f) ∧
    SuffixStream.check rounds shape src base
      (trace ds.a p) (trace ds.b q) (trace ds.c r) (trace ds.d s) body = some () := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨x,v,k⟩,run,⟨⟩,part,done⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at done
  obtain ⟨rfl,rfl,rfl⟩ := done
  exact ⟨run,folded run,part⟩

end
end DrawStream
