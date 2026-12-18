import ProductStream

/-! Indexed public PCS, from the first barrier through the last index block.
Every level starts at the exact answer and counter returned by its predecessor. -/
namespace FoldStream
open FieldStream (put Block Tape)
open ProductStream (absorb draw Result)
section
set_option maxHeartbeats 450000
set_option maxRecDepth 8192

def plan (xs : List Nat) := xs.eraseDups.mergeSort (fun a b => decide (a ≤ b))

def batch : List ByteArray → Nat → Block → Nat → Tape → Option Result
  | [], _, h, n, l => some (h,n,l)
  | z::zs, i, h, n, l => do
    let (b,j,t) ← draw "pcs-interlevel-rlc".toUTF8 (put 8 i) z h n l
    batch zs (i+1) b j t

def rounds : List (ByteArray × ByteArray) → Nat → Block → Nat → Tape → Option Result
  | [], _, h, n, l => some (h,n,l)
  | (values,z)::zs, i, h, n, l => do
    let (a,j,r) ← absorb "pcs-interlevel-round".toUTF8 (put 4 i) values h n l
    let (b,k,t) ← draw "pcs-interlevel-sumcheck".toUTF8 (put 4 i) z a j r
    rounds zs (i+1) b k t

structure Step where
  root : Block
  symbols : Block
  weights : List ByteArray
  rows : List (ByteArray × ByteArray)

abbrev Output := List Nat × Result

def read (m : Fin 4) (root h : Block) (n : Nat) (l : Tape) : Option Output := do
  let (raw,b,s) ← IndexStream.read m h root n l
  return (plan raw,b,n+(IndexStream.whole m+3),s)

def level (m : Fin 3) (step : Step) (h : Block) (n : Nat) (l : Tape) : Option Output := do
  let (xs,b,j,s) ← read m.castSucc step.root h n l
  guard (step.weights.length = xs.length ∧ step.rows.length = 4)
  let (c,k,t) ← absorb "pcs-interlevel-symbols".toUTF8 ByteArray.empty step.symbols.val b j s
  let (d,q,u) ← batch step.weights 0 c k t
  let result ← rounds step.rows 0 d q u
  return (xs,result)

def check (a b c : Step) (root h : Block) (n : Nat) (l : Tape) :
    Option (List (List Nat) × Block × Nat) := do
  let (xs,v,i,s) ← level 0 a h n l
  let (ys,w,j,t) ← level 1 b v i s
  let (zs,x,k,u) ← level 2 c w j t
  let (ts,y,f,r) ← read 3 root x k u
  guard r.isEmpty
  return ([xs,ys,zs,ts],y,f)

theorem connected {a b c : Step} {root h y : Block} {n f : Nat} {l : Tape}
    {xs ys zs ts : List Nat} (ok : check a b c root h n l = some ([xs,ys,zs,ts],y,f)) :
    ∃ v i s w j t x k u,
      level 0 a h n l = some (xs,v,i,s) ∧ level 1 b v i s = some (ys,w,j,t) ∧
      level 2 c w j t = some (zs,x,k,u) ∧ read 3 root x k u = some (ts,y,f,[]) := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨as,v,i,s⟩,one,⟨bs,w,j,t⟩,two,⟨cs,x,k,u⟩,three,⟨ds,z,g,r⟩,four,done⟩ := ok
  cases r <;> simp [guard] at done
  obtain ⟨⟨rfl,rfl,rfl,rfl⟩,rfl,rfl⟩ := done
  exact ⟨v,i,s,w,j,t,x,k,u,one,two,three,four⟩

theorem consumed {m : Fin 3} {step : Step} {h last : Block} {n f : Nat} {l t : Tape}
    {xs : List Nat} (ok : level m step h n l = some (xs,last,f,t)) :
    step.weights.length = xs.length ∧ step.rows.length = 4 ∧
    ∃ b i s c j r d k u,
      read m.castSucc step.root h n l = some (xs,b,i,s) ∧
      absorb "pcs-interlevel-symbols".toUTF8 ByteArray.empty step.symbols.val b i s =
        some (c,j,r) ∧
      batch step.weights 0 c j r = some (d,k,u) ∧
      rounds step.rows 0 d k u = some (last,f,t) := by
  simp only [level,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨ys,b,i,s⟩,one,g,test,⟨c,j,r⟩,two,⟨d,k,u⟩,three,result,four,done⟩ := ok
  simp only [pure,Option.some.injEq,Prod.mk.injEq] at done
  obtain ⟨rfl,rfl⟩ := done
  have good : step.weights.length = ys.length ∧ step.rows.length = 4 := by
    by_cases h : step.weights.length = ys.length ∧ step.rows.length = 4
    · exact h
    · simp [guard,h] at test
  exact ⟨good.1,good.2,b,i,s,c,j,r,d,k,u,one,two,three,four⟩

end
end FoldStream
