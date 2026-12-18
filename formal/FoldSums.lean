import FoldEvents
import ProductLoop

/-! Decode interlevel challenges and execute the four checks with the ordered dot. -/
namespace FoldSums
open M31Tower (E16)
open PcsRows (Words)
open OpeningReplay (points)
open SuffixWire (triples)
open ProductEvents (word)
section
set_option maxHeartbeats 850000
set_option maxRecDepth 8192
set_option exponentiation.threshold 512

def scalars (n : ℕ) (xs : List ByteArray) : Option (Fin n → E16) := do
  let vs ← xs.mapM ChallengeFrames.read
  let a := vs.toArray
  if len : vs.length = n then
    some fun i => a[i.val]'(by simp only [a,List.size_toArray,len]; exact i.isLt)
  else none

theorem words {xs : List ByteArray} {vs : List E16}
    (ok : xs.mapM ChallengeFrames.read = some vs) : vs.map word = xs := by
  induction xs generalizing vs with
  | nil => cases ok; rfl
  | cons x xs ih =>
    rw [List.mapM_cons] at ok
    simp only [bind,Option.bind_eq_some_iff] at ok
    obtain ⟨v,seen,us,rest,eq⟩ := ok
    cases eq
    rw [List.map_cons,ih rest]
    exact congrArg (· :: xs) (ChallengeFrames.canonical seen).symm

theorem read {n : ℕ} {xs : List ByteArray} {v : Fin n → E16}
    (ok : scalars n xs = some v) : (List.ofFn v).map word = xs := by
  simp only [scalars,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨vs,seen,ok⟩ := ok
  split at ok
  · rename_i len
    subst n
    cases ok
    simp only [List.getElem_toArray,List.ofFn_getElem]
    exact words seen
  · contradiction

theorem ordered {n : ℕ} {xs : List ByteArray} {v : Fin n → E16}
    (ok : scalars n xs = some v) :
    FoldEvents.weights v (List.finRange n) = xs := by
  have eq := read ok
  rw [List.ofFn_eq_map,List.map_map] at eq
  exact eq

def initial {n : ℕ} (a : E16) (symbols β : Fin n → E16) :=
  (List.ofFn fun i => symbols i * β i).foldl (· + ·) a

theorem accumulated (xs : List E16) (a : E16) :
    xs.foldl (· + ·) a = a + xs.sum := by
  induction xs generalizing a with
  | nil => simp
  | cons x xs ih => rw [List.foldl_cons,ih,List.sum_cons,add_assoc]

theorem start {n : ℕ} (a : E16) (symbols β : Fin n → E16) :
    initial a symbols β = PcsLevel.running a symbols β := by
  rw [initial,accumulated,List.sum_ofFn,PcsLevel.running]

theorem blocked {n : ℕ} (a : E16) (symbols β : Fin n → E16) :
    a + WordSlices.dot (List.ofFn fun i => (symbols i,β i)) = initial a symbols β := by
  rw [WordSlices.exactDot,List.map_ofFn,List.sum_ofFn,start]
  simp only [Function.comp_apply,PcsLevel.running]

def evaluate (w : Words) (r : E16) :=
  let first := w 1 - w 0
  let second := ProductLoop.half (w 2 - w 1 - first)
  w 0 + ProductLoop.multiply r (first + ProductLoop.multiply (r-1) second)

theorem evaluated (w : Words) (r : E16) : evaluate w r = PcsRows.value w r := by
  have eval := ProductReplay.wire (w 0+w 1) (w 0) (w 2) r
  rw [add_sub_cancel_left] at eval
  rw [PcsRows.value,← eval]
  simp only [evaluate,ProductLoop.halve,ProductLoop.product,ProductReplay.eval,add_sub_cancel_left]
  rw [← sub_add,← sub_add_eq_sub_sub,sub_mul,one_mul]
  rw [← add_sub_assoc,sub_add_eq_add_sub (w 1 - w 0)]

def walk : E16 → List Words → List E16 → Option E16
  | s, [], [] => some s
  | s, w::ws, z::zs =>
    if w 0 + w 1 = s then walk (evaluate w z) ws zs else none
  | _,_,_ => none

theorem steps (ws : List Words) (zs : List E16) (s : E16) :
    walk s ws zs = SuffixWire.run s ws zs := by
  induction ws generalizing s zs with
  | nil => cases zs <;> rfl
  | cons w ws ih =>
    cases zs with
    | nil => rfl
    | cons z zs => rw [walk,SuffixWire.run,ih,evaluated]

def check {n : ℕ} (a : E16) (symbols : Fin n → E16) (w : ColumnCells.Column 12)
    (s : FoldStream.Step) : Option ((Fin n → E16) × (Fin 4 → E16) × E16) := do
  let β ← scalars n s.weights
  let zs ← scalars 4 (s.rows.map Prod.snd)
  let ws := List.ofFn (triples w)
  guard (FoldEvents.rows ws (points zs) = s.rows)
  let value ← walk (initial a symbols β) ws (points zs)
  return (β,zs,value)

theorem checked {n : ℕ} {a : E16} {symbols β : Fin n → E16} {w : ColumnCells.Column 12}
    {s : FoldStream.Step} {zs : Fin 4 → E16} {v : E16}
    (ok : check a symbols w s = some (β,zs,v)) :
    FoldEvents.weights β (List.finRange n) = s.weights ∧
    FoldEvents.rows (List.ofFn (triples w)) (points zs) = s.rows ∧
    SuffixWire.run (PcsLevel.running a symbols β) (List.ofFn (triples w)) (points zs) =
      some v := by
  simp only [check,bind,Option.bind_eq_some_iff] at ok
  obtain ⟨b,readWeights,rs,_,⟨⟩,rows,u,done,eq⟩ := ok
  cases eq
  rw [steps,start] at done
  exact ⟨ordered readWeights,by simpa [guard] using rows,done⟩

end
end FoldSums
